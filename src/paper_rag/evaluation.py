"""Run the fixed retrieval, generation, routing and throughput experiments."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from .contracts import EvidenceType
from .eval_metrics import aggregate, bbox_values, generation_scores, load_gold, mean_present, percentiles, read_jsonl, region_coverage
from .multimodal import BRANCHES, build_multimodal
from .routing import EvidenceRouter, RouteTrace, TraceLog, elapsed
from .text_rag import InvalidCitation, load_corpus
from .visual import PaddleLayout, VisualImport, fingerprint, summarize_visual, write_atomic, write_json
from .web import handler_for, local_server


RETRIEVAL_VARIANTS = {"text": ("text",), "text_summary": ("text", "summary"), "all": BRANCHES}


def save_jsonl(path, rows):
    lines = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    write_atomic(path, lines.encode())


def visible_region(row):
    return {"evidence_id": row.evidence_id, "doc_id": row.doc_id, "pdf_sha256": row.pdf_sha256,
            "page_index": row.page_index, "bbox": bbox_values(row.bbox), "type": row.type,
            "asset_uri": row.asset_uri}


def retrieve(retriever, case, branches=BRANCHES):
    started = perf_counter()
    output = retriever.retrieve(case["question"], [case["doc_id"]], branches)
    return output, elapsed(started)


def case_fields(case, experiment, variant):
    return {**case, "experiment": experiment, "variant": variant}


def retrieval_row(case, variant, result, latency, ks, threshold):
    regions = {row.evidence_id: visible_region(row) for row in result.evidence}
    ranked = [regions[row["evidence_id"]] for row in result.diagnostics["fused"]]
    scores = {}
    pages = result.diagnostics["ranked_pages"]
    relevant = {(case["doc_id"], case["pdf_sha256"], r["page_index"]) for r in case["regions"]}
    for k in ks:
        scores[f"page_hit@{k}"] = any(tuple(page) in relevant for page in pages[:k]) if relevant else None
        recall = region_coverage(ranked[:k], case, threshold)
        scores[f"recall@{k}"] = recall
        scores[f"all_required@{k}"] = recall == 1 if case["type"] == "multi_region" else None
    return {**case_fields(case, "retrieval", variant), "scores": scores, "latency_ms": latency,
            "ranked": ranked, "diagnostics": result.diagnostics}


def generation_row(case, experiment, variant, retrieval, retrieval_ms, router, threshold):
    key = uuid4().hex
    trace = RouteTrace(key)
    trace.stages["retrieval_reused"] = retrieval_ms
    error_type = None
    try:
        if variant in ("dynamic", "legacy", "caption_v1"):
            result = router.answer(case["question"], retrieval, key, trace)
        else:
            trace.path = "all_vision"
            trace.reasons.append("controlled_vision_baseline")
            result = router.attempt("vision", case["question"], retrieval.evidence, key, trace, retrieval)
    except Exception as error:
        error_type = type(error).__name__
        result = {"status": "invalid_citation" if isinstance(error, InvalidCitation) else "backend_error",
                  "claims": [], "citations": {}}
    report = trace.observe(result["status"])
    selected = {row.evidence_id: row for row in retrieval.evidence}
    cited = [visible_region(selected[key]) for key in result["citations"]]
    attempt = next((call for call in report["attempts"] if call["outcome"] == "accepted"), None)
    return {**case_fields(case, experiment, variant), "request_id": key, "status": result["status"],
            "claims": result["claims"], "citations": cited, "pdf_viewport_citations": result["citations"],
            "retrieved_evidence_ids": list(selected), "eligible_image_ids": sorted(retrieval.image_ids),
            "accepted_input_image_count": attempt["input_images"] if attempt else None,
            "error_type": error_type, "trace": report, "latency_ms": round(retrieval_ms + report["stages_ms"]["total"], 3),
            "text_contexts": [row.text for row in retrieval.evidence if row.type == EvidenceType.TEXT and row.text],
            "scores": generation_scores(case, result, cited, threshold)}


def review_rows(rows, reviews):
    by_id = {}
    for review in reviews:
        key = review["review_id"]
        if key in by_id or type(review["supports_claim"]) is not bool or not review["reviewer"].strip():
            raise ValueError(f"Invalid or duplicate human review: {key}")
        by_id[key] = review
    output = []
    for row in rows:
        citations = {cite["evidence_id"]: cite for cite in row.get("citations", [])}
        for index, claim in enumerate(row.get("claims", [])):
            # The review can inspect source images even when generation used a summary only.
            visual = [citations[key] for key in claim["evidence_ids"] if citations[key]["asset_uri"]]
            if not visual:
                continue
            key = fingerprint(row["question_id"], row["experiment"], row["variant"], index, claim["text"], visual)
            review = by_id.pop(key, None)
            output.append({"review_id": key, "question_id": row["question_id"], "experiment": row["experiment"],
                           "variant": row["variant"], "question": row["question"], "claim": claim["text"],
                           "image_citations": visual, "status": "reviewed" if review else "pending",
                           "supports_claim": review["supports_claim"] if review else None,
                           "reviewer": review["reviewer"] if review else None,
                           "notes": review.get("notes") if review else None})
    if by_id:
        raise ValueError("Human review input contains IDs that do not match this run")
    return output


def review_summary(reviews):
    output = {}
    for experiment, variant in sorted({(row["experiment"], row["variant"]) for row in reviews}):
        items = [row for row in reviews if (row["experiment"], row["variant"]) == (experiment, variant)]
        output.setdefault(experiment, {})[variant] = {
            "eligible": len(items), "reviewed": sum(item["status"] == "reviewed" for item in items),
            "support_rate_among_reviewed": mean_present([item["supports_claim"] for item in items]),
        }
    return output


def ragas_rows(rows, judge):
    scorer = None
    initialization_error = None
    if judge:
        try:
            from openai import OpenAI
            from ragas.llms import llm_factory
            from ragas.metrics.collections import Faithfulness

            client = OpenAI(base_url=judge["base_url"], api_key=os.environ[judge["api_key_env"]])
            scorer = Faithfulness(llm=llm_factory(judge["model"], client=client))
        except Exception as error:
            initialization_error = type(error).__name__
    output = []
    for row in rows:
        if row.get("type") != "text" or row["experiment"] != "routing":
            continue
        result = {"question_id": row["question_id"], "variant": row["variant"], "score": None,
                  "judge": judge["model"] if judge else None}
        if row["status"] != "answered" or row["accepted_input_image_count"] or not row["text_contexts"]:
            result["status"] = "not_applicable"
        elif not scorer:
            result.update(status="error" if initialization_error else "not_run", error=initialization_error)
        else:
            try:
                score = scorer.score(user_input=row["question"],
                                     response="; ".join(claim["text"] for claim in row["claims"]),
                                     retrieved_contexts=row["text_contexts"])
                value = float(score.value)
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError("Invalid faithfulness score")
                result.update(status="scored", score=value)
            except Exception as error:
                result.update(status="error", error=type(error).__name__)
        output.append(result)
    return output


def offline_throughput(importer, papers, directory):
    output = {}
    for cache in ("cold", "warm"):
        started = perf_counter()
        report = importer(directory).process(papers)
        seconds = perf_counter() - started
        output[cache] = {
            "pages": len(report["pages"]), "seconds": seconds, "pages_per_second": len(report["pages"]) / seconds,
            "summary_enabled": True, "cached_summaries": sum(row.get("summary_cached", False) for row in report["evidence"]),
            "errors": report["errors"],
        }
    return output


def online_throughput(args, cases, router, retriever, papers):
    log_path = args.output / "online-traces.jsonl"
    trace_log = TraceLog(log_path)
    handler = handler_for(papers, None, None, args.demo, retriever, router, trace_log)
    with local_server(handler) as url:
        def ask(case):
            request = Request(url + "/api/ask", json.dumps({
                "question": case["question"], "doc_ids": [case["doc_id"]],
            }).encode(), {"Content-Type": "application/json"})
            start = perf_counter()
            try:
                with urlopen(request, timeout=args.timeout) as response:
                    result = json.load(response)
            except HTTPError as error:
                with error:
                    result = json.load(error)
            except Exception as error:
                result = {"status": "transport_error", "error_type": type(error).__name__}
            latency = elapsed(start)
            return {"question_id": case["question_id"], "doc_id": case["doc_id"], "client_ms": latency,
                    "request_id": result.get("request_id"), "status": result["status"], "claims": result.get("claims", []),
                    "citations": result.get("citations", {}), "error_type": result.get("error_type")}
        for index in range(args.warmup):
            ask(cases[index % len(cases)])
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(ask, cases * args.repeat))
        seconds = perf_counter() - start
    traces = {row["request_id"]: row for row in read_jsonl(log_path)}
    for position, row in enumerate(rows):
        row.update(repetition=position // len(cases) + 1, trace=traces.get(row["request_id"]))
    counted = [row["trace"] for row in rows if row["trace"]]
    tokens = [row["usage"]["completion_tokens"] for row in counted]
    server_times = [call.get("server_ttft_ms") for row in counted for call in row["attempts"]]
    save_jsonl(args.output / "online-requests.jsonl", rows)
    return {
        "total_requests": len(rows), "outcomes": dict(Counter(row["status"] for row in rows)),
        "seconds": seconds, "requests_per_second": len(rows) / seconds,
        "completion_tokens_per_second": sum(tokens) / seconds if len(tokens) == len(rows)
        and all(value is not None for value in tokens) else None,
        "requests_with_token_usage": sum(value is not None for value in tokens),
        "server_ttft_ms": percentiles(server_times) if not args.demo else percentiles([]),
        "server_ttft_samples": sum(value is not None for value in server_times) if not args.demo else 0,
        "upstream_first_accepted_content_ms": percentiles([row["first_accepted_model_content_ms"] for row in counted]),
        "user_validated_answer_ms": percentiles([row["client_ms"] for row in rows if row["status"] == "answered"]),
        "client_response_ms": percentiles([row["client_ms"] for row in rows]),
    }


def metadata(args, config, gold, papers, models, visual_directory):
    packages = {}
    for name in ("paper-rag", "ragas", "openai", "pymilvus", "unstructured", "paddleocr",
                 "paddlepaddle", "sentence-transformers", "vllm"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, errors="replace", timeout=5, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        gpu = []
    source = Path(__file__).parent
    project = source.parents[1] / "pyproject.toml"
    if packages["paper-rag"] is None and project.is_file():
        packages["paper-rag"] = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    digests = [(path.name, hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(source.glob("*.py"))]
    return {
        "mode": "offline_fixture" if args.demo else "live_services",
        "created_at": datetime.now(timezone.utc).isoformat(), "split": args.split,
        "annotation_count": Counter(case["split"] for case in gold),
        "paper_count": {split: len({row["doc_id"] for row in gold if row["split"] == split}) for split in ("tune", "test")},
        "paper_hashes": {key: paper.digest for key, paper in papers.items()},
        "gold_sha256": hashlib.sha256(args.gold.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "source_sha256": fingerprint(digests), "python": platform.python_version(), "platform": platform.platform(),
        "gpu_inventory": gpu, "packages": packages, "models": models,
        "remote_runtime": json.loads(args.runtime_metadata.read_text(encoding="utf-8")) if args.runtime_metadata else None,
        "params": {"top_k": args.top_k, "iou": args.iou, "repeat": args.repeat, "concurrency": args.concurrency,
                   "warmup": args.warmup, "timeout": args.timeout, "max_tokens": 500, "temperature": 0,
                   "retrieval": config["retrieval"], "min_text_coverage": config.get("routing", {}).get("min_text_coverage", .25),
                   "visual": config["visual"]},
        "visual_asset_directory": str(visual_directory.resolve()),
        "ragas_requested": args.ragas,
        "ragas_judge": {key: config["evaluation"]["judge"].get(key) for key in ("model", "revision")}
        if args.ragas else None,
    }


def run(args):
    if args.demo:
        try:
            from .eval_fixture import MODELS, fixture_retriever, importer
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}.eval_fixture":
                raise
            raise ValueError("The offline evaluation fixture is available only in the local development checkout") from error
    config, papers = load_corpus(args.config)
    gold = load_gold(args.gold, papers)
    cases = [item for item in gold if item["split"] == args.split]
    if not cases:
        raise ValueError(f"No cases in the {args.split} split")
    settings = config["retrieval"]
    if set(settings["branches"]) != set(BRANCHES) or max(args.top_k) > min(settings.get("branch_limit", 5),
                                                                          settings.get("final_limit", 5)):
        raise ValueError("Enable all three branches and use branch/final limits at least as large as the maximum K")
    if args.ragas and "judge" not in config.get("evaluation", {}):
        raise ValueError("Configure [evaluation.judge] before using --ragas")
    args.output.mkdir(parents=True, exist_ok=False)
    selected_papers = {case["doc_id"]: papers[case["doc_id"]] for case in cases}
    with ExitStack() as stack:
        if args.demo:
            visual_directory = args.output / "fixture-evidence"
            prepare = partial(importer, settings=config["visual"])
            prepare(visual_directory).process(papers)
            retriever, mock = fixture_retriever(config, papers, visual_directory)
            url = stack.enter_context(local_server(mock)) + "/v1"
            text, vision = ({"model": MODELS[kind], "base_url": url} for kind in ("text", "vision"))
            models = {**MODELS, "visual_summary": "fixture-caption-v1"}
        else:
            visual_directory = args.visual_dir
            retriever, _ = build_multimodal(config, visual_directory, papers, False)
            text = config.get("routing", {}).get("text", config["models"]["text"])
            vision = config.get("routing", {}).get("vision", config["models"]["vision"])
            models = {name: {"model": model["model"], "revision": model.get("revision")} for name, model in {
                **config["models"], "routed_text": text, "routed_vision": vision,
            }.items()}
            layout = PaddleLayout(config["visual"].get("device", "cpu"))
            prepare = partial(VisualImport, settings=config["visual"], model=config["models"]["vision"],
                              layout=layout, summarize=summarize_visual)
        router = EvidenceRouter(text, vision, visual_directory, papers, config.get("routing", {}).get("min_text_coverage", .25),
                                policy=config.get("routing", {}).get("policy", "legacy"))
        write_json(args.output / "run.json", metadata(args, config, gold, papers, models, visual_directory))
        rows = []
        for case in cases:
            for variant, branches in RETRIEVAL_VARIANTS.items():
                retrieval, duration = retrieve(retriever, case, branches)
                rows.append(retrieval_row(case, variant, retrieval, duration, args.top_k, args.iou))
            no_image = replace(retrieval, image_ids=set())
            rows.extend(generation_row(case, experiment, variant, evidence, duration, router, args.iou)
                        for experiment, variant, evidence in (
                            ("generation", "text_context_only", no_image), ("generation", "with_original_image", retrieval),
                            ("routing", "all_vision", retrieval), ("routing", "dynamic", retrieval),
                        ))
        save_jsonl(args.output / "per-question.jsonl", rows)
        judge = config["evaluation"]["judge"] if args.ragas else None
        faithfulness = ragas_rows(rows, judge)
        save_jsonl(args.output / "ragas-text-faithfulness.jsonl", faithfulness)
        reviews = review_rows(rows, read_jsonl(args.reviews) if args.reviews else [])
        save_jsonl(args.output / "image-human-review.jsonl", reviews)
        stats = aggregate(rows)
        for experiment, variants in review_summary(reviews).items():
            for variant, values in variants.items():
                stats[experiment][variant]["human_image_review"] = values
        offline = offline_throughput(prepare, selected_papers, args.output / "offline-stages")
        online = online_throughput(args, cases, router, retriever, papers)
        write_json(args.output / "summary.json", {
            "cases": len(cases), "mode": "offline_fixture" if args.demo else "live_services",
            "experiments": stats, "throughput": {"offline": offline, "online": online},
            "ragas": dict(Counter(row["status"] for row in faithfulness)),
            "image_human_review": dict(Counter(row["status"] for row in reviews)),
        })
    errors = sum(row.get("error_type") is not None for row in rows) + sum(bool(item["errors"]) for item in offline.values())
    errors += sum(count for state, count in online["outcomes"].items() if state not in ("answered", "insufficient_evidence"))
    errors += sum(row["status"] == "error" for row in faithfulness)
    print(f"{args.split}: {len(cases)} questions, {len(rows)} ablation rows, {online['total_requests']} load requests")
    print(f"Summary: {args.output / 'summary.json'}")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    demo_config = Path("configs/eval-demo.toml")
    demo_gold = Path("samples/eval-gold.jsonl")
    parser.add_argument("--config", type=Path, default=demo_config if demo_config.is_file() else Path("configs/public.toml"))
    parser.add_argument("--gold", type=Path, default=demo_gold if demo_gold.is_file() else Path("data/gold.jsonl"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for an immutable run")
    parser.add_argument("--visual-dir", type=Path, default=Path("visual-evidence"))
    parser.add_argument("--split", choices=("tune", "test"), default="test")
    parser.set_defaults(demo=False)
    if find_spec(f"{__package__}.eval_fixture") is not None:
        parser.add_argument("--demo", action="store_true")
    parser.add_argument("--paired", action="store_true", help="Run controlled retrieval and crop reading experiments")
    parser.add_argument("--page-case", help="ID of a manually identified clipped crop failure for full-page replay")
    parser.add_argument("--page-evidence", help="Retrieved evidence ID of the clipped figure or table")
    parser.add_argument("--page-reason", help="Describe the clipped label, caption or footnote")
    parser.set_defaults(paired_mock=False)
    if find_spec(f"{__package__}.eval_fixture") is not None:
        parser.add_argument("--paired-mock", action="store_true", help="Exercise paired report format with fixed synthetic inputs")
    parser.add_argument("--ragas", action="store_true")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--review-run", type=Path, help="Merge reviews into a frozen run without re-running models")
    parser.add_argument("--runtime-metadata", type=Path)
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--iou", type=float, default=.3)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if not 0 < args.iou <= 1 or min(*args.top_k, args.repeat, args.concurrency, args.timeout) <= 0 or args.warmup < 0:
        parser.error("use positive K, IoU in (0, 1], positive repeat/concurrency/timeout and nonnegative warmup")
    try:
        if args.paired_mock and not args.paired:
            parser.error("--paired-mock requires --paired")
        if args.paired:
            from .paired_eval import merge_reviews, run_paired
            if args.review_run and not args.reviews:
                parser.error("provide --reviews to merge paired claim reviews")
            if args.demo or args.ragas:
                parser.error("--paired uses --paired-mock for interface tests and direct evidence review for scoring")
            return merge_reviews(args) if args.review_run else run_paired(args)
        if args.review_run:
            if args.reviews is None:
                parser.error("--review-run requires --reviews")
            reviews = review_rows(read_jsonl(args.review_run / "per-question.jsonl"), read_jsonl(args.reviews))
            args.output.mkdir(parents=True, exist_ok=False)
            save_jsonl(args.output / "image-human-review.jsonl", reviews)
            write_json(args.output / "review-summary.json", review_summary(reviews))
            print(f"Review summary: {args.output / 'review-summary.json'}")
            return 0
        return run(args)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
