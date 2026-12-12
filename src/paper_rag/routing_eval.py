"""Compare three routing policies on identical per-question evidence."""
import argparse
import hashlib
import json
import platform
from contextlib import ExitStack
from pathlib import Path

from .eval_metrics import load_gold
from .evaluation import generation_row, retrieve, save_jsonl
from .multimodal import build_multimodal
from .routing import EvidenceRouter, USAGE_FIELDS
from .text_rag import load_corpus
from .visual import write_json
from .web import local_server

ARMS = ("all_vision", "legacy", "caption_v1")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings(args, config):
    models = {kind: config.get("routing", {}).get(kind, config["models"][kind]) for kind in ("text", "vision")}
    if not args.mock:
        if args.runtime_metadata is None:
            raise ValueError("Supply --runtime-metadata containing the served text and vision model revisions")
        served = json.loads(args.runtime_metadata.read_text(encoding="utf8"))
        for kind, model in models.items():
            revision = model.get("revision", "")
            if revision.lower() in {"", "main", "master", "latest", "head"} or any(
                    served.get(kind, {}).get(k) != model.get(k) for k in ("model", "revision")):
                raise ValueError(f"Pin the served {kind} model and revision in the configuration and runtime metadata")
    source = Path(__file__).parent
    files = ["routing.py", "routing_eval.py", "evaluation.py", "eval_metrics.py", "multimodal.py", "text_rag.py"]
    if args.mock:
        files.extend(["eval_fixture.py", "paired_eval.py"])
    return {"mode": "interface_mock" if args.mock else "live", "policies": list(ARMS),
            "threshold": config.get("routing", {}).get("min_text_coverage", .25),
            "iou": .3, "temperature": 0, "max_tokens": 500, "concurrency": 1, "warmup": 0,
            "gold_sha256": digest(args.gold), "config_sha256": digest(args.config),
            "sources": {name: digest(source/name) for name in files},
            "models": {k: {"model": f"mock-{k}", "revision": "fixture-v1"} if args.mock else
                       {field: model[field] for field in ("model", "revision")} for k, model in models.items()},
            "runtime_metadata_sha256": digest(args.runtime_metadata) if args.runtime_metadata else None,
            "visual_report_sha256": None if args.mock else digest(args.visual_dir/"report.json"),
            "candidate_pool": "shared annotated regions per paper" if args.mock else "paper-scoped retrieval",
            }


def count_usage(attempts):
    totals = {}
    for key in USAGE_FIELDS:
        values = [call["usage"].get(key) for call in attempts]
        totals[key] = sum(values) if all(v is not None for v in values) else None
    return totals


def summary(rows):
    output = {}
    for arm in ARMS:
        group = [r for r in rows if r["variant"] == arm]
        calls = [c for r in group for c in r["trace"]["attempts"] if c.get("request_issued")]
        vision = [c for c in calls if c["kind"] == "vision"]
        output[arm] = {
            "questions": len(group), "answerable": sum(r["answerable"] for r in group),
            "joint_answer_and_region_complete": sum(r["joint_correct"] for r in group),
            "false_refusal": sum(r["answerable"] and r["scores"]["refused"] for r in group),
            "correct_refusal": sum(not r["answerable"] and r["scores"]["refused"] for r in group),
            "backend_or_citation_errors": sum(r["error_type"] is not None for r in group),
            "vision_requests": len(vision), "requests": len(calls),
            "all_reported_tokens": count_usage(calls), "vision_reported_tokens": count_usage(vision),
            "billed_amount": None,
        }
    return output


def run(args):
    config, papers = load_corpus(args.config)
    gold = load_gold(args.gold, papers)
    params = settings(args, config)
    if args.freeze:
        exclusions = sorted(set(args.exclude_primary_doc))
        test_docs = {row["doc_id"] for row in gold if row["split"] == "test"}
        if not set(exclusions) <= test_docs or not (test_docs - set(exclusions)):
            raise ValueError("Exclude only test documents and keep at least one primary holdout paper")
        params["primary_holdout_excludes_docs"] = exclusions
        params["selection"] = args.selection_note
        args.lock.parent.mkdir(parents=True, exist_ok=True)
        with args.lock.open("x", encoding="utf8") as handle:
            json.dump(params, handle, ensure_ascii=False, indent=2)
        return 0
    if args.exclude_primary_doc or args.selection_note:
        raise ValueError("Specify the selection and exclusions when freezing")
    frozen = json.loads(args.lock.read_text(encoding="utf8"))
    params.update(primary_holdout_excludes_docs=frozen["primary_holdout_excludes_docs"], selection=frozen["selection"])
    if frozen != params:
        raise ValueError("Frozen source, configuration, corpus or model metadata changed")
    cases = [row for row in gold if row["split"] == args.split]
    if not args.output or not cases:
        raise ValueError("A new output directory and a nonempty split are required")
    for doc_id in {row["doc_id"] for row in cases}:
        papers[doc_id].pdf_bytes()
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        directory = args.visual_dir
        if args.mock:
            from .eval_fixture import routing_control
            directory = args.output / "control-assets"
            retriever, endpoint = routing_control(cases, papers, directory, config["visual"]["scale"])
            url = stack.enter_context(local_server(endpoint)) + "/v1"
            models = {k: {**m, "base_url": url} for k, m in params["models"].items()}
        else:
            retriever, _ = build_multimodal(config, directory, papers, False)
            models = {k: config.get("routing", {}).get(k, config["models"][k]) for k in ("text", "vision")}
        routers = {arm: EvidenceRouter(models["text"], models["vision"], directory, papers, params["threshold"],
                                       policy="caption_v1" if arm == "caption_v1" else "legacy") for arm in ARMS}
        rows = []
        for case in cases:
            result, retrieval_ms = retrieve(retriever, case)
            for arm in ARMS:
                row = generation_row(case, "routing", arm, result, retrieval_ms, routers[arm], params["iou"])
                scores = row["scores"]
                row["joint_correct"] = bool(case["answerable"] and scores["correct"] and
                                            scores["citation_region_recall"] == 1 and scores["citation_location_precision"] == 1)
                row.update(mode=params["mode"], vision_requests=sum(
                    c["kind"] == "vision" and bool(c.get("request_issued")) for c in row["trace"]["attempts"]),
                    billed_amount=None)
                rows.append(row)
    save_jsonl(args.output/"per-question.jsonl", rows)
    primary = [r for r in rows if r["doc_id"] not in params["primary_holdout_excludes_docs"]]
    write_json(args.output/"summary.json", {"mode":params["mode"], "split":args.split,
               "lock_sha256":digest(args.lock), "python":platform.python_version(), "platform":platform.platform(),
               "all_questions":summary(rows), "primary_holdout":summary(primary) if args.split == "test" else None})
    with (args.output/"latency.tsv").open("w", encoding="utf8") as out:
        print("question_id", *ARMS, sep="\t", file=out)
        for i in range(0,len(rows),len(ARMS)):
            print(rows[i]["question_id"], *(r["latency_ms"] for r in rows[i:i+len(ARMS)]), sep="\t", file=out)
    print(f"{args.split}: {len(cases)} questions, {len(rows)} policy runs ({params['mode']})")
    return int(any(r["error_type"] is not None for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config","gold","lock"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--split", choices=("tune","test"), default="test")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--exclude-primary-doc", action="append", default=[])
    parser.add_argument("--selection-note")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--visual-dir", type=Path, default=Path("data/visual-evidence"))
    parser.add_argument("--runtime-metadata", type=Path)
    args = parser.parse_args()
    try:
        return run(args)
    except (ImportError, ValueError, OSError) as exc:
        parser.exit(1, f"Routing experiment failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
