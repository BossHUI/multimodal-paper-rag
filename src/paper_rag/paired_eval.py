"""Paired evidence retrieval and image-reading experiment."""
import hashlib
import inspect
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

from .contracts import Box, Evidence, EvidenceType
from .eval_metrics import bbox_values, load_gold, read_jsonl, iou, region_coverage
from .multimodal import Retrieval, asset_path, build_multimodal, multimodal_prompt
from .routing import EvidenceRouter
from .text_rag import load_corpus
from .visual import crop_bounds, fingerprint, png_size, write_atomic, write_json
from .web import render_page, local_server
from .evaluation import RETRIEVAL_VARIANTS, generation_row, metadata, retrieval_row, save_jsonl, visible_region


def reference_images(case, paper, directory, scale):
    """Render only gold pixels; neither answers nor annotations enter the prompt."""
    rows = []
    pdf = paper.pdf_bytes()
    for region in case["regions"]:
        page = region["page_index"]
        box = Box(*region["bbox"])
        view = box.rotated(paper.rotations[page])
        key = fingerprint(paper.doc_id, paper.digest, page, region, scale)
        name = key + ".png"
        if not (directory / name).exists():
            width, height = png_size(render_page(paper, page, scale=scale, pdf=pdf))
            pixels = [v * size for v, size in zip(bbox_values(view), (width,height,width,height))]
            crop = render_page(paper, page, scale=scale, crop=crop_bounds(pixels,width,height), pdf=pdf)
            write_atomic(directory / name, crop)
        rows.append(Evidence(key,paper.doc_id,paper.digest,"gold-bbox",page,box,
                             EvidenceType(region["type"]),asset_uri=name))
    return Retrieval(rows, {r.evidence_id for r in rows}, {}, label_image_presence=False)


def page_diagnostic(case, retrieved, paper, source_dir, directory, scale, target_id):
    candidates = [row for row in retrieved.evidence if row.evidence_id in retrieved.image_ids]
    scored = [(iou(bbox_values(row.bbox), ref["bbox"]), row.evidence_id)
              for row in candidates for ref in case["regions"]
              if row.page_index == ref["page_index"] and row.type == ref["type"]
              and (target_id is None or row.evidence_id == target_id)]
    if not scored or max(scored)[0] <= 0:
        raise ValueError("No retrieved crop overlaps the selected reference on its original page")
    _, target_id = max(scored)
    selected = []
    for row in retrieved.evidence:
        if row.evidence_id in retrieved.image_ids:
            if row.evidence_id == target_id:
                name = fingerprint("page", row.pdf_sha256, row.page_index, scale) + ".png"
                data = render_page(paper, row.page_index, scale=scale)
            else:
                name = fingerprint("unchanged", row.evidence_id) + ".png"
                data = asset_path(source_dir, row).read_bytes()
            write_atomic(directory / name, data)
            row = replace(row, asset_uri=name)
        selected.append(row)
    return replace(retrieved, evidence=selected), target_id


def trial(case, name, result, router, threshold, latency=0):
    row = generation_row(case,"generation",name,result,latency,router,threshold)
    attempt = next(iter(row["trace"]["attempts"]), {})
    row["input_images"] = attempt.get("input_images")
    row["input_image_ids"] = attempt.get("input_image_evidence_ids")
    row["requested_candidate_order"] = [e.evidence_id for e in result.evidence]
    row["geometric_joint"] = (bool(row["scores"]["correct"] and row["scores"]["citation_region_recall"] == 1
                                  and row["scores"]["citation_location_precision"] == 1) if case["answerable"] else None)
    return row


def summaries(pairs, reviews):
    by_review = {r["review_id"]: r for r in reviews}
    output = {}
    for kind in ["all", *sorted({p["type"] for p in pairs})]:
        group = [p for p in pairs if kind == "all" or p["type"] == kind]
        stats = {"questions":len(group), "answerable":sum(p["answerable"] for p in group),
                 "no_crop": sum(p["retrieval_failure_no_crop"] for p in group),
                 "no_image_for_visual_question":sum(p["retrieval_failure_no_crop"] and p["visual_reference"] for p in group),
                 "flips": {label: sum(p["answerable"] and p["flip"] == label for p in group)
                           for label in ("wrong_to_correct","correct_to_wrong","both_correct","both_wrong","error")},
                 "retrieval":{}, "generation":{}}
        located = [p for p in group if p["visual_crop_coverage"] == 1]
        stats["with_image_correct_given_all_visual_regions_found"] = {
            "numerator": sum(p["arms"]["with_image"]["scores"]["correct"] for p in located),
            "denominator": len(located),
        }
        for variant in RETRIEVAL_VARIANTS:
            metrics = [p["retrieval"][variant]["scores"] for p in group if p["answerable"]]
            stats["retrieval"][variant] = {key: {"sum":sum(m[key] for m in metrics), "n":len(metrics)}
                                          for key in (metrics[0] if metrics else {}) if key.startswith(("recall@","page_hit@"))}
        for variant in ("without_image","with_image","oracle_crop"):
            included = [p for p in group if p["arms"].get(variant) is not None]
            counts = Counter(answerable=0,correct=0,geometric_joint=0,confirmed_joint=0,
                             joint_review_pending=0,unanswerable=0,correct_refusal=0)
            for p in included:
                arm = p["arms"][variant]
                if p["answerable"]:
                    counts["answerable"] += 1
                    counts["correct"] += int(arm["scores"]["correct"])
                    if arm["geometric_joint"]:
                        counts["geometric_joint"] += 1
                        flags = [by_review[k]["supports_claim"] for k in arm["review_ids"]]
                        if flags and all(v is True for v in flags):
                            counts["confirmed_joint"] += 1
                        elif False not in flags:
                            counts["joint_review_pending"] += 1
                else:
                    counts["unanswerable"] += 1
                    counts["correct_refusal"] += int(arm["status"] == "insufficient_evidence")
            stats["generation"][variant] = dict(counts)
            for label, numerator, denominator in (
                ("answer_accuracy","correct","answerable"),
                ("verified_complete_rate","confirmed_joint","answerable"),
                ("refusal_accuracy","correct_refusal","unanswerable"),
            ):
                stats["generation"][variant][label] = {
                    "numerator": counts[numerator], "denominator": counts[denominator],
                    "rate": counts[numerator] / counts[denominator] if counts[denominator] else None,
                }
        output[kind] = stats
    return output


def observed_errors(pairs, reviews, mode):
    if mode != "live_services":
        return []
    unsupported = {r["review_id"] for r in reviews if r["supports_claim"] is False}
    errors = []
    for p in pairs:
        row = p["arms"]["with_image"]
        if row["status"] == "backend_error":
            continue
        reasons = []
        if not row["scores"]["correct"]:
            reasons.append("answer_or_refusal")
        if p["answerable"] and not row["geometric_joint"] and row["scores"]["correct"]:
            reasons.append("citation_location")
        if unsupported.intersection(row["review_ids"]):
            reasons.append("citation_does_not_support_claim")
        if reasons:
            errors.append({"question_id": p["question_id"], "question": p["question"], "reasons": reasons,
                           "status": row["status"], "flip": p["flip"], "no_crop": p["retrieval_failure_no_crop"],
                           "claims": row["claims"], "reference_answer": p["reference_answer"],
                           "citations": row["citations"], "request_id": row["request_id"]})
    return errors


def merge_reviews(args):
    pairs = read_jsonl(args.review_run/"paired.jsonl")
    reviews = read_jsonl(args.review_run/"claim-review.jsonl")
    keyed = {r["review_id"]:r for r in reviews}
    seen = set()
    for r in read_jsonl(args.reviews):
        key = r["review_id"]
        if key in seen or key not in keyed or type(r.get("supports_claim")) is not bool or not r.get("reviewer","").strip():
            raise ValueError("Invalid, duplicate or foreign claim review")
        seen.add(key)
        keyed[key].update(reviewer=r["reviewer"],supports_claim=r["supports_claim"])
    args.output.mkdir(parents=True,exist_ok=False)
    save_jsonl(args.output/"claim-review.jsonl",reviews)
    mode = json.loads((args.review_run/"run.json").read_text(encoding="utf8"))["mode"]
    save_jsonl(args.output/"observed-errors.jsonl", observed_errors(pairs, reviews, mode))
    write_json(args.output/"paired-summary.json",{"mode":mode,"groups":summaries(pairs,reviews)})
    return 0


def run_paired(args):
    config, papers = load_corpus(args.config)
    cases = [r for r in load_gold(args.gold,papers) if r["split"] == args.split]
    settings = config["retrieval"]
    if not cases or set(settings["branches"]) != {"text","summary","image"} or max(args.top_k)>min(settings["branch_limit"],settings["final_limit"]):
        raise ValueError("Select a nonempty split and enable all branches with sufficient candidate budgets")
    if args.page_case and args.page_case not in {c["question_id"] for c in cases}:
        raise ValueError("Page diagnostic ID is outside this split")
    for doc_id in {c["doc_id"] for c in cases}:
        papers[doc_id].pdf_bytes()
    mock = args.paired_mock
    mode = "interface_mock" if mock else "live_services"
    model = config["models"]["vision"]
    if not mock and not (model.get("revision") and args.runtime_metadata):
        raise ValueError("Set models.vision.revision and provide --runtime-metadata with served model and revision")
    if not mock:
        runtime = json.loads(args.runtime_metadata.read_text(encoding="utf8"))
        if model["revision"].strip().lower() in {"main","master","latest","head"}:
            raise ValueError("Use a fixed served model revision")
        if any(runtime.get(k)!=model[k] for k in ("model","revision")):
            raise ValueError("Runtime model/revision does not match configuration")
    if bool(args.page_case) != bool(args.page_reason) or (args.page_evidence and not args.page_case):
        raise ValueError("Use --page-case and --page-reason together, optionally with --page-evidence")
    args.output.mkdir(parents=True,exist_ok=False)
    oracle_dir = args.output/"reference-images"
    scale = config["visual"]["scale"]
    reviews, pairs = [], []
    with ExitStack() as stack:
        if mock:
            from .eval_fixture import paired_fixture
            assets = args.output/"mock-assets"
            retriever, handler = paired_fixture(settings,papers,assets,cases,scale)
            vision = {"model":"mock-v1","base_url":stack.enter_context(local_server(handler))+"/v1"}
        else:
            assets = args.visual_dir
            retriever, _ = build_multimodal(config,assets,papers,False)
            vision = model
        router = EvidenceRouter(vision,vision,assets,papers)
        oracle_router = EvidenceRouter(vision,vision,oracle_dir,papers)
        meta = metadata(args,config,read_jsonl(args.gold),papers,{"vision": {"model":vision["model"],"revision":vision.get("revision")}},assets)
        meta.update(mode=mode,prompt_sha256=fingerprint(inspect.getsource(multimodal_prompt)),
                    query_order=[c["question_id"] for c in cases],oracle_directory=str(oracle_dir.resolve()))
        meta["params"]["vision_timeout_seconds"] = vision.get("timeout_seconds", 90)
        meta["params"]["timing_scope"] = "shared three-branch search plus variant-specific fusion"
        meta["params"]["stream"] = True
        meta["params"]["response_format"] = "json_object"
        if not mock:
            meta["models"].update({k: {v: config["models"][k].get(v) for v in ("model","revision")}
                                   for k in ("embedding","image_embedding")})
            meta["visual_report_sha256"] = hashlib.sha256((assets/"report.json").read_bytes()).hexdigest()
        write_json(args.output/"run.json",meta)
        for case in cases:
            qid = case["question_id"]
            pair = {k:case[k] for k in ("question_id","question","type","answerable","doc_id","regions","reference_answer")}
            pair.update(mode=mode,retrieval={},arms={})
            started = perf_counter()
            frozen = retriever.search_branches(case["question"], [case["doc_id"]], retriever.active)
            search_ms = (perf_counter() - started) * 1000
            for variant, branches in RETRIEVAL_VARIANTS.items():
                started = perf_counter()
                result = retriever.fuse(frozen, branches)
                duration = round(search_ms + (perf_counter() - started) * 1000, 3)
                pair["retrieval"][variant] = retrieval_row(case,variant,result,duration,args.top_k,args.iou)
            result = replace(result, label_image_presence=False)
            arms = pair["arms"]
            arms["without_image"] = trial(case,"without_image",replace(result,image_ids=set()),router,args.iou,duration)
            arms["with_image"] = trial(case,"with_image",result,router,args.iou,duration)
            paper = papers[case["doc_id"]]
            arms["oracle_crop"] = (trial(case,"oracle_crop",reference_images(case,paper,oracle_dir,scale),oracle_router,args.iou)
                                   if case["answerable"] else None)
            visual_refs = [r for r in case["regions"] if r["type"] != "text"]
            attached = [visible_region(e) for e in result.evidence if e.evidence_id in result.image_ids]
            pair["visual_crop_coverage"] = region_coverage(attached, {**case,"regions":visual_refs}, args.iou)
            pair["visual_reference"] = bool(visual_refs)
            pair["retrieval_failure_no_crop"] = not result.image_ids
            a,b = arms["without_image"],arms["with_image"]
            if a["requested_candidate_order"] != b["requested_candidate_order"]:
                raise RuntimeError("Candidate order drifted between paired arms")
            if a["trace"]["attempts"][0].get("text_input_sha256") != b["trace"]["attempts"][0].get("text_input_sha256") and not (a["error_type"] or b["error_type"]):
                raise RuntimeError("Text changed between paired arms")
            pair["flip"] = ("error" if a["error_type"] or b["error_type"] else
                            { (False,True):"wrong_to_correct",(True,False):"correct_to_wrong",
                              (True,True):"both_correct",(False,False):"both_wrong"}[a["scores"]["correct"],b["scores"]["correct"]])
            if args.page_case == qid:
                try:
                    if b["error_type"] or b["scores"]["correct"]:
                        raise ValueError("Page diagnostic requires an incorrect crop-arm response")
                    full, target_id = page_diagnostic(case,result,paper,assets,oracle_dir,scale,args.page_evidence)
                except ValueError as error:
                    pair["page_diagnostic_skipped"] = str(error)
                else:
                    diagnostic = trial(case,"whole_page",full,oracle_router,args.iou)
                    diagnostic.update(replaced_crop_id=target_id, reason=args.page_reason,
                                      citation_extent="original candidate box", score_scope="diagnostic_only")
                    pair["whole_page_diagnostic"] = diagnostic
            for variant,arm in arms.items():
                if arm is None:
                    continue
                arm["review_ids"] = []
                for i,claim in enumerate(arm["claims"]):
                    key = fingerprint(qid,variant,arm["request_id"],i)
                    arm["review_ids"].append(key)
                    reviews.append(dict(review_id=key,question_id=qid,variant=variant,question=case["question"],claim=claim,
                                        citations=[c for c in arm["citations"] if c["evidence_id"] in claim["evidence_ids"]],
                                        pdf_path=str(paper.path.resolve()),asset_root=str((oracle_dir if variant=="oracle_crop" else assets).resolve()),
                                        reviewer=None,supports_claim=None))
            pairs.append(pair)
    save_jsonl(args.output/"paired.jsonl",pairs)
    save_jsonl(args.output/"claim-review.jsonl",reviews)
    save_jsonl(args.output/"observed-errors.jsonl", observed_errors(pairs, reviews, mode))
    write_json(args.output/"paired-summary.json",{"mode":mode,"groups":summaries(pairs,reviews)})
    print(f"{mode}: {len(pairs)} paired records; {len(reviews)} claims for review")
    return int(any(arm and arm["error_type"] for p in pairs for arm in [*p["arms"].values(),p.get("whole_page_diagnostic")]))

