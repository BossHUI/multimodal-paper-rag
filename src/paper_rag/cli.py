"""Import paper evidence and serve cited answers."""

import argparse
import hashlib
import json
import re
import tomllib
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

from .contracts import Box, Evidence, EvidenceType


def load_samples(config_path: Path) -> tuple[int, int, int]:
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    for name in ("text", "vision"):
        model = config["models"][name]
        endpoint = urlsplit(model["base_url"])
        if model["location"] not in ("local", "remote") or not model["model"]:
            raise ValueError(f"invalid model configuration: {name}")
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
            raise ValueError(f"invalid model endpoint: {name}")
    index = config["index"]
    if not all(isinstance(index[key], str) and index[key] for key in ("backend", "uri", "collection")):
        raise ValueError("invalid index configuration")

    corpus = config["corpus"]
    manifest_path = config_path.parent / corpus["manifest"]
    documents = json.loads(manifest_path.read_text(encoding="utf-8"))["documents"]
    if not documents:
        raise ValueError("manifest must contain at least one document")
    by_id = {}
    for document in documents:
        doc_id = document["doc_id"]
        if not doc_id or doc_id in by_id:
            raise ValueError(f"empty or duplicate doc_id: {doc_id!r}")
        if any(not document[key] for key in ("source", "version", "license")):
            raise ValueError(f"missing source, version or license: {doc_id}")
        rotations = document["page_rotations"]
        if not rotations or any(type(angle) is not int or angle not in (0, 90, 180, 270) for angle in rotations):
            raise ValueError(f"invalid page rotations: {doc_id}")
        pdf = (manifest_path.parent / document["pdf_path"]).read_bytes()
        expected = document["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or hashlib.sha256(pdf).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {doc_id}")
        if not pdf.startswith(b"%PDF-"):
            raise ValueError(f"not a PDF: {doc_id}")
        by_id[doc_id] = document

    question_count = region_count = 0
    question_ids = set()
    questions_path = config_path.parent / corpus["questions"]
    with questions_path.open(encoding="utf-8") as questions:
        for line in questions:
            if not line.strip():
                continue
            question = json.loads(line)
            question_id = question["question_id"]
            if not question_id or question_id in question_ids:
                raise ValueError(f"empty or duplicate question_id: {question_id!r}")
            question_ids.add(question_id)
            document = by_id[question["doc_id"]]
            regions = question["regions"]
            if type(question["answerable"]) is not bool or question["answerable"] != bool(regions):
                raise ValueError(f"inconsistent answerability and reference regions: {question_id}")
            if not question["question"] or not question["reference_answer"]:
                raise ValueError(f"empty question or reference answer: {question_id}")
            for position, region in enumerate(regions):
                evidence = Evidence(
                    evidence_id=f"{question_id}:{position}",
                    doc_id=document["doc_id"],
                    pdf_sha256=document["sha256"],
                    parser_version="manual",
                    page_index=region["page_index"],
                    bbox=Box(*region["bbox"]),
                    type=EvidenceType(region["type"]),
                )
                rotations = document["page_rotations"]
                if evidence.page_index >= len(rotations):
                    raise ValueError(f"page_index out of range: {question_id}: {evidence.page_index}")
                evidence.bbox.rotated(rotations[evidence.page_index])
                region_count += 1
            question_count += 1
    if not question_count:
        raise ValueError("sample questions file is empty")
    return len(by_id), question_count, region_count


def main() -> int:
    parser = argparse.ArgumentParser(description="Index research PDFs and answer questions with cited evidence.")
    parser.add_argument("command", choices=("load-samples", "import-text", "serve", "import-vision", "import-multimodal"))
    sample_config = Path("configs/sample.toml")
    parser.add_argument("--config", type=Path, default=sample_config if sample_config.is_file() else Path("configs/public.toml"))
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--visual-dir", type=Path, default=Path("visual-evidence"))
    parser.add_argument("--multimodal", action="store_true", help="Enable three-branch retrieval on serve")
    parser.add_argument("--routed", action="store_true", help="Serve with dynamic routing and vLLM streaming")
    parser.set_defaults(demo_index=None, demo_invalid_citation=False, visual_demo=False, multimodal_demo=False)
    if find_spec(f"{__package__}.local_demo") is not None:
        parser.add_argument("--demo-index", type=Path, help="Use the offline demo and this local index file")
        parser.add_argument("--demo-invalid-citation", action="store_true")
        parser.add_argument("--visual-demo", action="store_true")
        parser.add_argument("--multimodal-demo", action="store_true", help="Serve the offline three-branch fixture")
    args = parser.parse_args()
    if args.demo_invalid_citation and (args.command != "serve" or args.demo_index is None):
        parser.error("--demo-invalid-citation requires serve with --demo-index")
    if args.routed and (args.command != "serve" or args.multimodal_demo or args.demo_index is not None):
        parser.error("--routed requires serve with configured model endpoints")
    try:
        if args.command == "import-multimodal":
            from .multimodal import BRANCHES, VisualMilvusIndex, read_visual_evidence
            from .text_rag import load_corpus

            config, papers = load_corpus(args.config)
            branches = config["retrieval"].get("branches", BRANCHES)
            vision = [name for name in ("summary", "image") if name in branches]
            if vision:
                records = read_visual_evidence(args.visual_dir, papers)
                index = VisualMilvusIndex(config, args.visual_dir, records)
                for name in vision:
                    print(f"Imported {index.index(name)} evidence record(s) into the {name} collection.")
            return 0
        if args.command == "import-vision":
            from .visual import run_visual_command

            return run_visual_command(args)
        if args.command != "load-samples":
            from .web import run_text_command

            run_text_command(args)
            return 0
        documents, questions, regions = load_samples(args.config)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")
    print(f"Validated {documents} PDF(s), {questions} question(s), {regions} evidence region(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
