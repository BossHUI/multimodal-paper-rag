"""Load paper-disjoint annotations and score versioned PDF evidence."""

import json
import math
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from statistics import mean

from .contracts import Box, EvidenceType


UNITS = {
    "cm": {"cm": "1", "centimeter": "1", "centimeters": "1", "mm": ".1", "m": "100"},
    "°C": {"°C": "1", "C": "1", "celsius": "1"},
    "s": {"s": "1", "sec": "1", "second": "1", "seconds": "1", "ms": ".001"},
    "h": {"h": "1", "hour": "1", "hours": "1", "min": str(Decimal(1) / 60)},
}
TYPES = {"text", "figure", "table", "formula", "multi_region", "unanswerable"}


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path.name}:{line_number}: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def load_gold(path, papers):
    cases = read_jsonl(path)
    paper_splits, digest_splits, ids = {}, {}, set()
    if not cases:
        raise ValueError("The gold set is empty")
    for row in cases:
        key, split = row["question_id"], row["split"]
        paper = papers.get(row["doc_id"])
        if not key or key in ids or split not in {"tune", "test"}:
            raise ValueError(f"Invalid or duplicate question: {key}")
        ids.add(key)
        if paper is None or paper.digest != row["pdf_sha256"]:
            raise ValueError(f"Unknown or mismatched PDF version: {key}")
        if paper_splits.setdefault(paper.doc_id, split) != split or digest_splits.setdefault(paper.digest, split) != split:
            raise ValueError(f"Same paper or PDF hash occurs in both splits: {key}")
        if (row["type"] not in TYPES or type(row["answerable"]) is not bool or
                row["answerable"] != bool(row["regions"]) or
                row["answerable"] == (row["type"] == "unanswerable") or
                not row["reference_answer"].strip() or not row["question"].strip()):
            raise ValueError(f"Invalid question type or answerability: {key}")
        for region in row["regions"]:
            if type(region["page_index"]) is not int or not 0 <= region["page_index"] < len(paper.rotations):
                raise ValueError(f"Invalid page index: {key}")
            Box(*region["bbox"])
            EvidenceType(region["type"])
        if row["type"] == "multi_region" and len(row["regions"]) < 2:
            raise ValueError(f"A multi-region item requires two or more regions: {key}")
        if numeric := row.get("numeric"):
            if (not row["answerable"] or not numeric["unit"] or
                    any(type(numeric[field]) not in (int, float) or not math.isfinite(numeric[field])
                        for field in ("value", "abs_tolerance")) or numeric["abs_tolerance"] < 0):
                raise ValueError(f"Invalid numeric reference: {key}")
    return cases


def bbox_values(box):
    return [box.x0, box.y0, box.x1, box.y1]


def iou(a, b):
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    intersection = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return intersection / ((x1 - x0) * (y1 - y0) + (u1 - u0) * (v1 - v0) - intersection)


def region_matches(row, gold, reference, threshold):
    return (row["doc_id"] == gold["doc_id"] and row["pdf_sha256"] == gold["pdf_sha256"]
            and row["page_index"] == reference["page_index"] and row["type"] == reference["type"]
            and iou(row["bbox"], reference["bbox"]) >= threshold)


def region_coverage(rows, gold, threshold):
    references = gold["regions"]
    if not references:
        return None
    return sum(any(region_matches(row, gold, region, threshold) for row in rows) for region in references) / len(references)


def numeric_correct(answer, target):
    aliases = UNITS.get(target["unit"], {target["unit"]: "1"})
    multiplier = {key.casefold(): Decimal(value) for key, value in aliases.items()}
    units = "|".join(re.escape(key) for key in sorted(aliases, key=len, reverse=True))
    pattern = rf"(?<![\w.,])([+−-]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*({units})(?![\w°])"
    values = [
        Decimal(number.replace(",", "").replace("−", "-")) * multiplier[unit.casefold()]
        for number, unit in re.findall(pattern, answer, re.IGNORECASE)
    ]
    value, tolerance = Decimal(str(target["value"])), Decimal(str(target["abs_tolerance"]))
    return bool(values) and all(abs(candidate - value) <= tolerance for candidate in values)


def normalize_answer(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"[\w]+|[=+*/−-]", value))


def generation_scores(gold, result, citations, threshold):
    answered = result["status"] == "answered"
    abstained = result["status"] == "insufficient_evidence"
    text = "; ".join(claim["text"] for claim in result.get("claims", []))
    numeric = None
    if gold["answerable"]:
        if target := gold.get("numeric"):
            numeric = answered and numeric_correct(text, target)
            correct = numeric
        else:
            correct = answered and normalize_answer(text) in {
                normalize_answer(alias) for alias in [gold["reference_answer"], *gold.get("answer_aliases", [])]
            }
    else:
        correct = abstained
    return {"correct": correct, "numeric_correct": numeric, "refused": abstained, "answered": answered,
            "citation_region_recall": region_coverage(citations, gold, threshold),
            "citation_location_precision": sum(
                any(region_matches(cite, gold, ref, threshold) for ref in gold["regions"]) for cite in citations
            ) / len(citations) if citations else None}


def mean_present(values):
    selected = [value for value in values if value is not None]
    return mean(selected) if selected else None


def percentiles(values):
    ordered = sorted(value for value in values if value is not None)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None for p in (50, 95)}


def aggregate(rows):
    output = {}
    for experiment, variant in sorted({(row["experiment"], row["variant"]) for row in rows}):
        group = [row for row in rows if (row["experiment"], row["variant"]) == (experiment, variant)]
        types = {}
        for kind in ["all", *sorted({row["type"] for row in group})]:
            typed = [row for row in group if kind == "all" or row["type"] == kind]
            fields = sorted({key for row in typed for key in row["scores"]})
            types[kind] = {"count": len(typed), **{
                field: mean_present([row["scores"].get(field) for row in typed]) for field in fields
            }}
            if experiment != "retrieval":
                types[kind]["outcomes"] = dict(Counter(row["status"] for row in typed))
                types[kind]["false_refusal_rate"] = mean_present(
                    [row["scores"]["refused"] for row in typed if row["answerable"]])
                types[kind]["correct_refusal_rate"] = mean_present(
                    [row["scores"]["refused"] for row in typed if not row["answerable"]])
                types[kind]["unanswerable_answer_rate"] = mean_present(
                    [row["scores"]["answered"] for row in typed if not row["answerable"]])
                types[kind]["vision_call_share"] = mean_present(
                    [any(call["kind"] == "vision" for call in row["trace"]["attempts"]) for row in typed])
                types[kind]["latency_ms"] = percentiles([row["latency_ms"] for row in typed])
                for token in ("prompt_tokens", "completion_tokens"):
                    reported = [row["trace"]["usage"][token] for row in typed]
                    types[kind][token] = {"total_reported": sum(value for value in reported if value is not None),
                                           "missing_requests": reported.count(None)}
        output.setdefault(experiment, {})[variant] = types
    return output
