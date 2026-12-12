"""Explainable routing, vLLM-compatible SSE and per-request observations."""

import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.request import Request, urlopen

from hashlib import sha256

from .contracts import EvidenceType
from .multimodal import Retrieval, multimodal_prompt
from .text_rag import InvalidCitation, resolve_claims, text_prompt


VISUAL_INTENT = re.compile(
    r"\b(chart|plot|figure|diagram|table|formula|equation|axis|axes|legend|"
    r"bar height|slope|curve|trend|cell value)\b|图表|图中|图[一二三四五六七八九十\d]|"
    r"表格|表中|公式|方程|曲线|横轴|纵轴|图例|趋势|第.{0,4}行",
    re.IGNORECASE,
)
STOPWORDS = set(
    "a an the is was were are can could does do did has have how what which where when whom "
    "who of for to from in at on and be by with as it this that their they about please".split()
)
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def terms(text: str) -> set[str]:
    english = set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS
    for han in re.findall(r"[\u3400-\u9fff]+", text):
        english.update(han[i:i + 2] for i in range(len(han) - 1))
    return english


def elapsed(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


class RouteTrace:
    def __init__(self, request_id: str, started: float | None = None):
        self.request_id = request_id
        self.start = perf_counter() if started is None else started
        self.path = None
        self.signals = {}
        self.reasons = []
        self.attempts = []
        self.stages = {}

    @contextmanager
    def stage(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.stages[name] = round(self.stages.get(name, 0) + elapsed(start), 3)

    def observe(self, outcome):
        first = next((entry["first_request_content_ms"] for entry in self.attempts
                      if entry["first_request_content_ms"] is not None), None)
        accepted = next((entry["first_request_content_ms"] for entry in self.attempts
                         if entry["outcome"] == "accepted"), None)
        usage = {}
        for field in USAGE_FIELDS:
            parts = [entry["usage"].get(field) for entry in self.attempts]
            usage[field] = sum(parts) if all(value is not None for value in parts) else None
        return {"request_id": self.request_id, "timestamp": datetime.now(timezone.utc).isoformat(), "outcome": outcome,
                "route": self.path, "reasons": self.reasons, "signals": self.signals,
                "attempts": self.attempts, "usage": usage, "stages_ms": {**self.stages, "total": elapsed(self.start)},
                "first_model_content_ms": first, "first_accepted_model_content_ms": accepted}


class TraceLog:
    def __init__(self, path: Path):
        self.path = path
        self.lock = Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

    def write(self, record: dict):
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self.lock, self.path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")


def sse_messages(response):
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        elif not line and data:
            yield "\n".join(data)
            data.clear()
    if data:
        yield "\n".join(data)


def stream_chat(config: dict, payload: dict, request_id: str, attempt: dict, request_started: float):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
               "X-Request-Id": request_id}
    if key_env := config.get("api_key_env"):
        token = os.environ.get(key_env)
        if not token:
            raise ValueError(f"Set {key_env} before using this model endpoint")
        headers["Authorization"] = f"Bearer {token}"
    body = {"model": config["model"], **payload, "stream": True,
            "stream_options": {"include_usage": True}, "response_format": {"type": "json_object"}}
    url = config["base_url"].rstrip("/") + "/chat/completions"
    request = Request(url, json.dumps(body, ensure_ascii=False).encode(), headers)
    started = perf_counter()
    parts = []
    completed = False
    attempt["request_issued"] = True
    with urlopen(request, timeout=config.get("timeout_seconds", 90)) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("Expected a vLLM-compatible event stream")
        for event in sse_messages(response):
            if event == "[DONE]":
                completed = True
                break
            chunk = json.loads(event)
            if "error" in chunk:
                raise ValueError("Model stream reported an error")
            if isinstance(chunk.get("usage"), dict):
                for field in USAGE_FIELDS:
                    value = chunk["usage"].get(field)
                    if type(value) is int and value >= 0:
                        attempt["usage"][field] = value
            if isinstance(chunk.get("metrics"), dict):
                value = chunk["metrics"].get("time_to_first_token_ms")
                if type(value) in (int, float) and value >= 0 and math.isfinite(value):
                    attempt["server_ttft_ms"] = value
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str) and content:
                    if content.strip() and attempt["first_content_ms"] is None:
                        now = perf_counter()
                        attempt["first_content_ms"] = round((now - started) * 1000, 3)
                        attempt["first_request_content_ms"] = round((now - request_started) * 1000, 3)
                    parts.append(content)
                if choice.get("finish_reason"):
                    attempt["finish_reason"] = choice["finish_reason"]
    if not completed or attempt["finish_reason"] not in ("stop", "eos_token"):
        raise ValueError("Model stream ended without a complete answer")
    output = "".join(parts)
    attempt["output_chars"] = len(output)
    return json.loads(output)


# A caption may answer a question about the figure without supplying its pixels.
CAPTION_REFERENCE = re.compile(r"\b(fig(?:ure)?|table)\.?\s*(\d+)\b", re.I)
NUMBER_REQUEST = re.compile(r"\b(how many|how much|number of|unit|duration|percentage|percent)\b", re.I)
QUANTITY = re.compile(r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|hundred)\b", re.I)
UNITS = re.compile(r"\b(seconds?|minutes?|hours?|ms|kg|cm|mm|percent(?:age)?)\b|%", re.I)
CAPTION_STOP = {"figure","fig","table","caption","according","how","many","much","number","unit"}


def caption_units(text):
    units = {"%" if m.group().lower().startswith("percent") else m.group().lower()
             for m in UNITS.finditer(text)}
    return {u[:-1] if u in {"seconds", "minutes", "hours"} else u for u in units}


def caption_support(question, passages, threshold):
    """Require the cited figure/table number and local support in its caption."""
    numeric = bool(NUMBER_REQUEST.search(question) or UNITS.search(question))
    reference = CAPTION_REFERENCE.search(question)
    signals = {"quantity_requested": numeric, "supporting_caption": None}
    if not reference or not re.search(r"\bcaption\b", question, re.I):
        return signals
    kind = "table" if reference[1].lower() == "table" else "fig"
    anchor = re.compile(r"^\s*" + (r"fig(?:ure)?" if kind == "fig" else kind) +
                        r"\.?\s*" + reference[2] + r"\b[.:]?\s*", re.I)
    focus = {word.rstrip("s") for word in terms(question) - CAPTION_STOP if not word.isdigit()}
    requested_units = caption_units(question)
    for passage in passages:
        match = anchor.match(passage.text)
        if not match:
            continue
        body = passage.text[match.end():]
        words = {word.rstrip("s") for word in terms(body)}
        if not focus or len(focus & words) / len(focus) < threshold:
            continue
        if numeric:
            supported = False
            for sentence in re.split(r"(?<=[.!?])\s+", body):
                units = caption_units(sentence)
                if not requested_units <= units or ({"unit", "units"} & terms(question) and not units):
                    continue
                for quantity in QUANTITY.finditer(sentence):
                    around = sentence[max(0,quantity.start()-40):quantity.end()+40]
                    if focus & {w.rstrip("s") for w in terms(around)}:
                        supported = True
                        break
                if supported:
                    break
            if not supported:
                continue
        signals["supporting_caption"] = passage.evidence_id
        break
    return signals


class EvidenceRouter:
    def __init__(self, text_model, vision_model, directory, papers, min_text_coverage=.25, policy="legacy"):
        if policy not in {"legacy","caption_v1"}:
            raise ValueError("Unknown routing policy")
        self.policy = policy
        if not 0 < min_text_coverage <= 1:
            raise ValueError("min_text_coverage must be in (0, 1]")
        self.models = {"text": text_model, "vision": vision_model}
        self.directory = directory
        self.papers = papers
        self.threshold = min_text_coverage

    def answer(self, question, retrieval: Retrieval, request_id: str, trace: RouteTrace):
        with trace.stage("routing"):
            text = [row for row in retrieval.evidence if row.type == EvidenceType.TEXT and row.text]
            images = [row for row in retrieval.evidence if row.evidence_id in retrieval.image_ids and row.asset_uri]
            tokens = terms(question)
            coverage = max((len(tokens & terms(row.text)) / len(tokens) for row in text), default=0) if tokens else 0
            visual_intent = bool(VISUAL_INTENT.search(question))
            relevant_image = any(tokens & terms((row.caption or "") + " " + (row.summary or "")) for row in images)
            same_page = any(
                (body.doc_id, body.page_index) == (image.doc_id, image.page_index) and tokens & terms(body.text)
                for body in text for image in images
            )
            trace.signals = {"visual_intent": visual_intent, "text_blocks": len(text), "image_blocks": len(images),
                             "best_text_term_coverage": round(coverage, 4), "min_text_coverage": self.threshold,
                             "visual_context_matches": relevant_image, "same_page_text_matches": same_page}
            vision = replace(retrieval, image_ids={image.evidence_id for image in images})
            support = None
            if self.policy == "caption_v1":
                signals = caption_support(question, text, self.threshold)
                trace.signals.update(signals)
                support = signals["supporting_caption"]
            if support:
                trace.path = "text_direct"
                trace.reasons.append("requested_caption_has_matching_evidence")
            elif visual_intent and images:
                trace.path = "vision_direct"
                trace.reasons.append("visual_intent_and_image_evidence")
            elif not visual_intent and coverage >= self.threshold:
                trace.path = "text_direct"
                trace.reasons.append("body_text_meets_coverage_threshold")
            elif not visual_intent and images and relevant_image:
                trace.path = "vision_direct"
                trace.reasons.append("weak_text_coverage_and_relevant_image")
            else:
                trace.path = "insufficient_evidence"
                trace.reasons.append("visual_intent_without_image" if visual_intent else "no_sufficient_text_or_relevant_image")

        if trace.path == "vision_direct":
            return self.attempt("vision", question, vision.evidence, request_id, trace, vision)
        if trace.path == "text_direct":
            result = self.attempt("text", question, text, request_id, trace)
            if result["status"] == "insufficient_evidence" and images and (relevant_image or same_page):
                trace.path = "text_to_vision"
                trace.reasons.append("text_model_abstained_with_related_image_available")
                return self.attempt("vision", question, vision.evidence, request_id, trace, vision)
            if result["status"] == "insufficient_evidence":
                trace.reasons.append("text_model_abstained_without_related_image")
            return result
        return {"status": "insufficient_evidence", "claims": [], "citations": {}}

    def attempt(self, model_kind, question, evidence, request_id, trace, vision=None):
        config = self.models[model_kind]
        attempt = {"kind": model_kind, "model": config["model"], "usage": {}, "finish_reason": None,
                   "first_content_ms": None, "first_request_content_ms": None, "outcome": "backend_error"}
        trace.attempts.append(attempt)
        with trace.stage(f"{model_kind}_prompt"):
            payload = (multimodal_prompt(self.directory, question, vision) if vision is not None
                       else text_prompt(question, evidence))
            parts = []
            for message in payload["messages"]:
                content = message["content"]
                parts.extend(content if isinstance(content, list) else [{"type": "text", "text": content}])
            attempt.update({
                "input_evidence_ids": [row.evidence_id for row in evidence],
                "input_image_evidence_ids": sorted(vision.image_ids) if vision else [],
                "input_text_chars": sum(len(part["text"]) for part in parts if part["type"] == "text"),
                "input_images": sum(part["type"] == "image_url" for part in parts),
                "max_tokens": payload["max_tokens"],
                "temperature": payload["temperature"],
                "server_ttft_ms": None,
            })
            if vision is not None and not vision.label_image_presence:
                text_parts = [p["text"] for p in parts if p["type"] == "text"]
                attempt["text_input_sha256"] = sha256(json.dumps(text_parts).encode()).hexdigest()
                attempt["image_url_sha256"] = [sha256(p["image_url"]["url"].encode()).hexdigest()
                                              for p in parts if p["type"] == "image_url"]
        with trace.stage(f"{model_kind}_generation"):
            start = perf_counter()
            try:
                answer = stream_chat(config, payload, request_id, attempt, trace.start)
            finally:
                attempt["duration_ms"] = elapsed(start)
        with trace.stage("citation_validation"):
            try:
                result = resolve_claims(answer, evidence, self.papers)
            except InvalidCitation:
                attempt["outcome"] = "invalid_citation"
                raise
        attempt["outcome"] = "accepted" if result["status"] == "answered" else "insufficient_evidence"
        return result
