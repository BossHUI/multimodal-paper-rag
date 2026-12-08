"""Replay a fixed JSONL question set against the routed gateway."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def ask(base_url, question, scope, timeout):
    started = perf_counter()
    payload = {"question": question}
    if scope:
        payload["doc_ids"] = scope
    request = Request(base_url + "/api/ask", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.load(response)
        status = body["status"]
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
        return {"status": type(error).__name__}
    routing = body.get("routing", {})
    return {"status": status, "route": routing.get("route"), "request_id": body.get("request_id"),
            "client_ms": round((perf_counter() - started) * 1000, 3),
            "upstream_accepted_first_content_ms": routing.get("first_accepted_model_content_ms")}


def quantiles(values):
    ordered = sorted(value for value in values if value is not None)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] if ordered else None
            for p in (50, 95)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    sample = Path("samples/questions.jsonl")
    parser.add_argument("--questions", type=Path, default=sample if sample.is_file() else Path("data/gold.jsonl"))
    parser.add_argument("--mode", choices=("gpu", "interface-mock"), required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--scoped", action="store_true", help="Apply doc_id from each JSONL row")
    args = parser.parse_args()
    if args.repeat < 1 or args.concurrency < 1 or args.warmup < 0 or args.timeout <= 0:
        parser.error("repeat/concurrency/timeout must be positive and warmup nonnegative")
    base_url = args.base_url.rstrip("/")
    report = {"mode": args.mode, "timestamp": datetime.now(timezone.utc).isoformat(),
              "gateway": base_url, "questions": str(args.questions), "repeat": args.repeat,
              "concurrency": args.concurrency, "warmup": args.warmup}
    try:
        with urlopen(base_url + "/api/mode", timeout=min(args.timeout, 5)) as response:
            mode = json.load(response)
        if not mode.get("routed") or bool(mode.get("demo")) != (args.mode == "interface-mock"):
            raise ValueError("Gateway mode does not match the requested routed benchmark label")
    except (HTTPError, URLError, TimeoutError, ValueError) as error:
        print(json.dumps({**report, "status": "unavailable", "reason": str(error)}, indent=2))
        return 2

    questions = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not questions:
        parser.error("questions file is empty")

    def run(item):
        scope = [item["doc_id"]] if args.scoped and item.get("doc_id") else None
        return ask(base_url, item["question"], scope, args.timeout)

    for index in range(args.warmup):
        run(questions[index % len(questions)])
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(run, questions * args.repeat))
    duration = perf_counter() - started
    success = {"answered", "insufficient_evidence"}
    ok = [row for row in results if row["status"] in success]
    report.update(status="complete" if len(ok) == len(results) else "failed_requests",
                  requests=len(results), successful=len(ok), successful_requests_per_second=round(len(ok) / duration, 3),
                  outcomes=dict(Counter(row["status"] for row in results)),
                  routes=dict(Counter(row["route"] for row in ok)),
                  client_ms=quantiles([row["client_ms"] for row in ok]),
                  upstream_accepted_first_content_ms=quantiles([row["upstream_accepted_first_content_ms"] for row in ok]),
                  request_ids=[row["request_id"] for row in ok])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(len(ok) != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
