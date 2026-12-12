"""Local text question endpoint and PDF page viewer."""

import json
import subprocess
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from threading import Thread
from time import perf_counter
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from .text_rag import InvalidCitation, MilvusTextIndex, generate_answer, load_corpus, resolve_claims


@contextmanager
def local_server(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .03}, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def render_page(paper, page_index: int, *, scale: int = 1200, crop=None, pdf: bytes | None = None) -> bytes:
    if not 0 <= page_index < len(paper.rotations):
        raise ValueError("Page does not exist")
    page = str(page_index + 1)
    crop_args = [] if crop is None else [part for flag, value in zip(("-x", "-y", "-W", "-H"), crop)
                                        for part in (flag, str(value))]
    result = subprocess.run(
        ["pdftoppm", "-f", page, "-l", page, "-cropbox", "-singlefile", "-scale-to", str(scale),
         *crop_args, "-png", "-"],
        input=paper.pdf_bytes() if pdf is None else pdf, capture_output=True, check=True, timeout=30,
    )
    if not result.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Poppler did not render this page")
    return result.stdout


def handler_for(papers: dict, retrieve, generate, demo: bool, multimodal=None, router=None, trace_log=None):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def respond_json(self, status, payload):
            self.respond(status, json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            route = urlsplit(self.path)
            if route.path == "/":
                self.respond(HTTPStatus.OK, files("paper_rag").joinpath("viewer.html").read_bytes(), "text/html; charset=utf-8")
            elif route.path == "/api/mode":
                self.respond_json(HTTPStatus.OK, {"demo": demo, "multimodal": multimodal is not None,
                                                "routed": router is not None,
                                                "branches": list(multimodal.active) if multimodal else [],
                                                "doc_ids": list(papers)})
            elif route.path == "/api/page":
                query = parse_qs(route.query)
                try:
                    paper = papers[query["doc"][0]]
                    image = render_page(paper, int(query["page"][0]))
                except (KeyError, ValueError):
                    self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Document or page unavailable"})
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    self.log_error("PDF render failed: %s", error)
                    self.respond_json(HTTPStatus.BAD_GATEWAY, {"error": "PDF rendering failed; check Poppler and the server log"})
                else:
                    self.respond(HTTPStatus.OK, image, "image/png")
            else:
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})

        def do_POST(self):
            started = perf_counter()
            if self.path != "/api/ask":
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
                return
            request_id = uuid4().hex
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 8192:
                    raise ValueError
                payload = json.loads(self.rfile.read(length))
                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not 0 < len(question.strip()) <= 2000:
                    raise ValueError
                branches = payload.get("branches") if multimodal else None
                doc_ids = payload.get("doc_ids") if multimodal else None
                for values, allowed in ((branches, multimodal.active if multimodal else ()), (doc_ids, papers)):
                    if values is not None and (not isinstance(values, list)
                                               or any(not isinstance(value, str) or value not in allowed for value in values)
                                               or len(values) != len(set(values))):
                        raise ValueError
            except (TypeError, ValueError):
                self.respond_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid question, document scope or retrieval branches",
                                                          "request_id": request_id})
                return
            trace = None
            status = HTTPStatus.OK
            try:
                if router:
                    from .routing import RouteTrace

                    trace = RouteTrace(request_id, started)
                    with trace.stage("retrieval"):
                        retrieval = multimodal.retrieve(question.strip(), doc_ids, branches)
                    result = router.answer(question.strip(), retrieval, request_id, trace)
                elif multimodal:
                    retrieval = multimodal.retrieve(question.strip(), doc_ids, branches)
                    evidence = retrieval.evidence
                    answer = generate(question.strip(), retrieval) if evidence else {"claims": []}
                    result = resolve_claims(answer, evidence, papers)
                else:
                    evidence = retrieve(question.strip())
                    answer = generate(question.strip(), evidence) if evidence else {"claims": []}
                    result = resolve_claims(answer, evidence, papers)
                if multimodal:
                    result["diagnostics"] = retrieval.diagnostics
            except InvalidCitation:
                status = HTTPStatus.UNPROCESSABLE_ENTITY
                result = {
                    "status": "invalid_citation", "claims": [], "citations": {},
                    "error": "The answer was blocked because a citation could not be verified.",
                }
            except Exception as error:
                self.log_error("Question %s failed (%s)", request_id, type(error).__name__)
                status = HTTPStatus.BAD_GATEWAY
                result = {"status": "backend_error", "error": "Answer backend failed"}
            if trace is not None:
                telemetry = trace.observe(result["status"])
                try:
                    trace_log.write(telemetry)
                except OSError as error:
                    self.log_error("Trace write failed for %s (%s)", request_id, type(error).__name__)
                result["routing"] = {key: telemetry[key] for key in (
                    "route", "reasons", "signals", "usage", "stages_ms",
                    "first_model_content_ms", "first_accepted_model_content_ms",
                )}
            self.respond_json(status, {**result, "request_id": request_id})

    return Handler


def run_text_command(args):
    config, papers = load_corpus(args.config)
    demo = args.demo_index is not None
    if demo:
        from .local_demo import DemoTextIndex, write_demo_index

    if args.command == "import-text":
        count = (write_demo_index(args.demo_index, papers) if demo
                 else MilvusTextIndex(config, papers).import_papers(papers))
        print(f"Imported {count} text block(s) into {'the offline demo index' if demo else 'Milvus'}.")
        return

    multimodal = None
    retrieve = None
    router = None
    trace_log = None
    if args.multimodal or args.multimodal_demo or args.routed:
        from .multimodal import build_multimodal

        demo = args.multimodal_demo
        multimodal, generate = build_multimodal(config, args.visual_dir, papers, demo)
        if args.routed:
            from .routing import EvidenceRouter, TraceLog

            settings = config.get("routing", {})
            models = config["models"]
            router = EvidenceRouter(settings.get("text", models["text"]), settings.get("vision", models["vision"]),
                                    args.visual_dir, papers, min_text_coverage=settings.get("min_text_coverage", .25),
                                    policy=settings.get("policy", "legacy"))
            trace_log = TraceLog(args.config.parent / settings.get("trace_log", "../routing-traces.jsonl"))
    elif demo:
        index = DemoTextIndex(args.demo_index)
        retrieve = index.retrieve

        def generate(question, evidence):
            block = evidence[0]
            key = "invalid-demo-id" if args.demo_invalid_citation else block.evidence_id
            return {"claims": [{"text": block.text, "evidence_ids": [key]}]}
    else:
        index = MilvusTextIndex(config, papers)
        retrieve = index.retrieve

        def generate(question, evidence):
            return generate_answer(config["models"]["text"], question, evidence)

    handler = handler_for(papers, retrieve, generate, demo, multimodal, router, trace_log)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
