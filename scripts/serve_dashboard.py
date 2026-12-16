"""Lightweight local Control Tower server for live Copilot Q&A over pipeline artefacts.

Serves `outputs/dashboard.html` on http://127.0.0.1:8050 and exposes:
  * GET  /api/health       -> status + dataset/LLM readiness
  * POST /api/copilot/ask  -> grounded RAG + policy-verified Q&A logged to llm_audit_log.jsonl

Run:
  python scripts/serve_dashboard.py --config config/default.yaml --port 8050
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpi_engine.copilot import answer_portfolio_question, log_audit, parse_rules


def _load_runtime(cfg: dict) -> dict:
    out = Path(cfg["paths"]["output_dir"])
    data_dir = Path(cfg["paths"]["data_dir"])
    dict_path = data_dir / cfg["paths"].get("dictionary", "data_dictionary.md")
    rules_path = data_dir / cfg["paths"].get("rules", "validation_rules.json")
    payload_path = out / "dashboard_payload.json"
    queue_path = out / "review_queue.csv"

    dictionary = dict_path.read_text() if dict_path.exists() else ""
    rules_raw = json.loads(rules_path.read_text()) if rules_path.exists() else None
    rules = parse_rules(rules_raw)
    payload = json.loads(payload_path.read_text()) if payload_path.exists() else {}
    queue_df = pd.read_csv(queue_path) if queue_path.exists() else pd.DataFrame()
    portfolio_ctx = {
        "train_rows": payload.get("data_overview", {}).get("train_rows"),
        "test_rows": payload.get("data_overview", {}).get("test_rows"),
        "scenario_summary": payload.get("scenario_summary", []),
        "top_rule_breaches": [
            {"rule": k, "count": v}
            for k, v in sorted(payload.get("quality_summary", {}).get("rule_breaches", {}).items(), key=lambda kv: -kv[1])[:5]
        ],
    }
    return {
        "out": out,
        "dictionary": dictionary,
        "rules": rules,
        "queue_df": queue_df,
        "portfolio_ctx": portfolio_ctx,
        "llm_cfg": cfg.get("llm"),
    }


def make_handler(cfg: dict):
    runtime = _load_runtime(cfg)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict):
            raw = json.dumps(body, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/api/health":
                self._send_json(200, {"status": "ok", "queue_rows": len(runtime["queue_df"])})
                return
            dash_path = runtime["out"] / "dashboard.html"
            if not dash_path.exists():
                self.send_error(404, "dashboard.html not found — run scripts/run_pipeline.py first.")
                return
            html_bytes = dash_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        def do_POST(self):
            if self.path != "/api/copilot/ask":
                self.send_error(404, "Unknown endpoint")
                return
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            question = str(body.get("question", "")).strip()
            loan_id = str(body.get("loan_id", "")).strip()
            qdf = runtime["queue_df"]
            record = None
            if not qdf.empty:
                if loan_id and "loan_id" in qdf.columns and (qdf.loan_id.astype(str) == loan_id).any():
                    record = qdf[qdf.loan_id.astype(str) == loan_id].iloc[0]
                else:
                    record = qdf.iloc[0]
            result, audit = answer_portfolio_question(
                question, runtime["portfolio_ctx"], runtime["dictionary"],
                runtime["rules"], record=record, cfg=runtime["llm_cfg"],
            )
            log_audit(audit, runtime["out"] / "llm_audit_log.jsonl")
            self._send_json(200, result)

        def log_message(self, format, *args):
            return

    return Handler


def serve(config_path: str, port: int = 8050, open_browser: bool = True):
    cfg = yaml.safe_load(Path(config_path).read_text())
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg))
    url = f"http://127.0.0.1:{port}/"
    print(f"Serving LPIE Control Tower + Live RAG Copilot at {url} (Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nControl Tower server stopped.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve LPIE Control Tower with Live Copilot API")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    serve(args.config, port=args.port, open_browser=not args.no_browser)
