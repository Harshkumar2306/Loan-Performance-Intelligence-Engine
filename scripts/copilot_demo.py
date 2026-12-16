"""One-command LIVE copilot governance & RAG Q&A demo.

Demonstrates the full governed LLM loop end-to-end:
  1. Grounded Reviewer Note — facts-only context + BM25 RAG over data_dictionary/rules.
  2. Guardrail Policy Interception — catches overconfident/ungrounded output via `verify_output_policy`.
  3. Portfolio Brief & Natural-Language Q&A (`--ask "..."`) grounded in pipeline evidence.

Run:
  python scripts/copilot_demo.py --config config/default.yaml
  python scripts/copilot_demo.py --ask "Why was loan L000747 escalated?"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lpi_engine.copilot import (
    answer_portfolio_question,
    demonstrate_governance,
    generate_portfolio_brief,
    log_audit,
    parse_rules,
)

DEMO_RECORD = pd.Series({
    "loan_id": "L000747", "days_past_due": 90, "current_balance": 214_000,
    "current_status": "90 DPD", "anomaly_score": 0.71, "anomaly_reason": "dpd_status_break",
    "next_12m_default_prob": 0.31, "next_3m_delinquency_prob": 0.67,
    "data_quality_score": 61.0, "top_drivers": "days_past_due", "confidence": 0.62,
})


def main(config_path: str, ask: str | None = None):
    cfg = yaml.safe_load(Path(config_path).read_text())
    out = Path(cfg["paths"]["output_dir"])
    out.mkdir(exist_ok=True)
    rules_path = Path(cfg["paths"]["data_dir"]) / cfg["paths"].get("rules", "validation_rules.json")
    rules = parse_rules(json.loads(rules_path.read_text())) if rules_path.exists() else []
    dictionary_path = Path(cfg["paths"]["data_dir"]) / cfg["paths"]["dictionary"]
    dictionary = dictionary_path.read_text() if dictionary_path.exists() else ""

    payload_path = out / "dashboard_payload.json"
    payload = json.loads(payload_path.read_text()) if payload_path.exists() else {}
    portfolio_ctx = {
        "train_rows": payload.get("data_overview", {}).get("train_rows", "demo"),
        "test_rows": payload.get("data_overview", {}).get("test_rows", "demo"),
        "scenario_summary": payload.get("scenario_summary", []),
    }

    BOLD, GREEN, RED, CYAN, YELLOW, RESET = "\033[1m", "\033[92m", "\033[91m", "\033[96m", "\033[93m", "\033[0m"

    if ask:
        result, q_audit = answer_portfolio_question(
            ask, portfolio_ctx, dictionary, rules, record=DEMO_RECORD, cfg=cfg.get("llm")
        )
        log_audit(q_audit, out / "llm_audit_demo.jsonl")
        print(f"\n{BOLD}{CYAN}RAG COPILOT ANSWER ({result['model']}){RESET}")
        print(result["answer"])
        print(f"\n{CYAN}Policy Check Passed:{RESET} {result['policy_check']['passed']} | "
              f"RAG Hits: {len(result['rag_hits'])}\n")
        return

    print(f"\n{BOLD}{CYAN}INITIATING AI COPILOT GOVERNANCE & RAG DEMO{RESET}")
    print("=" * 72)
    note, entries = demonstrate_governance(DEMO_RECORD, dictionary, rules, cfg.get("llm"))
    brief, brief_audit = generate_portfolio_brief(portfolio_ctx, dictionary, rules, cfg.get("llm"))
    entries.append(brief_audit)

    audit_path = out / "llm_audit_demo.jsonl"
    audit_path.write_text("")
    for entry in entries:
        log_audit(entry, audit_path)
        if entry["decision_status"] == "recommendation_pending_human_review":
            color, emoji, title = GREEN, "OK", f"APPROVED ADVISORY ({entry.get('scenario', 'grounded')})"
        else:
            color, emoji, title = RED, "BLOCKED", "POLICY GUARDRAIL INTERCEPTION (UNGROUNDED)"
        print(f"\n{BOLD}{YELLOW}> {title}{RESET}")
        print(f"  {CYAN}Status:{RESET} {color}[{emoji}] {entry['decision_status']}{RESET}")
        print(f"  {CYAN}Model:{RESET}  {entry['model']} (used_llm={entry.get('used_llm')})")
        if entry.get("policy_check"):
            print(f"  {CYAN}Policy:{RESET} passed={entry['policy_check'].get('passed')} | "
                  f"violations={entry['policy_check'].get('violations')}")
        print(f"  {str(entry['output'])[:340].strip()}")
        print("-" * 72)

    (out / "reviewer_note_demo.md").write_text(note)
    print(f"\n{CYAN}Suggested Validation Rules:{RESET}")
    for r in brief["suggested_rules"]:
        print(f"  - {r}")
    if any(e["used_llm"] for e in entries):
        print(f"\n{BOLD}{GREEN}Live LLM governance audit trail saved to {audit_path}{RESET}\n")
    else:
        print(f"\n{YELLOW}Offline mode (no API key set). Grounded templates & policy simulations logged to {audit_path}.{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--ask", default=None, help="Ask a natural-language RAG question")
    args = parser.parse_args()
    main(args.config, ask=args.ask)
