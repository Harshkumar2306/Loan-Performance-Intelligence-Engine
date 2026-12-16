"""Regression & feature tests for architectural upgrades, bug fixes, RAG, and Control Tower UI."""
import json
import numpy as np
import pandas as pd
import pytest

from lpi_engine.copilot import (
    KnowledgeIndex,
    answer_portfolio_question,
    generate_portfolio_brief,
    parse_dictionary,
    parse_rules,
    verify_output_policy,
)
from lpi_engine.dashboard import render as render_dashboard
from lpi_engine.data import engineer_panel, feature_columns, normalise
from lpi_engine.explainability import _transform_and_map, counterfactual_explanations
from lpi_engine.intelligence import anomaly_scores, competing_risk_curves
from lpi_engine.modeling import preprocessor
from lpi_engine.profiling import cramers_v, score_test_frame


def test_counterfactual_picks_largest_risk_reduction():
    """Verify best_counterfactual picks min(delta), not max(delta)."""
    row = pd.DataFrame([{
        "loan_id": "L1", "days_past_due": 60.0, "credit_score_numeric": 640.0,
        "ltv_numeric": 85.0, "interest_rate": 7.0, "balance_ratio": 0.95,
    }])
    features = ["days_past_due", "credit_score_numeric", "ltv_numeric", "interest_rate", "balance_ratio"]

    class DummyModel:
        def predict_proba(self, X):
            # Only curing days_past_due substantially cuts risk (from 0.70 down to 0.15)
            p = np.where(pd.to_numeric(X["days_past_due"]) == 0, 0.15, 0.70)
            return np.column_stack([1 - p, p])

    cf = counterfactual_explanations(row, DummyModel(), features, "next_12m_default_flag", n=1)
    assert cf.loc[0, "best_counterfactual"] == "cure delinquency (DPD → 0)"
    assert cf.loc[0, "best_delta"] == pytest.approx(-0.55, abs=1e-4)
    assert cf.loc[0, "best_cured_probability"] == pytest.approx(0.15, abs=1e-4)


def test_aalen_variance_grows_across_horizon():
    """Variance at month 1 must be narrower than variance after subsequent events."""
    rows = []
    # Loan 1 defaults at month 1; Loans 2..4 default at month 3; Loans 5..10 censored at month 4
    for i in range(10):
        lid = f"L{i}"
        for m in range(1, 5):
            if i == 0 and m >= 2:
                status = "Default"
            elif i in (1, 2, 3) and m >= 4:
                status = "Default"
            else:
                status = "Current"
            rows.append({
                "loan_id": lid,
                "reporting_month": pd.Timestamp("2024-01-01") + pd.DateOffset(months=m - 1),
                "month_index": m,
                "current_status": status,
                "days_past_due": 120 if status == "Default" else 0,
            })
    curves = competing_risk_curves(pd.DataFrame(rows), horizon=4)
    m1 = curves[curves.month == 2].iloc[0]
    m4 = curves[curves.month == 4].iloc[0]
    w1 = m1["cif_default_ci_high"] - m1["cif_default_ci_low"]
    w4 = m4["cif_default_ci_high"] - m4["cif_default_ci_low"]
    assert w1 > 0 and w4 > w1


def test_cramers_v_2x2_exact():
    """2x2 perfect association should yield Cramér's V close to 1.0, not ~0.707."""
    df = pd.DataFrame({
        "a": ["x"] * 50 + ["y"] * 50,
        "b": ["p"] * 50 + ["q"] * 50,
    })
    res = cramers_v(df, ["a", "b"])
    assert len(res) == 1
    assert res[0]["cramers_v"] > 0.95


def test_shap_transform_maps_multi_underscore_categories():
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    df = pd.DataFrame({
        "loan_purpose": ["cash_out", "purchase"] * 12,
        "occupancy_type": ["second_home", "owner"] * 12,
        "days_past_due": [30, 0] * 12,
    })
    y = pd.Series([1, 0] * 12)
    pipe = Pipeline([("prep", preprocessor(df)), ("model", LogisticRegression())]).fit(df, y)
    _, names, mapping = _transform_and_map(pipe, df.head(2))
    assert any(mapping[n] == "loan_purpose" for n in names if "cash_out" in n)
    assert any(mapping[n] == "occupancy_type" for n in names if "second_home" in n)


def test_copilot_multiformat_rag_and_policy_guardrail():
    md_table = (
        "| Field | Type | Description |\n"
        "|---|---|---|\n"
        "| `days_past_due` | int | Delinquent days past scheduled payment |\n"
        "| `current_balance` | float | Unpaid principal balance remaining |\n"
    )
    parsed = parse_dictionary(md_table)
    assert "days_past_due" in parsed and "Delinquent days" in parsed["days_past_due"]

    rule_objs = parse_rules([{"id": "R1", "field": "current_balance", "expression": ">= 0", "description": "non-negative UPB"}])
    assert any("R1" in r and ">= 0" in r for r in rule_objs)

    idx = KnowledgeIndex(md_table, rule_objs)
    hits = idx.search("unpaid principal balance negative", top_k=3)
    assert hits and any("current_balance" in h["doc_id"] or "R1" in h["text"] for h in hits)

    bad = verify_output_policy("Loan L1 will definitely default.", {"evidence": {"loan_id": "L1"}})
    assert bad["passed"] is False and len(bad["violations"]) >= 2

    good = verify_output_policy(
        "RECOMMENDATION ONLY — human review required. Loan L1 reports days_past_due=60.",
        {"evidence": {"loan_id": "L1", "days_past_due": 60}},
    )
    assert good["passed"] is True


def test_portfolio_brief_and_qa_offline_grounded():
    ctx = {"train_rows": "1,000", "test_rows": "200", "top_rule_breaches": [{"rule": "negative_balance", "count": 5}],
           "scenario_summary": [{"scenario": "Base", "mean_default_rate": 0.05},
                                {"scenario": "Adverse Credit", "mean_default_rate": 0.08, "delta_default_pp": 3.0}]}
    brief, b_aud = generate_portfolio_brief(ctx, "- `current_balance`: principal", [], cfg={"provider": "template"})
    assert brief["summary"].startswith("RECOMMENDATION ONLY")
    assert len(brief["suggested_rules"]) >= 1
    assert b_aud["used_llm"] is False

    rec = pd.Series({"loan_id": "L99", "days_past_due": 90, "anomaly_score": 0.88,
                     "anomaly_reason": "negative_balance", "next_12m_default_prob": 0.42,
                     "data_quality_score": 52.0})
    ans, q_aud = answer_portfolio_question("Why is L99 flagged and what happens under Adverse Credit?",
                                           ctx, "- `current_balance`: principal balance", [], record=rec,
                                           cfg={"provider": "template"})
    assert ans["answer"].startswith("RECOMMENDATION ONLY")
    assert "L99" in ans["answer"]
    assert q_aud["used_llm"] is False


def test_alias_normalisation_and_rolling_features():
    raw = pd.DataFrame({
        "Loan ID": ["L1", "L1"],
        "Reporting Month": ["2024-01-01", "2024-02-01"],
        "UPB": [100_000.0, 98_000.0],
        "Orig UPB": [100_000.0, 100_000.0],
        "FICO": [700, 695],
        "DPD": [0, 30],
    })
    norm = normalise(raw)
    assert {"loan_id", "reporting_month", "current_balance", "original_balance", "credit_score", "days_past_due"}.issubset(norm.columns)
    train_out, _ = engineer_panel(norm, None)
    feats = feature_columns(train_out)
    assert "dpd_rolling_3m_max" in feats and "delinquent_months_count" in feats
    assert train_out.loc[1, "delinquent_months_count"] == 1


def test_continuous_anomaly_scores_bounded_and_differentiated():
    rng = np.random.default_rng(7)
    n = 60
    df = pd.DataFrame({
        "loan_id": [f"L{i}" for i in range(n)],
        "reporting_month": pd.date_range("2024-01-01", periods=n, freq="D"),
        "current_balance": rng.normal(200_000, 15_000, n),
        "original_balance": np.full(n, 250_000.0),
        "interest_rate": rng.normal(6.0, 0.5, n),
        "loan_age_months": np.full(n, 12),
        "remaining_term_months": np.full(n, 348),
        "days_past_due": rng.choice([0, 0, 0, 30], n),
        "current_status": ["Current"] * n,
    })
    df.loc[0, "current_balance"] = -999.0
    df.loc[1, "days_past_due"] = 600
    quality = score_test_frame(df)
    scores = anomaly_scores(df, quality, seed=42)
    assert scores.anomaly_score.between(0, 1).all()
    assert scores.anomaly_score.nunique() > 10


def test_redesigned_dashboard_renders_all_stages_and_escapes_html():
    html = render_dashboard({
        "meta": {"cutoff": "2024-07-01", "n_features": 31, "seed": 2026},
        "kpis": {"rows": {"label": "Train rows", "value": "12,000"}},
        "review_queue": [["loan_id", "anomaly_score"], ["L1<script>alert(1)</script>", 0.9]],
        "audit": [{"timestamp_utc": "t", "model": "template", "decision_status": "recommendation_pending_human_review"}],
    })
    for step_id in ("step-1", "step-2", "step-3", "step-4", "step-5", "step-6", "step-7", "step-8"):
        assert f'id="{step_id}"' in html
    assert "<script>alert(1)</script>" not in html
    assert "goStep(" in html and "askCopilot(" in html and "renderScenarioLab(" in html


def test_serve_dashboard_http_endpoints(tmp_path):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from scripts.serve_dashboard import make_handler

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    data_dir.mkdir()
    out_dir.mkdir()
    (data_dir / "data_dictionary.md").write_text("- `days_past_due`: days overdue.\n")
    (data_dir / "validation_rules.json").write_text(json.dumps({"rules": ["days_past_due in [0, 720]"]}))
    (out_dir / "dashboard.html").write_text("<html><body>ok</body></html>")
    (out_dir / "dashboard_payload.json").write_text(json.dumps({
        "data_overview": {"train_rows": "100", "test_rows": "20"},
        "scenario_summary": [{"scenario": "Base", "mean_default_rate": 0.05}],
        "quality_summary": {"rule_breaches": {"dpd_impossible": 2}},
    }))
    pd.DataFrame([{"loan_id": "L1", "days_past_due": 90, "anomaly_score": 0.85,
                   "anomaly_reason": "dpd_impossible", "next_12m_default_prob": 0.4,
                   "data_quality_score": 60.0}]).to_csv(out_dir / "review_queue.csv", index=False)

    cfg = {
        "paths": {"data_dir": str(data_dir), "output_dir": str(out_dir),
                  "dictionary": "data_dictionary.md", "rules": "validation_rules.json"},
        "llm": {"provider": "template"},
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cfg))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode())
        assert health["status"] == "ok" and health["queue_rows"] == 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/copilot/ask",
            data=json.dumps({"question": "Why was L1 flagged?", "loan_id": "L1"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            ans = json.loads(r.read().decode())
        assert ans["answer"].startswith("RECOMMENDATION ONLY")
        assert "L1" in ans["answer"]
        assert (out_dir / "llm_audit_log.jsonl").exists()
    finally:
        server.shutdown()
        server.server_close()

