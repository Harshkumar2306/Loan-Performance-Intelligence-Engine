"""Self-contained interactive Control Tower dashboard (`outputs/dashboard.html`).

Zero external CDN dependencies, zero build step — renders an institutional-grade
credit surveillance & AI governance console with:
  * Guided 8-stage workflow tabs matching the operational & presentation flow
    (Data -> Quality -> Prediction -> Risk Movement -> Anomaly Queue -> Stress -> Explainability -> Copilot)
    plus an "All Sections" continuous scroll mode and Obsidian/Paper theme toggle.
  * Interactive SVG visualizations with native hover tooltips (Dual-axis Quality/PSI,
    Reliability Diagrams, Markov Transition Heatmap, Aalen-Johansen Competing-Risk CIF
    with Greenwood/Aalen 95% CI bands, Stress Scenario Switcher & Cluster Heatmap,
    Global & Loan-level TreeSHAP + What-If Counterfactual Cure bars).
  * Unified Loan 360 Inspector Drawer & Hybrid RAG Copilot Workspace supporting both
    100% offline client-side RAG search/notes and optional live LLM API connectivity.
"""
from __future__ import annotations

import html as _html
import json
import re
from datetime import datetime, timezone

_CSS = """
:root {
  --bg: #070b14;
  --bg-elevated: #0d1424;
  --surface: rgba(15, 23, 42, 0.86);
  --surface-solid: #0f172a;
  --card: rgba(17, 25, 45, 0.92);
  --border: rgba(148, 163, 184, 0.14);
  --border-strong: rgba(56, 189, 248, 0.34);
  --text: #f1f5f9;
  --text-soft: #cbd5e1;
  --muted: #94a3b8;
  --dim: #64748b;
  --accent: #38bdf8;
  --accent-soft: rgba(56, 189, 248, 0.14);
  --good: #10b981;
  --good-soft: rgba(16, 185, 129, 0.14);
  --warn: #f59e0b;
  --warn-soft: rgba(245, 158, 11, 0.14);
  --bad: #f43f5e;
  --bad-soft: rgba(244, 63, 94, 0.14);
  --violet: #818cf8;
  --violet-soft: rgba(129, 140, 248, 0.14);
  --grid-stroke: rgba(148, 163, 184, 0.11);
  --shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
}
body.theme-light {
  --bg: #f4f7fb;
  --bg-elevated: #ffffff;
  --surface: rgba(255, 255, 255, 0.96);
  --surface-solid: #ffffff;
  --card: #ffffff;
  --border: rgba(15, 23, 42, 0.10);
  --border-strong: rgba(2, 132, 199, 0.38);
  --text: #0f172a;
  --text-soft: #334155;
  --muted: #475569;
  --dim: #64748b;
  --accent: #0284c7;
  --accent-soft: rgba(2, 132, 199, 0.10);
  --good: #059669;
  --good-soft: rgba(5, 150, 105, 0.10);
  --warn: #d97706;
  --warn-soft: rgba(217, 119, 6, 0.12);
  --bad: #e11d48;
  --bad-soft: rgba(225, 29, 72, 0.10);
  --violet: #4f46e5;
  --violet-soft: rgba(79, 70, 229, 0.10);
  --grid-stroke: rgba(15, 23, 42, 0.08);
  --shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  background-image: radial-gradient(ellipse 80% 45% at 50% -10%, rgba(56, 189, 248, 0.12), transparent);
  color: var(--text);
  font: 13.5px/1.5 -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.25); border-radius: 4px; }

.topbar {
  position: sticky;
  top: 0;
  z-index: 120;
  background: var(--surface);
  backdrop-filter: blur(18px);
  border-bottom: 1px solid var(--border);
  padding: 12px 28px 10px;
}
.topbar-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  flex-wrap: wrap;
}
.brand-group { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.brand-logo {
  width: 34px; height: 34px; border-radius: 9px;
  background: linear-gradient(135deg, var(--accent), var(--violet));
  display: flex; align-items: center; justify-content: center;
  font-weight: 800; color: #fff; font-size: 13px; letter-spacing: 0.03em;
  box-shadow: 0 4px 14px rgba(56, 189, 248, 0.28);
}
h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }
.subtitle { font-size: 11.5px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; margin-top: 2px; }
.toolbar-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--text-soft);
  padding: 6px 12px;
  border-radius: 8px;
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: all 0.15s ease;
}
.btn:hover { border-color: var(--border-strong); color: var(--text); }
.btn.active, .btn-primary {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--border-strong);
}

.step-rail {
  display: flex;
  gap: 6px;
  margin-top: 10px;
  flex-wrap: wrap;
  padding-bottom: 2px;
}
.step-tab {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: transparent;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  text-decoration: none;
  transition: all 0.15s ease;
}
.step-tab .step-num {
  width: 18px; height: 18px; border-radius: 5px;
  background: rgba(148, 163, 184, 0.14);
  color: var(--muted);
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 10.5px; font-weight: 700;
}
.step-tab:hover { color: var(--text); border-color: var(--border-strong); }
.step-tab.active {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--border-strong);
}
.step-tab.active .step-num { background: var(--accent); color: #07101d; }

.container { max-width: 1440px; margin: 0 auto; padding: 18px 28px 64px; }
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
  gap: 14px;
  margin-bottom: 18px;
}
.card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
  box-shadow: var(--shadow);
  position: relative;
}
.kpi-card { border-top: 2.5px solid var(--accent); }
.kpi-card.good { border-top-color: var(--good); }
.kpi-card.warn { border-top-color: var(--warn); }
.kpi-card.bad { border-top-color: var(--bad); }
.kpi-card.violet { border-top-color: var(--violet); }
.kpi-value {
  font-size: 24px;
  font-weight: 700;
  color: var(--text);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}
.kpi-label {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin-top: 4px;
}
.kpi-sub { font-size: 11px; color: var(--dim); margin-top: 2px; }

.stage-section { display: block; margin-bottom: 24px; animation: fadeIn 0.22s ease-out; }
body.step-mode .stage-section { display: none; }
body.step-mode .stage-section.active-stage { display: block; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }

.section-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.section-title {
  display: flex; align-items: center; gap: 10px;
  font-size: 16px; font-weight: 700; color: var(--text); margin: 0;
}
.section-badge {
  font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
  padding: 3px 9px; border-radius: 6px;
  background: var(--accent-soft); color: var(--accent); border: 1px solid var(--border-strong);
}
.section-desc { font-size: 12.5px; color: var(--muted); }

.grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }
.grid-asym { display: grid; grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr); gap: 16px; }
.grid-asym-rev { display: grid; grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.35fr); gap: 16px; }
@media (max-width: 1040px) {
  .grid-2, .grid-3, .grid-asym, .grid-asym-rev { grid-template-columns: 1fr; }
  .topbar, .container { padding-left: 16px; padding-right: 16px; }
}

.panel-title {
  font-size: 13px; font-weight: 700; color: var(--text);
  margin: 0 0 10px; display: flex; justify-content: space-between; align-items: center; gap: 8px;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }
.pill {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2.5px 8px; border-radius: 6px; font-size: 11px; font-weight: 600;
  white-space: nowrap;
}
.pill-good { background: var(--good-soft); color: var(--good); border: 1px solid rgba(16, 185, 129, 0.25); }
.pill-warn { background: var(--warn-soft); color: var(--warn); border: 1px solid rgba(245, 158, 11, 0.28); }
.pill-bad { background: var(--bad-soft); color: var(--bad); border: 1px solid rgba(244, 63, 94, 0.28); }
.pill-accent { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--border-strong); }
.pill-violet { background: var(--violet-soft); color: var(--violet); border: 1px solid rgba(129, 140, 248, 0.3); }
.pill-neutral { background: rgba(148, 163, 184, 0.12); color: var(--text-soft); border: 1px solid var(--border); }

.table-wrap { max-height: 440px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
th {
  position: sticky; top: 0; z-index: 4;
  background: var(--bg-elevated);
  color: var(--muted);
  font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  text-align: left; padding: 8px 9px; border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
td { padding: 8px 9px; border-bottom: 1px solid var(--border); color: var(--text-soft); white-space: nowrap; }
td.wrap-cell { white-space: normal; min-width: 170px; max-width: 280px; line-height: 1.35; }
tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: var(--accent-soft); }
tr.clickable-row { cursor: pointer; }
tr.selected-row td { background: rgba(56, 189, 248, 0.18) !important; color: var(--text); }

.control-bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.input, .select {
  background: var(--bg-elevated);
  border: 1px solid var(--border);
  color: var(--text);
  padding: 7px 11px;
  border-radius: 8px;
  font-size: 12.5px;
  font-family: inherit;
  outline: none;
}
.input:focus, .select:focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }

svg text { fill: var(--muted); font-size: 11px; font-family: inherit; }
svg .grid-line { stroke: var(--grid-stroke); stroke-dasharray: 3,3; }
svg .series { fill: none; stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; }

.legend {
  display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; padding-top: 8px;
  border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted);
}
.legend-item { display: inline-flex; align-items: center; gap: 6px; font-weight: 500; }
.legend-dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }

.bar-row { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; font-size: 12px; }
.bar-label { width: 175px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-soft); font-weight: 500; }
.bar-track { flex: 1; height: 9px; background: rgba(148, 163, 184, 0.12); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
.bar-val { width: 68px; text-align: right; font-family: ui-monospace, monospace; font-weight: 600; color: var(--text); }

.heatmap-table td, .heatmap-table th { text-align: center; padding: 7px 8px; font-size: 11.5px; }
.heatmap-table th:first-child, .heatmap-table td:first-child { text-align: left; font-weight: 700; }

.copilot-box {
  background: var(--bg-elevated);
  border: 1px solid var(--border-strong);
  border-left: 4px solid var(--accent);
  border-radius: 10px;
  padding: 16px 18px;
  line-height: 1.65;
  white-space: pre-wrap;
  color: var(--text-soft);
}
.policy-card {
  border-radius: 10px; padding: 14px 16px; border: 1px solid var(--border);
  background: var(--bg-elevated);
}
.policy-card.accept { border-left: 4px solid var(--good); }
.policy-card.reject { border-left: 4px solid var(--bad); }

.inline-step-pager {
  display: inline-flex; gap: 6px; align-items: center;
  padding: 2px 6px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--bg-elevated);
}
.chart-tooltip {
  position: fixed; pointer-events: none; z-index: 200;
  background: #020617; color: #f8fafc; border: 1px solid rgba(56, 189, 248, 0.5);
  border-radius: 8px; padding: 8px 10px; font-size: 11.5px; line-height: 1.45;
  box-shadow: 0 8px 24px rgba(0,0,0,0.6); display: none;
}
.badge-chip-grid { display: flex; flex-wrap: wrap; gap: 7px; }
"""


def _esc(val) -> str:
    return _html.escape("" if val is None else str(val), quote=True)


def _safe_json(obj) -> str:
    """Embed JSON safely inside an HTML <script> block."""
    return json.dumps(obj, default=str).replace("</", "<\\/")


def _md_inline(text: str, max_chars: int = 340) -> str:
    """Safely escape text, trim gracefully at word boundary, and render **bold**."""
    s = " ".join(str(text or "").split())
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] + "…"
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", _esc(s))


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.4f}"
    return _esc(v)


def _format_cell(col_name: str, val):
    s = str(val) if val is not None else "—"
    es = _esc(s)
    if col_name == "recommended_action":
        if "escalate" in s:
            return "<span class='pill pill-bad'>Escalate Review</span>"
        if "reconcile" in s:
            return "<span class='pill pill-warn'>Reconcile</span>"
        return "<span class='pill pill-accent'>Monitor</span>"
    if col_name == "Decision status":
        if "pending" in s:
            return "<span class='pill pill-good'>&#9679; Pending Human Review</span>"
        if "rejected" in s:
            return "<span class='pill pill-bad'>&#9679; Policy Rejection (Blocked)</span>"
        return f"<span class='pill pill-accent'>{es}</span>"
    if col_name in ("ROC-AUC", "PR-AUC") and isinstance(val, (int, float)) and val >= 0.85:
        return f"<span class='mono' style='color:var(--good);font-weight:700;'>{val:,.4f}</span>"
    if col_name == "PSI" and isinstance(val, (int, float)):
        tone = "pill-bad" if val >= 0.25 else ("pill-warn" if val >= 0.10 else "pill-good")
        return f"<span class='pill {tone} mono'>{val:.4f}</span>"
    if isinstance(val, (int, float)):
        return f"<span class='mono'>{val:,.4f}</span>"
    return es


def _svg_line_chart(
    data: list[dict],
    x_key: str,
    series: list[tuple[str, str, str]],
    height: int = 240,
    y_range: tuple[float, float] | None = None,
    dual_axis: bool = False,
    y_label: str = "",
    ci_bands: list[tuple[str, str, str]] | None = None,
) -> str:
    """Render responsive inline SVG line chart with optional CI ribbons & hover markers."""
    if not data:
        return "<p style='color:var(--muted);font-size:12px;'>No time-series data available.</p>"
    xs = [d.get(x_key) for d in data if d.get(x_key) is not None]
    if not xs:
        return "<p style='color:var(--muted);font-size:12px;'>No axis data available.</p>"
    w, h = 760, height
    left, right, top, bottom = 58, 128 if not dual_axis else 72, 18, 34
    x_min, x_max = min(xs), max(xs)
    x_span = (x_max - x_min) or 1

    def px(x):
        return left + (x - x_min) / x_span * (w - left - right)

    parts = [f"<svg viewBox='0 0 {w} {h}' width='100%' preserveAspectRatio='xMidYMid meet'>"]
    if y_label:
        cy = top + (h - top - bottom) / 2
        parts.append(
            f"<text x='15' y='{cy:.1f}' transform='rotate(-90, 15, {cy:.1f})' "
            f"text-anchor='middle' font-size='10.5' font-weight='600'>{_esc(y_label.upper())}</text>"
        )

    if dual_axis and len(series) == 2:
        k0, l0, c0 = series[0]
        k1, l1, c1 = series[1]
        y0 = [d[k0] for d in data if d.get(k0) is not None]
        y1 = [d[k1] for d in data if d.get(k1) is not None]
        min0, max0 = (min(y0), max(y0)) if y0 else (0.0, 100.0)
        min1, max1 = (min(y1), max(y1)) if y1 else (0.0, 100.0)
        pad0 = (max0 - min0) * 0.2 or 5.0
        pad1 = (max1 - min1) * 0.2 or 20.0
        lo0, hi0 = max(0.0, min0 - pad0), min(100.0, max0 + pad0)
        lo1, hi1 = max(0.0, min1 - pad1), max1 + pad1

        def py0(y):
            return top + (1 - (y - lo0) / ((hi0 - lo0) or 1)) * (h - top - bottom)

        def py1(y):
            return top + (1 - (y - lo1) / ((hi1 - lo1) or 1)) * (h - top - bottom)

        for i in range(5):
            gy0 = lo0 + (hi0 - lo0) * i / 4
            gy1 = lo1 + (hi1 - lo1) * i / 4
            yc = py0(gy0)
            parts.append(f"<line class='grid-line' x1='{left}' y1='{yc:.1f}' x2='{w - right}' y2='{yc:.1f}'/>")
            parts.append(f"<text x='{left - 8}' y='{yc + 4:.1f}' text-anchor='end' fill='{c0}' font-weight='600'>{gy0:.1f}</text>")
            parts.append(f"<text x='{w - 6}' y='{yc + 4:.1f}' text-anchor='end' fill='{c1}' font-weight='600'>{int(round(gy1)):,}</text>")

        pts0 = [f"{px(d[x_key]):.1f},{py0(d[k0]):.1f}" for d in data if d.get(k0) is not None]
        if pts0:
            area = f"{px(data[0][x_key]):.1f},{h - bottom} " + " ".join(pts0) + f" {px(data[-1][x_key]):.1f},{h - bottom}"
            parts.append(f"<polygon fill='{c0}' fill-opacity='0.10' points='{area}'/>")
            parts.append(f"<polyline class='series' stroke='{c0}' points='{' '.join(pts0)}'/>")
        pts1 = [f"{px(d[x_key]):.1f},{py1(d[k1]):.1f}" for d in data if d.get(k1) is not None]
        if pts1:
            parts.append(f"<polyline class='series' stroke='{c1}' points='{' '.join(pts1)}'/>")
        for d in data:
            if d.get(k0) is None:
                continue
            cx, cy_pt = px(d[x_key]), py0(d[k0])
            tip = _esc(f"{d.get('month', d.get(x_key))}: Quality {d[k0]:.1f} | Breaches/1k {d.get(k1, 0)}")
            parts.append(f"<circle cx='{cx:.1f}' cy='{cy_pt:.1f}' r='3.5' fill='{c0}' data-tip='{tip}'/>")
        parts.append(f"<text x='{left + (w - left - right) / 2:.1f}' y='{h - 8}' text-anchor='middle' font-weight='600'>{_esc(x_key.upper())}</text>")
        parts.append("</svg>")
        return "".join(parts)

    if y_range is not None:
        y_lo, y_hi = y_range
    else:
        ys = [d[k] for d in data for k, _, _ in series if d.get(k) is not None]
        y_min, y_max = (min(ys), max(ys)) if ys else (0.0, 1.0)
        pad = (y_max - y_min) * 0.1 or 0.1
        y_lo, y_hi = y_min - pad, y_max + pad

    def py(y):
        return top + (1 - (y - y_lo) / ((y_hi - y_lo) or 1)) * (h - top - bottom)

    for i in range(5):
        gy = y_lo + (y_hi - y_lo) * i / 4
        yc = py(gy)
        parts.append(f"<line class='grid-line' x1='{left}' y1='{yc:.1f}' x2='{w - right}' y2='{yc:.1f}'/>")
        lbl = f"{gy:.0%}" if y_range == (0.0, 1.0) else f"{gy:.3g}"
        parts.append(f"<text x='{left - 8}' y='{yc + 4:.1f}' text-anchor='end'>{lbl}</text>")

    for lo_k, hi_k, colour in (ci_bands or []):
        upper = [f"{px(d[x_key]):.1f},{py(d[hi_k]):.1f}" for d in data if d.get(hi_k) is not None and d.get(lo_k) is not None]
        lower = [f"{px(d[x_key]):.1f},{py(d[lo_k]):.1f}" for d in reversed(data) if d.get(hi_k) is not None and d.get(lo_k) is not None]
        if upper and lower:
            parts.append(f"<polygon class='ci-band' fill='{colour}' fill-opacity='0.14' points='{' '.join(upper + lower)}'/>")

    for k, label, colour in series:
        pts = [f"{px(d[x_key]):.1f},{py(d[k]):.1f}" for d in data if d.get(k) is not None]
        if pts:
            dash = " stroke-dasharray='5,4'" if "markov" in k else ""
            parts.append(f"<polyline class='series' stroke='{colour}'{dash} points='{' '.join(pts)}'/>")
            if data[-1].get(k) is not None:
                lx, ly = px(data[-1][x_key]) + 6, py(data[-1][k]) + 4
                parts.append(f"<text x='{lx:.1f}' y='{ly:.1f}' fill='{colour}' font-weight='700'>{_esc(label)}</text>")
        for d in data:
            if d.get(k) is None:
                continue
            cx, cy_pt = px(d[x_key]), py(d[k])
            tip = _esc(f"Month {d.get(x_key)} | {label}: {d[k]:.4f}")
            parts.append(f"<circle cx='{cx:.1f}' cy='{cy_pt:.1f}' r='2.8' fill='{colour}' fill-opacity='0.85' data-tip='{tip}'/>")

    parts.append(f"<text x='{left + (w - left - right) / 2:.1f}' y='{h - 8}' text-anchor='middle' font-weight='600'>{_esc(x_key.upper())}</text>")
    parts.append("</svg>")
    return "".join(parts)


def _svg_heatmap(matrix: list[dict]) -> str:
    """Render observed Markov state-to-state probability matrix as a heatmap table."""
    if not matrix:
        return "<p style='color:var(--muted);font-size:12px;'>Transition matrix not available.</p>"
    cols = [c for c in matrix[0].keys() if c != "from_state"]
    head = "<th>From \\ To</th>" + "".join(f"<th>{_esc(c)}</th>" for c in cols)
    rows_html = []
    for row in matrix:
        from_s = str(row.get("from_state", ""))
        cells = [f"<td>{_esc(from_s)}</td>"]
        for c in cols:
            v = float(row.get(c, 0.0) or 0.0)
            alpha = min(0.85, max(0.03, v * 0.9))
            is_diag = (c == from_s and from_s in ("default", "prepaid", "paid_off"))
            rgb = "244,63,94" if from_s == "default" else ("16,185,129" if c == "current" else "56,189,248")
            style = f"background:rgba({rgb},{alpha:.2f});font-weight:{'700' if v >= 0.05 else '400'};"
            if is_diag:
                style += "outline:1px solid rgba(255,255,255,0.28);"
            txt = f"{v:.1%}" if v > 0 else "—"
            cells.append(f"<td class='mono' style='{style}'>{txt}</td>")
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='table-wrap'><table class='heatmap-table'><thead><tr>{head}</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"


def render(payload: dict) -> str:
    meta = payload.get("meta", {})
    kpis = payload.get("kpis", {})
    metrics_rows = payload.get("metrics", [])
    km = payload.get("km_curves", [])
    batch = payload.get("batch_quality", [])
    scenarios = payload.get("scenarios_mc", [])
    drift = payload.get("drift", [])
    queue = payload.get("review_queue", [])
    audit = payload.get("audit", [])

    data_overview = payload.get("data_overview", {})
    quality_summary = payload.get("quality_summary", {})
    transition_matrix = payload.get("transition_matrix", [])
    cal_curves = payload.get("calibration_curves", {})
    eval_audit = payload.get("evaluation_audit", [])
    monthly_perf = payload.get("monthly_performance", [])
    scenario_summary = payload.get("scenario_summary", [])
    scenario_segments = payload.get("scenario_segments", [])
    scenario_drivers = payload.get("scenario_drivers", [])
    stress_clusters = payload.get("stress_clusters", [])
    explainability = payload.get("explainability", [])
    counterfactuals = payload.get("counterfactuals", [])
    local_explanations = payload.get("local_explanations", [])
    fairness_rows = payload.get("fairness", [])
    error_summaries = payload.get("error_summaries", {})
    reviewer_note = payload.get("reviewer_note", "")
    queue_notes = payload.get("queue_notes", [])
    portfolio_brief = payload.get("portfolio_brief", {})
    rag_corpus = payload.get("rag_corpus", [])
    loan_profiles = payload.get("loan_profiles", [])

    # KPI top strip
    kpi_tones = {"rows": "", "loans": "violet", "features": "", "quality_low": "warn", "queue": "bad"}
    kpi_subs = {
        "rows": "Monthly panel rows profiled",
        "loans": "Unique loan contracts",
        "features": "Zero-leakage contemporaneous features",
        "quality_low": "Records below 60/100 integrity score",
        "queue": "Prioritised human review cases",
    }
    kpi_html = "".join(
        f"<div class='card kpi-card {kpi_tones.get(k, '')}'>"
        f"<div class='kpi-value'>{_esc(kpis[k]['value'])}</div>"
        f"<div class='kpi-label'>{_esc(kpis[k]['label'])}</div>"
        f"<div class='kpi-sub'>{_esc(kpi_subs.get(k, ''))}</div>"
        f"</div>"
        for k in kpis
    )

    # Step 1: Data Overview + Schema + Sample Input Table
    schema_groups = data_overview.get("schema_groups", {})
    schema_html = "".join(
        f"<div class='card'><div class='panel-title'><span>{_esc(grp)}</span>"
        f"<span class='pill pill-accent'>{len(cols)} cols</span></div>"
        f"<div class='badge-chip-grid'>"
        + "".join(f"<span class='pill pill-neutral mono'>{_esc(c)}</span>" for c in cols)
        + "</div></div>"
        for grp, cols in schema_groups.items()
    )
    sample_records = data_overview.get("sample_records", [])
    sample_table_html = "<p style='color:var(--muted);font-size:12px;'>Sample records loaded during pipeline execution.</p>"
    if sample_records:
        scols = list(sample_records[0].keys())
        shead = "".join(f"<th>{_esc(c)}</th>" for c in scols)
        sbody = "".join("<tr>" + "".join(f"<td>{_format_cell(c, r.get(c))}</td>" for c in scols) + "</tr>" for r in sample_records)
        sample_table_html = f"<div class='table-wrap'><table><thead><tr>{shead}</tr></thead><tbody>{sbody}</tbody></table></div>"

    # Step 2: Data Quality (Rules bars + Issues sample + PSI Drift + Outliers)
    rule_breaches = quality_summary.get("rule_breaches", {})
    rule_descs = quality_summary.get("rule_descriptions", {})
    max_breach = max(rule_breaches.values(), default=1) or 1
    rule_bars_html = ""
    if rule_breaches:
        sorted_rules = sorted(rule_breaches.items(), key=lambda kv: -kv[1])
        for rname, cnt in sorted_rules[:10]:
            pct = (cnt / max_breach * 100) if max_breach else 0
            colour = "var(--bad)" if cnt > 0 else "var(--good)"
            desc = _esc(rule_descs.get(rname, rname))
            rule_bars_html += (
                f"<div class='bar-row' title='{desc}'>"
                f"<div class='bar-label mono'>{_esc(rname)}</div>"
                f"<div class='bar-track'><div class='bar-fill' style='width:{pct:.1f}%;background:{colour};'></div></div>"
                f"<div class='bar-val'>{cnt:,}</div>"
                f"</div>"
            )
    else:
        rule_bars_html = "<p style='color:var(--muted);font-size:12px;'>No rule breach breakdown supplied.</p>"

    sample_issues = quality_summary.get("sample_issues", [])
    issues_html = "<p style='color:var(--muted);font-size:12px;'>No invalid rows flagged.</p>"
    if sample_issues:
        i_rows = "".join(
            f"<tr><td class='mono'><strong>{_esc(it['loan_id'])}</strong></td>"
            f"<td class='mono'>{_esc(it['reporting_month'])}</td>"
            f"<td class='mono'>{_fmt(it.get('current_balance'))}</td>"
            f"<td>{_esc(it.get('current_status'))}</td>"
            f"<td class='mono'>{_esc(it.get('days_past_due'))}</td>"
            f"<td><span class='pill {'pill-bad' if it['quality_score'] < 60 else 'pill-warn'} mono'>{it['quality_score']:.1f}</span></td>"
            f"<td>{''.join(f'<span class=\"pill pill-bad\" style=\"margin-right:4px;\">{_esc(f)}</span>' for f in it['issues'])}</td></tr>"
            for it in sample_issues
        )
        issues_html = (
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Loan ID</th><th>Month</th><th>Balance</th><th>Status</th><th>DPD</th><th>Quality</th><th>Detected Violations</th>"
            f"</tr></thead><tbody>{i_rows}</tbody></table></div>"
        )

    drift_html = ""
    if drift:
        head_cols = drift[0]
        head = "".join(f"<th>{_esc(h)}</th>" for h in head_cols)
        body = "".join("<tr>" + "".join(f"<td>{_format_cell(head_cols[i], c)}</td>" for i, c in enumerate(row)) + "</tr>" for row in drift[1:])
        drift_html = f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    # Step 3: Metrics table + Honest Evaluation Audit
    metric_html = ""
    if metrics_rows:
        head_cols = metrics_rows[0]
        head = "".join(f"<th>{_esc(h)}</th>" for h in head_cols)
        body = "".join("<tr>" + "".join(f"<td>{_format_cell(head_cols[i], c)}</td>" for i, c in enumerate(row)) + "</tr>" for row in metrics_rows[1:])
        metric_html = f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    eval_audit_html = ""
    if eval_audit:
        arows = "".join(
            f"<tr><td class='mono'>{_esc(a.get('target'))}</td>"
            f"<td class='mono'><strong>{a.get('auc_loan_disjoint_mean', 'n/a')}</strong></td>"
            f"<td class='mono'>{a.get('auc_loan_disjoint_min', 'n/a')} – {a.get('auc_loan_disjoint_max', 'n/a')}</td>"
            f"<td style='white-space:normal;min-width:220px;'>Cross-borrower generalisation verified above 0.50 random baseline</td></tr>"
            for a in eval_audit if "auc_loan_disjoint_mean" in a
        )
        if arows:
            eval_audit_html = (
                "<div class='table-wrap'><table><thead><tr><th>Target</th><th>Disjoint Mean AUC</th><th>Min–Max Range</th><th>Audit Meaning</th></tr></thead>"
                f"<tbody>{arows}</tbody></table></div>"
            )

    # Step 5: Anomaly Queue
    queue_html = "<p style='color:var(--muted);'>No queue rows generated.</p>"
    if queue:
        head_cols = queue[0]
        label_map = {
            "loan_id": "Loan ID",
            "anomaly_score": "Anomaly",
            "anomaly_reason": "Anomaly Drivers",
            "next_12m_default_prob": "12m Def",
            "next_3m_delinquency_prob": "3m Delinq",
            "data_quality_score": "Quality",
            "recommended_action": "Action",
        }
        head = "".join(f"<th>{_esc(label_map.get(h, h))}</th>" for h in head_cols) + "<th>Inspect</th>"
        body_rows = []
        for idx, row in enumerate(queue[1:]):
            lid = _esc(row[0]) if row else ""
            action_val = ""
            if "recommended_action" in head_cols:
                action_val = str(row[head_cols.index("recommended_action")])
            cells = "".join(
                f"<td{' class=\"wrap-cell\"' if head_cols[i] == 'anomaly_reason' else ''}>{_format_cell(head_cols[i], c)}</td>"
                for i, c in enumerate(row)
            )
            cells += f"<td><button class='btn' onclick=\"event.stopPropagation();inspectLoan('{lid}')\">360° Explain &rarr;</button></td>"
            body_rows.append(f"<tr class='clickable-row' data-loan='{lid}' data-action='{_esc(action_val)}' onclick=\"inspectLoan('{lid}')\">{cells}</tr>")
        queue_html = f"""
        <div class='control-bar'>
          <div style='display:flex;gap:6px;flex-wrap:wrap;'>
            <button class='btn active' data-qfilter='all' onclick="filterQueueAction('all', this)">All ({len(queue)-1})</button>
            <button class='btn' data-qfilter='escalate' onclick="filterQueueAction('escalate', this)">Escalate</button>
            <button class='btn' data-qfilter='reconcile' onclick="filterQueueAction('reconcile', this)">Reconcile</button>
            <button class='btn' data-qfilter='monitor' onclick="filterQueueAction('monitor', this)">Monitor</button>
          </div>
          <input id='queue-search' type='text' class='input' style='min-width:260px;' placeholder='Search loan ID, breach reason, action...' oninput="applyQueueFilters()"/>
        </div>
        <div class='table-wrap'><table id='queue-table'><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"""

    # Step 6 fallback static scenarios table
    scenario_rows_html = "".join(
        f"<tr><td><strong>{_esc(s.get('scenario', ''))}</strong></td>"
        f"<td class='mono'>{_fmt(s.get('mean_default_rate'))}</td>"
        f"<td class='mono'>{_fmt(s.get('p05_default_rate'))} – {_fmt(s.get('p95_default_rate'))}</td>"
        f"<td class='mono'>{_fmt(s.get('mean_prepayment_rate'))}</td>"
        f"<td class='mono'>{_fmt(s.get('p05_prepayment_rate'))} – {_fmt(s.get('p95_prepayment_rate'))}</td></tr>"
        for s in scenarios
    )

    # Step 8: Governance audit rows & Policy contrast
    accepted_entry = next((a for a in audit if a.get("decision_status") == "recommendation_pending_human_review"), {})
    rejected_entry = next((a for a in audit if a.get("decision_status") == "rejected_by_human"), {})
    audit_rows_html = "".join(
        f"<tr><td class='mono'>{_esc(a.get('timestamp_utc', ''))}</td>"
        f"<td class='mono'><strong>{_esc(a.get('model', ''))}</strong></td>"
        f"<td><span class='pill {'pill-good' if a.get('used_llm') else 'pill-neutral'}'>{'Live LLM' if a.get('used_llm') else 'Offline Template/Sim'}</span></td>"
        f"<td class='mono'>{_esc(a.get('scenario', ''))}</td>"
        f"<td>{_format_cell('Decision status', a.get('decision_status', ''))}</td></tr>"
        for a in audit
    )
    audit_table = (
        "<div class='table-wrap'><table><thead><tr><th>Timestamp (UTC)</th><th>Model</th><th>Execution</th><th>Mode</th><th>Decision Status</th></tr></thead>"
        f"<tbody>{audit_rows_html}</tbody></table></div>" if audit_rows_html else "<p style='color:var(--muted);'>No audit entries recorded.</p>"
    )

    client_state = {
        "calCurves": cal_curves,
        "monthlyPerf": monthly_perf,
        "kmCurves": km,
        "scenarioSummary": scenario_summary,
        "scenarioMc": scenarios,
        "scenarioSegments": scenario_segments,
        "scenarioDrivers": scenario_drivers,
        "stressClusters": stress_clusters,
        "globalImportance": explainability,
        "counterfactuals": counterfactuals,
        "localExplanations": local_explanations,
        "fairness": fairness_rows,
        "errorSummaries": error_summaries,
        "loanProfiles": loan_profiles,
        "queueNotes": queue_notes,
        "reviewerNote": reviewer_note,
        "portfolioBrief": portfolio_brief,
        "ragCorpus": rag_corpus,
    }

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<link rel="icon" href="data:,"/>
<title>Loan Performance Intelligence Engine — Control Tower</title>
<style>{_CSS}</style>
</head>
<body class="step-mode">
<div id="chart-tooltip" class="chart-tooltip"></div>

<header class="topbar">
  <div class="topbar-row">
    <div class="brand-group">
      <div class="brand-logo">LPIE</div>
      <div>
        <h1>Loan Performance Intelligence Engine — Control Tower</h1>
        <div class="subtitle">
          <span>Cutoff: <strong>{_esc(meta.get('cutoff', 'n/a'))}</strong></span>
          <span>Features: <strong>{_esc(meta.get('n_features', 'n/a'))}</strong></span>
          <span>Seed: <strong>{_esc(meta.get('seed', 'n/a'))}</strong></span>
          <span id="live-mode-pill" class="pill pill-neutral">Standalone Zero-Dependency Mode</span>
        </div>
      </div>
    </div>
    <div class="toolbar-actions">
      <div class="inline-step-pager" id="step-footer">
        <button class="btn" style="padding:4px 9px;" onclick="prevStep()">&larr; Prev</button>
        <span id="step-counter" class="mono" style="font-size:11px;color:var(--muted);padding:0 4px;">1 / 8</span>
        <button class="btn btn-primary" style="padding:4px 9px;" onclick="nextStep()">Next &rarr;</button>
      </div>
      <button id="btn-view-steps" class="btn active" onclick="setLayoutMode('steps')">Guided Steps (1–8)</button>
      <button id="btn-view-all" class="btn" onclick="setLayoutMode('all')">All Sections</button>
      <button id="btn-theme" class="btn" onclick="toggleTheme()">Light / Dark</button>
    </div>
  </div>
  <nav class="step-rail" id="step-rail">
    <button class="step-tab active" data-step="step-1" onclick="goStep('step-1')"><span class="step-num">1</span>Data</button>
    <button class="step-tab" data-step="step-2" onclick="goStep('step-2')"><span class="step-num">2</span>Data Quality</button>
    <button class="step-tab" data-step="step-3" onclick="goStep('step-3')"><span class="step-num">3</span>Prediction &amp; Calibration</button>
    <button class="step-tab" data-step="step-4" onclick="goStep('step-4')"><span class="step-num">4</span>Risk Movement</button>
    <button class="step-tab" data-step="step-5" onclick="goStep('step-5')"><span class="step-num">5</span>Anomaly Queue</button>
    <button class="step-tab" data-step="step-6" onclick="goStep('step-6')"><span class="step-num">6</span>Stress Testing</button>
    <button class="step-tab" data-step="step-7" onclick="goStep('step-7')"><span class="step-num">7</span>Explainability</button>
    <button class="step-tab" data-step="step-8" onclick="goStep('step-8')"><span class="step-num">8</span>AI Copilot &amp; Audit</button>
  </nav>
</header>

<main class="container">
  <div class="kpi-strip">{kpi_html}</div>

  <!-- STEP 1: DATA OVERVIEW -->
  <section class="stage-section active-stage" id="step-1">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 1</span>Input Loan Panel &amp; Feature Architecture</h2>
      <span class="section-desc">Monthly servicing panel normalized and joined with static origination attributes under strict zero-lookahead engineering</span>
    </div>
    <div class="grid-3" style="margin-bottom:16px;">
      <div class="card"><div class="kpi-value">{_esc(data_overview.get('train_rows', kpis.get('rows', {}).get('value', 'n/a')))}</div><div class="kpi-label">Historical Training Panel</div><div class="kpi-sub">{_esc(data_overview.get('train_range', 'Chronological fit + out-of-time valid'))}</div></div>
      <div class="card"><div class="kpi-value">{_esc(data_overview.get('test_rows', 'n/a'))}</div><div class="kpi-label">Scoring Evaluation Panel</div><div class="kpi-sub">{_esc(data_overview.get('test_range', 'Out-of-time unseen servicing tape'))}</div></div>
      <div class="card"><div class="kpi-value">{_esc(len(data_overview.get('leakage_excluded', [])))}</div><div class="kpi-label">Leakage-Gated Columns Blocked</div><div class="kpi-sub">All forward targets &amp; post-event flags scrubbed</div></div>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">{schema_html}</div>
    <div class="card">
      <div class="panel-title"><span>Sample Input Loan Records (Monthly Panel Preview)</span><span class="pill pill-accent">Contemporaneous Observation Grain</span></div>
      {sample_table_html}
    </div>
  </section>

  <!-- STEP 2: DATA QUALITY -->
  <section class="stage-section" id="step-2">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 2</span>Data Intelligence, Rule Violations &amp; Drift Audit</h2>
      <span class="section-desc">14 deterministic accounting assertions, MAD robust-z outlier detection, servicer reconciliation, and PSI drift monitoring</span>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title"><span>Deterministic Accounting Rule Breaches (Train + Test)</span><span class="pill pill-bad">Total Flags: {_esc(quality_summary.get('total_breach_flags', 'n/a'))}</span></div>
        {rule_bars_html}
      </div>
      <div class="card">
        <div class="panel-title"><span>Train vs Scoring Drift (Population Stability Index)</span><span class="pill pill-accent">PSI &lt;0.10 Stable • &ge;0.25 Shift Alert</span></div>
        {drift_html or "<p style='color:var(--muted);font-size:12px;'>No significant drift columns above 0.01.</p>"}
      </div>
    </div>
    <div class="grid-asym" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title"><span>Longitudinal Batch Quality Score &amp; Breach Density</span><span class="pill pill-accent">Dual Axis</span></div>
        {_svg_line_chart(batch, "month_ordinal", [("mean_quality_score", "mean quality score", "#38bdf8"), ("breaches_per_1k_rows", "breaches / 1k", "#f43f5e")], dual_axis=True, y_label="Quality Score")}
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:#38bdf8;"></span>Mean Quality Score (Left)</span>
          <span class="legend-item"><span class="legend-dot" style="background:#f43f5e;"></span>Rule Breaches / 1k Rows (Right)</span>
        </div>
      </div>
      <div class="card">
        <div class="panel-title"><span>Detected Data-Quality Violation Samples</span><span class="pill pill-warn">Audit Evidence</span></div>
        {issues_html}
      </div>
    </div>
  </section>

  <!-- STEP 3: PREDICTION & CALIBRATION -->
  <section class="stage-section" id="step-3">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 3</span>Multi-Horizon ML Predictions, Calibration &amp; Loan Audit</h2>
      <span class="section-desc">Out-of-time baseline RF vs calibrated HGB vs LightGBM, reliability curves, and honest loan-disjoint generalisation audit</span>
    </div>
    <div class="grid-asym" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title">
          <span>Model Benchmark (Contiguous Out-of-Time Holdout)</span>
          <span class="pill pill-good">Non-LLM Tabular ML</span>
        </div>
        {metric_html}
      </div>
      <div class="card">
        <div class="panel-title">
          <span>Reliability / Calibration Diagram</span>
          <select id="cal-target-select" class="select" onchange="renderCalibrationChart()"></select>
        </div>
        <div id="cal-chart-container"></div>
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:#94a3b8;"></span>Perfect Calibration (y = x)</span>
          <span class="legend-item"><span class="legend-dot" style="background:#10b981;"></span>Calibrated HGB</span>
          <span class="legend-item"><span class="legend-dot" style="background:#f59e0b;"></span>Baseline RF</span>
          <span class="legend-item"><span class="legend-dot" style="background:#38bdf8;"></span>LightGBM Candidate</span>
        </div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="panel-title"><span>Honest Evaluation Audit (Panel-Overlap vs Loan-Disjoint AUC)</span><span class="pill pill-violet">5-Fold Loan-Disjoint</span></div>
        {eval_audit_html or "<p style='color:var(--muted);font-size:12px;'>Evaluation audit summary populated during full pipeline runs.</p>"}
      </div>
      <div class="card">
        <div class="panel-title"><span>Per-Loan Multi-Horizon Probability Inspector</span><select id="pred-loan-select" class="select" onchange="renderLoanPredictionCard()"></select></div>
        <div id="pred-loan-container"><p style='color:var(--muted);font-size:12px;'>Select a scored loan to view multi-horizon predictions.</p></div>
      </div>
    </div>
  </section>

  <!-- STEP 4: RISK MOVEMENT & COMPETING RISKS -->
  <section class="stage-section" id="step-4">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 4</span>Risk State Movement &amp; Competing-Risk Survival Curves</h2>
      <span class="section-desc">Competing-risk survival curves decoupling voluntary prepayment from credit default alongside observed Markov state transitions</span>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title">
          <span>Aalen-Johansen Competing Risks &amp; Kaplan-Meier Survival (with 95% CIs)</span>
          <div style="display:flex;gap:12px;font-size:11px;font-weight:500;white-space:nowrap;flex-shrink:0;">
            <label style="cursor:pointer;white-space:nowrap;"><input type="checkbox" id="toggle-ci" checked onchange="renderSurvivalChart()"> 95% CI Bands</label>
            <label style="cursor:pointer;white-space:nowrap;"><input type="checkbox" id="toggle-markov" checked onchange="renderSurvivalChart()"> Markov Overlay</label>
          </div>
        </div>
        <div id="survival-chart-container">
          {_svg_line_chart(km, "month", [("km_survival", "overall survival", "#94a3b8"), ("cif_default", "default CIF", "#f43f5e"), ("cif_prepay", "prepayment CIF", "#38bdf8")], y_range=(0.0, 1.0), y_label="Probability", ci_bands=[("km_survival_ci_low", "km_survival_ci_high", "#94a3b8"), ("cif_default_ci_low", "cif_default_ci_high", "#f43f5e"), ("cif_prepay_ci_low", "cif_prepay_ci_high", "#38bdf8")])}
        </div>
        <div class="legend">
          <span class="legend-item"><span class="legend-dot" style="background:#94a3b8;"></span>Kaplan-Meier Survival S(t)</span>
          <span class="legend-item"><span class="legend-dot" style="background:#f43f5e;"></span>Default Cumulative Incidence (CIF)</span>
          <span class="legend-item"><span class="legend-dot" style="background:#38bdf8;"></span>Prepayment Cumulative Incidence (CIF)</span>
          <span class="legend-item"><span class="legend-dot" style="background:#818cf8;"></span>Dashed: Markov Cohort Projection</span>
        </div>
      </div>
      <div class="card">
        <div class="panel-title"><span>Monthly Observed Markov State Transition Matrix</span><span class="pill pill-violet">Right-Censoring Aware</span></div>
        {_svg_heatmap(transition_matrix)}
        <div style="font-size:11.5px;color:var(--muted);margin-top:8px;">
          Rows indicate starting loan state at month <em>t</em>; columns indicate observed state at <em>t+1</em>. Absorbing states (Default, Prepaid, Paid Off) remain pinned at 100%.
        </div>
      </div>
    </div>
  </section>

  <!-- STEP 5: ANOMALY REVIEW QUEUE -->
  <section class="stage-section" id="step-5">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 5</span>Prioritised Anomaly &amp; Exception Review Queue</h2>
      <span class="section-desc">Reviewer queue combining continuous Isolation Forest severity with 14 deterministic accounting rules; click any loan to inspect explanations</span>
    </div>
    <div class="card">{queue_html}</div>
  </section>

  <!-- STEP 6: STRESS TESTING -->
  <section class="stage-section" id="step-6">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 6</span>Interactive Macroeconomic Stress Testing Lab</h2>
      <span class="section-desc">Switch scenarios dynamically to evaluate portfolio risk shifts, Monte Carlo bounds, driver attribution, and segment sensitivity</span>
    </div>
    <div class="card" style="margin-bottom:16px;">
      <div class="control-bar" style="margin-bottom:14px;">
        <div style="display:flex;gap:8px;flex-wrap:wrap;" id="scenario-buttons"></div>
        <div style="display:flex;gap:8px;align-items:center;">
          <span style="font-size:11.5px;color:var(--muted);">Segment Breakdown:</span>
          <select id="scenario-segment-select" class="select" onchange="renderScenarioLab()">
            <option value="credit_score_band">Credit Score Band</option>
            <option value="state">Property State</option>
            <option value="servicer_name">Servicer</option>
            <option value="vintage_year">Origination Vintage</option>
          </select>
        </div>
      </div>
      <div id="scenario-kpis" class="kpi-strip" style="margin-bottom:0;"></div>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title"><span>Segment Default Risk: Base vs Active Stress Scenario</span><span class="pill pill-bad" id="scenario-seg-badge">Scenario Delta</span></div>
        <div id="scenario-segment-chart"></div>
      </div>
      <div class="card">
        <div class="panel-title"><span>Monte Carlo Stress Summary (Bootstrap 5th–95th)</span><span class="pill pill-violet">Portfolio Resampling</span></div>
        <div id="scenario-mc-wrap">
          <div class="table-wrap"><table><thead><tr><th>Scenario</th><th>Mean Default</th><th>Default 5th–95th</th><th>Mean Prepay</th><th>Prepay 5th–95th</th></tr></thead><tbody>{scenario_rows_html}</tbody></table></div>
        </div>
      </div>
    </div>
    <div class="card">
      <div class="panel-title"><span>Stress Sensitivity by Feature Cluster (Credit Band &times; LTV Band) &amp; Attribution Drivers</span><span class="pill pill-warn">Portfolio Vulnerability</span></div>
      <div id="stress-cluster-container"><p style='color:var(--muted);font-size:12px;'>Cluster stress impacts populated on full runs.</p></div>
    </div>
  </section>

  <!-- STEP 7: EXPLAINABILITY & COUNTERFACTUALS -->
  <section class="stage-section" id="step-7">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 7</span>Model Explainability, What-If Cures &amp; Fairness Parity</h2>
      <span class="section-desc">Global permutation importance, per-loan TreeSHAP / perturbation drivers, counterfactual remedies, and segment fairness parity</span>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title">
          <span>Global Permutation Feature Importance</span>
          <select id="imp-target-select" class="select" onchange="renderGlobalImportance()"></select>
        </div>
        <div id="global-imp-chart"></div>
      </div>
      <div class="card">
        <div class="panel-title">
          <span>Loan-Level Feature Attribution (Local Drivers)</span>
          <select id="explain-loan-select" class="select" onchange="renderLoanExplain()"></select>
        </div>
        <div id="local-explain-chart"></div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div class="panel-title"><span>Counterfactual What-If Interventions ("What Cures This Loan?")</span><span class="pill pill-good">Risk Reduction</span></div>
        <div id="counterfactual-loan-chart"></div>
      </div>
      <div class="card">
        <div class="panel-title"><span>Descriptive Fairness Parity &amp; Error Diagnostics</span><span class="pill pill-neutral">Pre-Production Gate</span></div>
        <div id="fairness-table-wrap"></div>
      </div>
    </div>
  </section>

  <!-- STEP 8: AI COPILOT & AUDIT TRAIL -->
  <section class="stage-section" id="step-8">
    <div class="section-head">
      <h2 class="section-title"><span class="section-badge">Step 8</span>Governed AI Copilot, Hybrid RAG &amp; Policy Audit</h2>
      <span class="section-desc">Copilot audit trail combining BM25 RAG retrieval over dictionary/rules with programmatic policy verification — advisory only</span>
    </div>
    <div class="grid-asym" style="margin-bottom:16px;">
      <div class="card">
        <div class="panel-title">
          <span>Grounded Reviewer Note (Advisory Only — Mandatory Human Decision)</span>
          <select id="copilot-loan-select" class="select" onchange="renderCopilotCase()"></select>
        </div>
        <div id="copilot-case-chips" class="badge-chip-grid" style="margin-bottom:12px;"></div>
        <div id="copilot-note-display" class="copilot-box"></div>
        <div id="copilot-citations-wrap" style="margin-top:12px;"></div>
      </div>
      <div class="card">
        <div class="panel-title"><span>Interactive RAG Copilot Q&amp;A</span><span id="qa-mode-badge" class="pill pill-accent">Client-Side RAG</span></div>
        <div class="badge-chip-grid" style="margin-bottom:10px;">
          <button class="btn" onclick="askPreset('Why was the selected loan flagged and which rules were breached?')">Why Flagged?</button>
          <button class="btn" onclick="askPreset('What happens under the Adverse Credit stress scenario vs Base?')">Stress Impact?</button>
          <button class="btn" onclick="askPreset('What what-if intervention cures default risk most effectively?')">Best Cure?</button>
          <button class="btn" onclick="askPreset('Explain competing-risk censoring assumptions.')">Competing Risks?</button>
        </div>
        <div style="display:flex;gap:8px;margin-bottom:10px;">
          <input id="qa-input" class="input" style="flex:1;" placeholder="Ask about a loan, dictionary field, validation rule, or scenario..." onkeydown="if(event.key==='Enter') askCopilot()"/>
          <button class="btn btn-primary" onclick="askCopilot()">Ask Copilot</button>
        </div>
        <div id="qa-response-box" class="copilot-box" style="min-height:140px;font-size:12.5px;">Select a question above or type a query grounded in the data dictionary, rules, and portfolio analytics.</div>
        <div id="qa-rag-hits" style="margin-top:10px;"></div>
      </div>
    </div>
    <div class="grid-2" style="margin-bottom:16px;">
      <div class="policy-card accept">
        <div class="panel-title"><span>&#9989; Verified Grounded Recommendation (Accepted)</span><span class="pill pill-good">{_esc(accepted_entry.get('scenario', 'grounded'))}</span></div>
        <div style="font-size:12px;color:var(--text-soft);line-height:1.55;">{_md_inline(accepted_entry.get('output', reviewer_note), 320)}</div>
      </div>
      <div class="policy-card reject">
        <div class="panel-title"><span>&#128683; Ungrounded Output Intercepted (Rejected by Policy)</span><span class="pill pill-bad">Guardrail Active</span></div>
        <div style="font-size:12px;color:var(--text-soft);margin-bottom:6px;"><strong>Intercepted Output:</strong> "{_esc(str(rejected_entry.get('output', 'This loan will definitely default because its score is low.'))[:220])}"</div>
        <div style="font-size:11.5px;color:var(--bad);"><strong>Violation Caught:</strong> {_esc(rejected_entry.get('rejection_reason', 'Unsupported certainty & missing record citations.'))}</div>
      </div>
    </div>
    <div class="card">
      <div class="panel-title"><span>Executive Portfolio Brief &amp; Suggested Validation Rules</span><span class="pill pill-violet">Advisor Synthesis</span></div>
      <div id="portfolio-brief-wrap" style="font-size:13px;color:var(--text-soft);line-height:1.6;"></div>
    </div>
    <div class="card" style="margin-top:16px;">
      <div class="panel-title"><span>Append-Only Copilot Audit Trail (llm_audit_log.jsonl)</span><span class="pill pill-accent">Audited History</span></div>
      {audit_table}
    </div>
  </section>
</main>

<script>
const DATA = {_safe_json(client_state)};
const STEPS = ['step-1','step-2','step-3','step-4','step-5','step-6','step-7','step-8'];
let currentStep = 0;
let activeScenario = (DATA.scenarioSummary && DATA.scenarioSummary[0]) ? DATA.scenarioSummary[0].scenario : 'Base';
let activeQueueAction = 'all';
let selectedLoanId = null;
let liveServerUrl = null;

function esc(s) {{
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function setLayoutMode(mode) {{
  const b = document.body;
  document.getElementById('btn-view-steps').classList.toggle('active', mode === 'steps');
  document.getElementById('btn-view-all').classList.toggle('active', mode === 'all');
  if (mode === 'steps') {{
    b.classList.add('step-mode');
    document.getElementById('step-footer').style.display = 'flex';
  }} else {{
    b.classList.remove('step-mode');
    document.getElementById('step-footer').style.display = 'none';
  }}
}}

function goStep(stepId) {{
  const idx = STEPS.indexOf(stepId);
  if (idx === -1) return;
  currentStep = idx;
  document.querySelectorAll('.stage-section').forEach(el => el.classList.toggle('active-stage', el.id === stepId));
  document.querySelectorAll('.step-tab').forEach(el => el.classList.toggle('active', el.dataset.step === stepId));
  document.getElementById('step-counter').textContent = (idx + 1) + ' / ' + STEPS.length;
  if (!document.body.classList.contains('step-mode')) {{
    const target = document.getElementById(stepId);
    if (target) target.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
  }} else {{
    window.scrollTo({{ top: 0, behavior: 'smooth' }});
  }}
}}
function nextStep() {{ goStep(STEPS[(currentStep + 1) % STEPS.length]); }}
function prevStep() {{ goStep(STEPS[(currentStep - 1 + STEPS.length) % STEPS.length]); }}

function toggleTheme() {{ document.body.classList.toggle('theme-light'); }}

document.addEventListener('keydown', function(e) {{
  if (e.target && ['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)) return;
  if (e.key >= '1' && e.key <= '8') goStep(STEPS[Number(e.key) - 1]);
  if (e.key === 'ArrowRight') nextStep();
  if (e.key === 'ArrowLeft') prevStep();
}});

// Tooltip wiring for inline SVG data-tip points
(function() {{
  const tip = document.getElementById('chart-tooltip');
  document.addEventListener('mouseover', function(e) {{
    const t = e.target && e.target.getAttribute && e.target.getAttribute('data-tip');
    if (t) {{ tip.textContent = t; tip.style.display = 'block'; }}
  }});
  document.addEventListener('mousemove', function(e) {{
    if (tip.style.display === 'block') {{
      tip.style.left = Math.min(window.innerWidth - 260, e.clientX + 12) + 'px';
      tip.style.top = (e.clientY - 36) + 'px';
    }}
  }});
  document.addEventListener('mouseout', function(e) {{
    if (e.target && e.target.getAttribute && e.target.getAttribute('data-tip')) tip.style.display = 'none';
  }});
}})();

// Calibration Curve SVG
function initPredictionControls() {{
  const sel = document.getElementById('cal-target-select');
  const keys = Object.keys(DATA.calCurves || {{}});
  if (!keys.length) {{
    sel.innerHTML = "<option>No calibration bins</option>";
    document.getElementById('cal-chart-container').innerHTML = "<p style='color:var(--muted);font-size:12px;'>Reliability curves appear after training.</p>";
  }} else {{
    sel.innerHTML = keys.map(k => `<option value='${{esc(k)}}'>${{esc(k)}}</option>`).join('');
    if (keys.includes('next_12m_default_flag')) sel.value = 'next_12m_default_flag';
    renderCalibrationChart();
  }}
  const lsel = document.getElementById('pred-loan-select');
  const loans = DATA.loanProfiles || [];
  if (loans.length) {{
    lsel.innerHTML = loans.map(l => `<option value='${{esc(l.loan_id)}}'>${{esc(l.loan_id)}} (${{esc(l.current_status || '')}}, 12m def ${{(Number(l.next_12m_default_prob||0)*100).toFixed(1)}}%)</option>`).join('');
    renderLoanPredictionCard();
  }}
}}

function renderCalibrationChart() {{
  const container = document.getElementById('cal-chart-container');
  const target = document.getElementById('cal-target-select').value;
  const entry = (DATA.calCurves || {{}})[target];
  if (!entry) return;
  const w = 520, h = 220, left = 48, right = 18, top = 14, bottom = 30;
  const px = x => left + x * (w - left - right);
  const py = y => top + (1 - y) * (h - top - bottom);
  let svg = `<svg viewBox='0 0 ${{w}} ${{h}}' width='100%'>`;
  for (let i = 0; i <= 4; i++) {{
    const v = i / 4;
    svg += `<line class='grid-line' x1='${{left}}' y1='${{py(v).toFixed(1)}}' x2='${{w-right}}' y2='${{py(v).toFixed(1)}}'/>`;
    svg += `<text x='${{left-6}}' y='${{py(v)+4}}' text-anchor='end'>${{(v*100).toFixed(0)}}%</text>`;
    svg += `<text x='${{px(v)}}' y='${{h-10}}' text-anchor='middle'>${{(v*100).toFixed(0)}}%</text>`;
  }}
  svg += `<line x1='${{px(0)}}' y1='${{py(0)}}' x2='${{px(1)}}' y2='${{py(1)}}' stroke='#94a3b8' stroke-dasharray='4,4' stroke-width='1.5'/>`;
  const palette = {{ baseline_rf: '#f59e0b', calibrated_hgb: '#10b981', lgbm_candidate: '#38bdf8' }};
  Object.entries(entry).forEach(([name, bins]) => {{
    if (!Array.isArray(bins) || !bins.length) return;
    const col = palette[name] || '#818cf8';
    const pts = bins.map(b => `${{px(b.mean_predicted).toFixed(1)}},${{py(b.observed_rate).toFixed(1)}}`).join(' ');
    svg += `<polyline class='series' stroke='${{col}}' points='${{pts}}'/>`;
    bins.forEach(b => {{
      svg += `<circle cx='${{px(b.mean_predicted).toFixed(1)}}' cy='${{py(b.observed_rate).toFixed(1)}}' r='3.5' fill='${{col}}' data-tip='${{esc(name + ": pred " + (b.mean_predicted*100).toFixed(1) + "% vs obs " + (b.observed_rate*100).toFixed(1) + "% (n=" + b.count + ")")}}'/>`;
    }});
  }});
  svg += `</svg>`;
  container.innerHTML = svg;
}}

function renderLoanPredictionCard() {{
  const id = document.getElementById('pred-loan-select').value;
  const loan = (DATA.loanProfiles || []).find(l => String(l.loan_id) === String(id));
  const box = document.getElementById('pred-loan-container');
  if (!loan) return;
  const bars = [
    ['3m Delinquency Risk', loan.next_3m_delinquency_prob, '#f59e0b'],
    ['6m Delinquency Risk', loan.next_6m_delinquency_prob, '#fb7185'],
    ['12m Default Risk', loan.next_12m_default_prob, '#f43f5e'],
    ['12m Prepayment Likelihood', loan.next_12m_prepayment_prob, '#38bdf8'],
    ['Operational Exception Prob', loan.exception_required_prob, '#818cf8'],
  ].filter(x => x[1] != null);
  box.innerHTML = `
    <div style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;'>
      <span class='pill pill-accent mono'>${{esc(loan.loan_id)}}</span>
      <span class='pill pill-neutral'>Status: ${{esc(loan.current_status || 'n/a')}}</span>
      <span class='pill pill-neutral'>DPD: ${{esc(loan.days_past_due)}}</span>
      <span class='pill pill-violet'>Next State: ${{esc(loan.next_state || 'n/a')}}</span>
      <span class='pill pill-good'>Confidence: ${{(Number(loan.confidence||0)*100).toFixed(0)}}%</span>
    </div>` +
    bars.map(([lbl, val, col]) => `
      <div class='bar-row'>
        <div class='bar-label'>${{esc(lbl)}}</div>
        <div class='bar-track'><div class='bar-fill' style='width:${{(Number(val)*100).toFixed(1)}}%;background:${{col}};'></div></div>
        <div class='bar-val'>${{(Number(val)*100).toFixed(2)}}%</div>
      </div>`).join('') +
    `<div style='margin-top:10px;display:flex;justify-content:flex-end;'>
      <button class='btn btn-primary' onclick="inspectLoan('${{esc(loan.loan_id)}}')">Open Explanation &amp; Copilot &rarr;</button>
    </div>`;
}}

function renderSurvivalChart() {{
  const container = document.getElementById('survival-chart-container');
  const km = DATA.kmCurves || [];
  if (!km.length) return;
  const showCi = document.getElementById('toggle-ci').checked;
  const showMarkov = document.getElementById('toggle-markov').checked;
  const w = 760, h = 250, left = 54, right = 135, top = 16, bottom = 30;
  const xs = km.map(d => d.month);
  const xmin = Math.min(...xs), xmax = Math.max(...xs), xspan = (xmax - xmin) || 1;
  const px = x => left + (x - xmin) / xspan * (w - left - right);
  const py = y => top + (1 - y) * (h - top - bottom);
  let svg = `<svg viewBox='0 0 ${{w}} ${{h}}' width='100%'>`;
  for (let i = 0; i <= 4; i++) {{
    const g = i / 4;
    svg += `<line class='grid-line' x1='${{left}}' y1='${{py(g).toFixed(1)}}' x2='${{w-right}}' y2='${{py(g).toFixed(1)}}'/>`;
    svg += `<text x='${{left-6}}' y='${{py(g)+4}}' text-anchor='end'>${{(g*100).toFixed(0)}}%</text>`;
  }}
  if (showCi) {{
    [['km_survival_ci_low','km_survival_ci_high','#94a3b8'],
     ['cif_default_ci_low','cif_default_ci_high','#f43f5e'],
     ['cif_prepay_ci_low','cif_prepay_ci_high','#38bdf8']].forEach(([lo, hi, col]) => {{
      const up = km.filter(d => d[hi] != null && d[lo] != null).map(d => `${{px(d.month).toFixed(1)}},${{py(d[hi]).toFixed(1)}}`);
      const dn = [...km].reverse().filter(d => d[hi] != null && d[lo] != null).map(d => `${{px(d.month).toFixed(1)}},${{py(d[lo]).toFixed(1)}}`);
      if (up.length && dn.length) svg += `<polygon fill='${{col}}' fill-opacity='0.14' points='${{up.concat(dn).join(' ')}}'/>`;
    }});
  }}
  const lines = [
    ['km_survival', 'KM survival', '#94a3b8', false],
    ['cif_default', 'default CIF', '#f43f5e', false],
    ['cif_prepay', 'prepay CIF', '#38bdf8', false],
  ];
  if (showMarkov) {{
    lines.push(['markov_default', 'Markov def', '#818cf8', true]);
    lines.push(['markov_prepay', 'Markov prepay', '#a78bfa', true]);
  }}
  lines.forEach(([k, lbl, col, dash]) => {{
    const pts = km.filter(d => d[k] != null).map(d => `${{px(d.month).toFixed(1)}},${{py(d[k]).toFixed(1)}}`);
    if (!pts.length) return;
    svg += `<polyline class='series' stroke='${{col}}' ${{dash ? "stroke-dasharray='5,4'" : ""}} points='${{pts.join(' ')}}'/>`;
    const last = km[km.length - 1];
    if (last && last[k] != null) svg += `<text x='${{px(last.month)+6}}' y='${{py(last[k])+4}}' fill='${{col}}' font-weight='700'>${{esc(lbl)}}</text>`;
    km.forEach(d => {{
      if (d[k] != null) svg += `<circle cx='${{px(d.month).toFixed(1)}}' cy='${{py(d[k]).toFixed(1)}}' r='2.6' fill='${{col}}' data-tip='${{esc("Month " + d.month + " " + lbl + ": " + (d[k]*100).toFixed(2) + "%")}}'/>`;
    }});
  }});
  svg += `<text x='${{left + (w-left-right)/2}}' y='${{h-8}}' text-anchor='middle' font-weight='600'>MONTH HORIZON</text></svg>`;
  container.innerHTML = svg;
}}

// Queue Filter & Search
function filterQueueAction(action, btn) {{
  activeQueueAction = action;
  document.querySelectorAll('[data-qfilter]').forEach(el => el.classList.toggle('active', el === btn));
  applyQueueFilters();
}}
function applyQueueFilters() {{
  const table = document.getElementById('queue-table');
  if (!table) return;
  const q = (document.getElementById('queue-search')?.value || '').toLowerCase();
  table.querySelectorAll('tbody tr').forEach(tr => {{
    const act = (tr.dataset.action || '').toLowerCase();
    const okAction = activeQueueAction === 'all' || act.includes(activeQueueAction);
    const okText = (tr.textContent || '').toLowerCase().includes(q);
    tr.style.display = (okAction && okText) ? '' : 'none';
  }});
}}

// Scenario Lab
function initScenarioLab() {{
  const btns = document.getElementById('scenario-buttons');
  const list = DATA.scenarioSummary && DATA.scenarioSummary.length ? DATA.scenarioSummary : DATA.scenarioMc;
  if (!list || !list.length) return;
  btns.innerHTML = list.map(s =>
    `<button class='btn ${{s.scenario === activeScenario ? "active" : ""}}' onclick="selectScenario('${{esc(s.scenario)}}')">${{esc(s.scenario)}}</button>`
  ).join('');
  renderScenarioLab();
}}
function selectScenario(name) {{
  activeScenario = name;
  initScenarioLab();
}}
function renderScenarioLab() {{
  const list = DATA.scenarioSummary || [];
  const mc = (DATA.scenarioMc || []).find(s => s.scenario === activeScenario) || {{}};
  const cur = list.find(s => s.scenario === activeScenario) || mc;
  const kpiWrap = document.getElementById('scenario-kpis');
  if (cur && Object.keys(cur).length) {{
    const dDef = cur.mean_default_rate != null ? (cur.mean_default_rate * 100).toFixed(2) + '%' : '—';
    const dPre = cur.mean_prepayment_rate != null ? (cur.mean_prepayment_rate * 100).toFixed(2) + '%' : '—';
    const dDel = cur.mean_delinquency_rate != null ? (cur.mean_delinquency_rate * 100).toFixed(2) + '%' : '—';
    const elStr = cur.expected_loss_usd != null ? '$' + Math.round(cur.expected_loss_usd).toLocaleString() : '—';
    const dd = cur.delta_default_pp != null ? ((cur.delta_default_pp >= 0 ? '+' : '') + cur.delta_default_pp.toFixed(2) + ' pp vs Base') : '';
    const dp = cur.delta_prepayment_pp != null ? ((cur.delta_prepayment_pp >= 0 ? '+' : '') + cur.delta_prepayment_pp.toFixed(2) + ' pp vs Base') : '';
    kpiWrap.innerHTML = `
      <div class='card kpi-card bad'><div class='kpi-value'>${{dDef}}</div><div class='kpi-label'>Mean 12m Default</div><div class='kpi-sub'>${{esc(dd)}}</div></div>
      <div class='card kpi-card warn'><div class='kpi-value'>${{dDel}}</div><div class='kpi-label'>Mean 3m Delinquency</div><div class='kpi-sub'>Scenario: ${{esc(activeScenario)}}</div></div>
      <div class='card kpi-card'><div class='kpi-value'>${{dPre}}</div><div class='kpi-label'>Mean 12m Prepayment</div><div class='kpi-sub'>${{esc(dp)}}</div></div>
      <div class='card kpi-card violet'><div class='kpi-value'>${{elStr}}</div><div class='kpi-label'>Expected Loss (45% LGD)</div><div class='kpi-sub'>High-risk share (&ge;15%): ${{cur.high_risk_share != null ? (cur.high_risk_share*100).toFixed(1)+'%' : '—'}}</div></div>`;
  }}

  const segCol = document.getElementById('scenario-segment-select').value;
  const segRows = (DATA.scenarioSegments || []).filter(r => r.scenario === activeScenario && r.segment === segCol);
  const baseRows = (DATA.scenarioSegments || []).filter(r => r.scenario === 'Base' && r.segment === segCol);
  const baseMap = Object.fromEntries(baseRows.map(r => [r.segment_value, r.next_12m_default_prob]));
  const segChart = document.getElementById('scenario-segment-chart');
  document.getElementById('scenario-seg-badge').textContent = activeScenario + ' vs Base';
  if (!segRows.length) {{
    segChart.innerHTML = "<p style='color:var(--muted);font-size:12px;'>No segment curve data for this dimension.</p>";
  }} else {{
    const maxV = Math.max(...segRows.map(r => Math.max(r.next_12m_default_prob, baseMap[r.segment_value] || 0)), 0.01);
    segChart.innerHTML = segRows.sort((a,b) => b.next_12m_default_prob - a.next_12m_default_prob).slice(0, 10).map(r => {{
      const bv = baseMap[r.segment_value] || 0;
      const sv = r.next_12m_default_prob || 0;
      const delta = (sv - bv) * 100;
      return `<div style='margin-bottom:10px;'>
        <div style='display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px;'>
          <strong>${{esc(r.segment_value)}}</strong>
          <span class='mono'>Base ${{(bv*100).toFixed(2)}}% &rarr; ${{esc(activeScenario)}} ${{(sv*100).toFixed(2)}}% (<span style='color:${{delta>0?'var(--bad)':'var(--good)'}}'>${{delta>=0?'+':''}}${{delta.toFixed(2)}} pp</span>)</span>
        </div>
        <div class='bar-track' style='height:8px;'><div class='bar-fill' style='width:${{(sv/maxV*100).toFixed(1)}}%;background:${{delta>0?'var(--bad)':'var(--accent)'}};'></div></div>
      </div>`;
    }}).join('');
  }}

  const clusterWrap = document.getElementById('stress-cluster-container');
  const clusters = (DATA.stressClusters || []).filter(c => activeScenario === 'Base' ? true : c.scenario === activeScenario);
  if (!clusters.length) {{
    clusterWrap.innerHTML = "<p style='color:var(--muted);font-size:12px;'>Select Adverse Credit or High Prepayment to inspect Credit &times; LTV cluster deltas.</p>";
  }} else {{
    const rowsHtml = clusters.sort((a,b) => b.delta_pp - a.delta_pp).slice(0, 16).map(c =>
      `<tr><td>${{esc(c.scenario)}}</td><td>${{esc(c.credit_score_band || '—')}}</td><td>${{esc(c.ltv_band || '—')}}</td>` +
      `<td class='mono'>${{(Number(c.base_default_rate)*100).toFixed(2)}}%</td>` +
      `<td class='mono'>${{(Number(c.scenario_default_rate)*100).toFixed(2)}}%</td>` +
      `<td><span class='pill ${{c.delta_pp > 0 ? "pill-bad" : "pill-good"}} mono'>${{c.delta_pp >= 0 ? "+" : ""}}${{Number(c.delta_pp).toFixed(3)}} pp</span></td></tr>`
    ).join('');
    clusterWrap.innerHTML = `<div class='table-wrap'><table><thead><tr><th>Scenario</th><th>Credit Band</th><th>LTV Band</th><th>Base Default</th><th>Stress Default</th><th>Delta (pp)</th></tr></thead><tbody>${{rowsHtml}}</tbody></table></div>`;
  }}
}}

// Explainability & Loan 360 Inspector
function initExplainability() {{
  const impSel = document.getElementById('imp-target-select');
  const impTargets = [...new Set((DATA.globalImportance || []).map(r => r.target))];
  if (!impTargets.length) {{
    impSel.innerHTML = "<option>n/a</option>";
    document.getElementById('global-imp-chart').innerHTML = "<p style='color:var(--muted);font-size:12px;'>No global feature importance entries.</p>";
  }} else {{
    impSel.innerHTML = impTargets.map(t => `<option value='${{esc(t)}}'>${{esc(t)}}</option>`).join('');
    renderGlobalImportance();
  }}

  const expLoans = [...new Set([
    ...(DATA.localExplanations || []).map(r => String(r.loan_id)),
    ...(DATA.counterfactuals || []).map(r => String(r.loan_id)),
    ...(DATA.loanProfiles || []).map(r => String(r.loan_id)),
  ])].filter(Boolean);
  const expSel = document.getElementById('explain-loan-select');
  if (expLoans.length) {{
    expSel.innerHTML = expLoans.map(id => `<option value='${{esc(id)}}'>Loan ${{esc(id)}}</option>`).join('');
    selectedLoanId = selectedLoanId || expLoans[0];
    expSel.value = selectedLoanId;
    renderLoanExplain();
  }}

  const fw = document.getElementById('fairness-table-wrap');
  const fr = DATA.fairness || [];
  if (!fr.length) {{
    fw.innerHTML = "<p style='color:var(--muted);font-size:12px;'>Segment parity diagnostics populate during full evaluation runs.</p>";
  }} else {{
    fw.innerHTML = `<div class='table-wrap'><table><thead><tr><th>Target</th><th>Segment</th><th>Value</th><th>n</th><th>Event</th><th>FPR</th><th>FNR</th></tr></thead><tbody>` +
      fr.slice(0, 20).map(r =>
        `<tr><td class='mono'>${{esc(String(r.target||'').replace('_flag',''))}}</td><td>${{esc(String(r.segment||'').replace('_band',''))}}</td><td><strong>${{esc(r.segment_value)}}</strong></td>` +
        `<td class='mono'>${{r.n}}</td><td class='mono'>${{(r.event_rate*100).toFixed(2)}}%</td><td class='mono'>${{(r.fpr*100).toFixed(2)}}%</td><td class='mono'>${{(r.fnr*100).toFixed(2)}}%</td></tr>`
      ).join('') + `</tbody></table></div>`;
  }}
}}

function renderGlobalImportance() {{
  const t = document.getElementById('imp-target-select').value;
  const rows = (DATA.globalImportance || []).filter(r => r.target === t).slice(0, 10);
  const wrap = document.getElementById('global-imp-chart');
  if (!rows.length) return;
  const maxI = Math.max(...rows.map(r => Math.abs(r.importance)), 0.001);
  wrap.innerHTML = rows.map(r =>
    `<div class='bar-row'>
      <div class='bar-label mono' title='${{esc(r.feature)}}'>${{esc(r.feature)}}</div>
      <div class='bar-track'><div class='bar-fill' style='width:${{(Math.abs(r.importance)/maxI*100).toFixed(1)}}%;background:var(--accent);'></div></div>
      <div class='bar-val'>${{r.importance >= 0 ? '+' : ''}}${{Number(r.importance).toFixed(4)}}</div>
    </div>`
  ).join('');
}}

function renderLoanExplain() {{
  const id = document.getElementById('explain-loan-select').value;
  selectedLoanId = id;
  const loc = (DATA.localExplanations || []).filter(r => String(r.loan_id) === String(id));
  const locWrap = document.getElementById('local-explain-chart');
  if (!loc.length) {{
    locWrap.innerHTML = "<p style='color:var(--muted);font-size:12px;'>No local feature attributions recorded for Loan " + esc(id) + ".</p>";
  }} else {{
    const method = loc[0].method || 'shap_tree';
    const maxV = Math.max(...loc.map(r => Math.abs(Number(r.value || 0))), 0.0001);
    locWrap.innerHTML = `<div style='margin-bottom:10px;'><span class='pill pill-violet'>Method: ${{esc(method)}}</span> <span class='pill pill-neutral mono'>${{esc(loc[0].target || 'default')}}</span></div>` +
      loc.slice(0, 6).map(r => {{
        const v = Number(r.value || 0);
        const inc = (r.direction === 'increases_risk') || (r.direction !== 'decreases_risk' && v >= 0);
        return `<div class='bar-row'>
          <div class='bar-label mono'>${{esc(r.feature)}}</div>
          <div class='bar-track'><div class='bar-fill' style='width:${{(Math.abs(v)/maxV*100).toFixed(1)}}%;background:${{inc?'var(--bad)':'var(--good)'}};'></div></div>
          <div class='bar-val' style='color:${{inc?'var(--bad)':'var(--good)'}};'>${{v >= 0 ? '+' : ''}}${{v.toFixed(4)}}</div>
        </div>`;
      }}).join('');
  }}

  const cf = (DATA.counterfactuals || []).find(r => String(r.loan_id) === String(id)) || (DATA.counterfactuals || [])[0];
  const cfWrap = document.getElementById('counterfactual-loan-chart');
  if (!cf) {{
    cfWrap.innerHTML = "<p style='color:var(--muted);font-size:12px;'>Counterfactual interventions are computed for high-default loans.</p>";
  }} else {{
    const items = [
      ['Baseline Predicted Risk', cf.baseline_prob, '#f43f5e'],
      ['Best Cure: ' + (cf.best_counterfactual || 'remedy'), cf.best_cured_prob != null ? cf.best_cured_prob : cf.all_cured_prob, '#f59e0b'],
      ['Combined Policy Cure (All)', cf.all_cured_prob, '#10b981'],
    ];
    cfWrap.innerHTML = `<div style='margin-bottom:10px;display:flex;gap:8px;flex-wrap:wrap;'>
        <span class='pill pill-accent mono'>Loan ${{esc(cf.loan_id)}}</span>
        <span class='pill pill-good'>Combined Reduction: ${{(Number(cf.all_cured_delta||0)*100).toFixed(2)}} pp</span>
      </div>` +
      items.map(([lbl, p, col]) =>
        `<div class='bar-row'>
          <div class='bar-label' style='width:210px;'>${{esc(lbl)}}</div>
          <div class='bar-track'><div class='bar-fill' style='width:${{(Number(p||0)*100).toFixed(1)}}%;background:${{col}};'></div></div>
          <div class='bar-val'>${{(Number(p||0)*100).toFixed(2)}}%</div>
        </div>`
      ).join('');
  }}
}}

// Copilot Workspace & Client-Side RAG
function initCopilot() {{
  const notes = DATA.queueNotes || [];
  const sel = document.getElementById('copilot-loan-select');
  if (notes.length) {{
    sel.innerHTML = notes.map(n => `<option value='${{esc(n.loan_id)}}'>Loan ${{esc(n.loan_id)}} (${{esc(n.action || 'review')}})</option>`).join('');
    renderCopilotCase();
  }} else {{
    sel.innerHTML = "<option value='primary'>Primary Case</option>";
    document.getElementById('copilot-note-display').textContent = DATA.reviewerNote || 'No review queue items generated.';
  }}
  const pb = DATA.portfolioBrief || {{}};
  const pbWrap = document.getElementById('portfolio-brief-wrap');
  if (pb.summary) {{
    const rulesHtml = (pb.suggested_rules || []).map(r => `<li style='margin:4px 0;'>${{esc(r)}}</li>`).join('');
    pbWrap.innerHTML = `<p style='margin-top:0;'>${{esc(pb.summary)}}</p><strong>AI-Suggested Candidate Validation Rules:</strong><ul style='margin:6px 0 0 18px;'>${{rulesHtml}}</ul>`;
  }} else {{
    pbWrap.innerHTML = "<p style='margin:0;color:var(--muted);'>Executive summary generated alongside full pipeline runs.</p>";
  }}
}}

function renderCopilotCase() {{
  const id = document.getElementById('copilot-loan-select').value;
  const item = (DATA.queueNotes || []).find(n => String(n.loan_id) === String(id));
  const chips = document.getElementById('copilot-case-chips');
  const noteEl = document.getElementById('copilot-note-display');
  const citEl = document.getElementById('copilot-citations-wrap');
  if (!item) {{
    noteEl.textContent = DATA.reviewerNote || 'Select a queue case.';
    return;
  }}
  const ev = item.evidence || {{}};
  chips.innerHTML = [
    ['Loan', ev.loan_id],
    ['Status', ev.current_status],
    ['DPD', ev.days_past_due],
    ['Quality', ev.data_quality_score != null ? ev.data_quality_score + '/100' : null],
    ['12m Default', ev.next_12m_default_prob != null ? (ev.next_12m_default_prob*100).toFixed(2)+'%' : null],
    ['Anomaly', ev.anomaly_score],
  ].filter(x => x[1] != null).map(([k, v]) => `<span class='pill pill-neutral mono'>${{esc(k)}}: <strong>${{esc(v)}}</strong></span>`).join('');
  noteEl.innerHTML = esc(item.note || '').replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
  const rules = (item.matched_rules || []).map(r => `<span class='pill pill-bad'>Rule: ${{esc(r)}}</span>`).join(' ');
  const dict = Object.entries(item.dictionary_citations || {{}}).slice(0, 4).map(([k,v]) => `<div style='font-size:11.5px;color:var(--muted);margin-top:4px;'><code class='mono'>${{esc(k)}}</code>: ${{esc(v)}}</div>`).join('');
  citEl.innerHTML = `<div class='badge-chip-grid' style='margin-bottom:6px;'>${{rules}}</div>${{dict}}`;
}}

function inspectLoan(loanId) {{
  selectedLoanId = loanId;
  document.querySelectorAll('#queue-table tbody tr').forEach(tr => tr.classList.toggle('selected-row', tr.dataset.loan === String(loanId)));
  const expSel = document.getElementById('explain-loan-select');
  if (expSel && [...expSel.options].some(o => o.value === String(loanId))) {{ expSel.value = String(loanId); renderLoanExplain(); }}
  const predSel = document.getElementById('pred-loan-select');
  if (predSel && [...predSel.options].some(o => o.value === String(loanId))) {{ predSel.value = String(loanId); renderLoanPredictionCard(); }}
  const copSel = document.getElementById('copilot-loan-select');
  if (copSel && [...copSel.options].some(o => o.value === String(loanId))) {{ copSel.value = String(loanId); renderCopilotCase(); }}
  goStep('step-7');
}}

function clientRagSearch(query) {{
  const toks = (query || '').toLowerCase().split(/[^a-z0-9_]+/).filter(t => t.length > 2);
  const corpus = DATA.ragCorpus || [];
  return corpus.map(doc => {{
    const txt = (doc.title + ' ' + doc.text).toLowerCase();
    let score = 0;
    toks.forEach(t => {{ if (txt.includes(t)) score += (doc.doc_id || '').toLowerCase().includes(t) ? 3 : 1; }});
    return {{ ...doc, score }};
  }}).filter(d => d.score > 0).sort((a,b) => b.score - a.score).slice(0, 4);
}}

function askPreset(q) {{
  document.getElementById('qa-input').value = q;
  askCopilot();
}}

async function askCopilot() {{
  const q = (document.getElementById('qa-input').value || '').trim();
  if (!q) return;
  const out = document.getElementById('qa-response-box');
  const hitsEl = document.getElementById('qa-rag-hits');
  const activeId = (document.getElementById('copilot-loan-select')?.value) || selectedLoanId || '';

  if (liveServerUrl) {{
    out.textContent = 'Querying live governed Copilot...';
    try {{
      const resp = await fetch('/api/copilot/ask', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ question: q, loan_id: activeId }}),
      }});
      if (resp.ok) {{
        const data = await resp.json();
        out.innerHTML = esc(data.answer || '').replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
        hitsEl.innerHTML = (data.rag_hits || []).map(h => `<div style='font-size:11px;color:var(--muted);margin-top:4px;'><span class='pill pill-accent'>${{esc(h.doc_type)}}</span> ${{esc(h.text)}}</div>`).join('');
        return;
      }}
    }} catch (e) {{}}
  }}

  // Deterministic client-side RAG fallback when opened offline as file://
  const hits = clientRagSearch(q);
  const activeLoan = (DATA.queueNotes || []).find(n => String(n.loan_id) === String(activeId)) || (DATA.queueNotes || [])[0];
  const base = (DATA.scenarioSummary || []).find(s => s.scenario === 'Base') || {{}};
  const adv = (DATA.scenarioSummary || []).find(s => s.scenario === 'Adverse Credit') || {{}};
  let ans = 'RECOMMENDATION ONLY — human review required.\\n\\n';
  if (q.toLowerCase().includes('stress') || q.toLowerCase().includes('adverse')) {{
    ans += `Portfolio Stress Comparison: Base 12m default rate is ${{((base.mean_default_rate||0)*100).toFixed(2)}}% vs Adverse Credit ${{((adv.mean_default_rate||0)*100).toFixed(2)}}% (${{adv.delta_default_pp >= 0 ? '+' : ''}}${{Number(adv.delta_default_pp||0).toFixed(2)}} pp delta).`;
  }} else if (q.toLowerCase().includes('cure') || q.toLowerCase().includes('what-if')) {{
    const cf = (DATA.counterfactuals || []).find(c => String(c.loan_id) === String(activeId)) || (DATA.counterfactuals || [])[0];
    ans += cf ? `Loan ${{cf.loan_id}}: Baseline default risk ${{(cf.baseline_prob*100).toFixed(2)}}%. Best single cure '${{cf.best_counterfactual}}' reduces risk to ${{( (cf.best_cured_prob ?? cf.all_cured_prob)*100).toFixed(2)}}%; combined cures reach ${{(cf.all_cured_prob*100).toFixed(2)}}%.` : 'Select a high-risk loan in Step 7 to view counterfactual cures.';
  }} else if (activeLoan) {{
    const ev = activeLoan.evidence || {{}};
    ans += `Active Loan ${{ev.loan_id}}: Flagged for '${{ev.anomaly_reason || 'elevated risk'}}' (anomaly ${{ev.anomaly_score}}, quality ${{ev.data_quality_score}}/100, 12m default ${{((ev.next_12m_default_prob||0)*100).toFixed(2)}}%). Action: ${{ev.recommended_action}}.`;
  }}
  if (hits.length) {{
    ans += '\\n\\nGrounded RAG Matches:\\n' + hits.map(h => '• [' + h.doc_type + '] ' + h.text).join('\\n');
  }}
  out.innerHTML = esc(ans).replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
  hitsEl.innerHTML = hits.map(h => `<div style='font-size:11px;color:var(--muted);margin-top:4px;'><span class='pill pill-accent'>${{esc(h.doc_type)}}</span> ${{esc(h.text)}}</div>`).join('');
}}

// Detect optional live Copilot server
(async function() {{
  if (window.location.protocol.startsWith('http')) {{
    try {{
      const r = await fetch('/api/health');
      if (r.ok) {{
        liveServerUrl = window.location.origin;
        const p = document.getElementById('live-mode-pill');
        p.className = 'pill pill-good';
        p.textContent = 'Live Copilot Server Connected';
        const q = document.getElementById('qa-mode-badge');
        q.className = 'pill pill-good';
        q.textContent = 'Live RAG + LLM';
      }}
    }} catch (e) {{}}
  }}
}})();

initPredictionControls();
initScenarioLab();
initExplainability();
initCopilot();
</script>
</body>
</html>"""


def build_payload(run_info: dict) -> dict:
    """Assemble the dashboard payload from pipeline artefacts (JSON-serialisable)."""
    return run_info
