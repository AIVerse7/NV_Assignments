"""FastMCP server for the Agentic Demand Forecasting & Inventory Advisor.

Exposes the full pipeline output as MCP tools so any MCP-compatible
AI client (Claude Desktop, Cursor, etc.) can query live forecast data,
quality reports, inventory recommendations, and more.

Architecture
------------
  Streamlit app  ──writes──▶  .pipeline_state.json  ◀──reads──  This MCP server
                              (via state_store.py)

Usage
-----
  # Run as stdio MCP server (for Claude Desktop / Cursor):
  python app/mcp_server.py

  # Or with explicit transport:
  python app/mcp_server.py --transport stdio
  python app/mcp_server.py --transport sse --port 8080

Claude Desktop config (~/.claude/claude_desktop_config.json):
  {
    "mcpServers": {
      "demand-forecasting": {
        "command": "/path/to/venv/bin/python",
        "args": ["/path/to/app/mcp_server.py"]
      }
    }
  }
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure app/ is on the path when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastmcp import FastMCP
from state_store import load_state, state_exists

# ── Server instance ───────────────────────────────────────────────────────────
mcp = FastMCP(
    name="Demand Forecasting & Inventory Advisor",
    instructions=(
        "This server exposes live data from the Agentic Demand Forecasting pipeline. "
        "Run the Streamlit app first to populate the state, then query tools here. "
        "Tools cover: dataset profile, data quality, forecasts, inventory recommendations, "
        "SKU health, risk analysis, and the executive summary report."
    ),
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _require_state() -> Dict[str, Any]:
    """Load state or raise a clear error if pipeline hasn't been run yet."""
    if not state_exists():
        raise RuntimeError(
            "No pipeline state found. Please upload a CSV in the Streamlit app "
            "(http://localhost:8501) and run the pipeline first."
        )
    state = load_state()
    if state is None:
        raise RuntimeError("Failed to read pipeline state — the file may be corrupted.")
    return state


def _format_table(records: List[Dict], max_rows: int = 50) -> str:
    """Format a list of dicts as a markdown table."""
    if not records:
        return "_No records._"
    records = records[:max_rows]
    headers = list(records[0].keys())
    sep = "|".join("---" for _ in headers)
    header_row = "| " + " | ".join(str(h) for h in headers) + " |"
    divider = "| " + sep + " |"
    rows = [
        "| " + " | ".join(str(r.get(h, "")) for h in headers) + " |"
        for r in records
    ]
    return "\n".join([header_row, divider] + rows)


# ── Tool 1: Pipeline status ───────────────────────────────────────────────────
@mcp.tool
def get_pipeline_status() -> str:
    """Check whether a pipeline run has been saved and when it was last updated.

    Returns a summary of the pipeline state including when it was last run
    and what data is available.
    """
    if not state_exists():
        return (
            "❌ No pipeline state found.\n\n"
            "**Action required:** Open the Streamlit app at http://localhost:8501, "
            "upload a CSV or Excel sales file, and run the pipeline."
        )
    state = load_state()
    saved_at = state.get("_saved_at", "unknown")
    profile = state.get("profile", {})
    return (
        f"✅ **Pipeline state available**\n\n"
        f"- **Last run:** {saved_at}\n"
        f"- **Dataset:** {profile.get('rows', '?'):,} rows · "
        f"{profile.get('sku_count', '?')} SKUs\n"
        f"- **Date range:** {profile.get('date_min', '?')} → {profile.get('date_max', '?')}\n"
        f"- **Columns:** {', '.join(profile.get('columns', []))}\n\n"
        f"Use the other tools to query forecasts, quality reports, and recommendations."
    )


# ── Tool 2: Dataset profile ───────────────────────────────────────────────────
@mcp.tool
def get_dataset_profile() -> str:
    """Return the full dataset profile from the last ingested file.

    Includes row count, SKU count, date range, and all column names.
    """
    state = _require_state()
    profile = state.get("profile", {})
    if not profile:
        return "No dataset profile available."
    lines = [
        "## 📦 Dataset Profile",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| Total Rows | {profile.get('rows', 0):,} |",
        f"| Unique SKUs | {profile.get('sku_count', 0)} |",
        f"| Date From | {profile.get('date_min', '—')} |",
        f"| Date To | {profile.get('date_max', '—')} |",
        f"| Columns | {len(profile.get('columns', []))} |",
        "",
        "**All columns:** " + ", ".join(f"`{c}`" for c in profile.get("columns", [])),
    ]
    return "\n".join(lines)


# ── Tool 3: Data quality report ───────────────────────────────────────────────
@mcp.tool
def get_quality_report() -> str:
    """Return the full advanced data quality report.

    Covers 9 quality dimensions: completeness, uniqueness, validity,
    consistency, temporal continuity, outliers, distribution, cross-column
    consistency, and per-SKU health.
    """
    state = _require_state()
    qd = state.get("quality", {})
    if not qd:
        return "No quality report available."

    score = qd.get("quality_score", 0)
    readiness = "✅ Ready" if score >= 80 else "⚠️ Needs Attention" if score >= 55 else "🚨 Poor"
    dim_scores = qd.get("dim_scores", {})

    lines = [
        "## 🔍 Data Quality Report",
        "",
        f"**Composite Score:** {score}/100 — {readiness}",
        "",
        "### Quality Dimensions",
        "| Dimension | Score | Status |",
        "|-----------|-------|--------|",
    ]
    for dim, s in dim_scores.items():
        st_icon = "✅" if s >= 80 else "⚠️" if s >= 55 else "🚨"
        lines.append(f"| {dim.replace('_',' ').title()} | {s:.0f}/100 | {st_icon} |")

    lines += ["", "### Issues Detected", ""]
    for iss in qd.get("issues", ["No issues found."]):
        lines.append(f"- {iss}")

    lines += ["", "### Recommendations", ""]
    for rec in qd.get("recommendations", ["No recommendations."]):
        lines.append(f"- ✅ {rec}")

    return "\n".join(lines)


# ── Tool 4: Demand forecast ───────────────────────────────────────────────────
@mcp.tool
def get_forecast(sku: Optional[str] = None, limit: int = 100) -> str:
    """Return demand forecast records.

    Args:
        sku: Optional SKU identifier to filter results. If omitted, returns
             forecasts for all SKUs (up to `limit` rows).
        limit: Maximum number of rows to return (default 100).

    Returns a markdown table with columns: date, sku, forecast_qty,
    lower_bound, upper_bound.
    """
    state = _require_state()
    records: List[Dict] = state.get("forecast_df", [])
    if not records:
        return "No forecast data available."

    if sku:
        records = [r for r in records if str(r.get("sku", "")) == str(sku)]
        if not records:
            available = sorted({str(r["sku"]) for r in state.get("forecast_df", [])})
            return (
                f"No forecast found for SKU `{sku}`.\n\n"
                f"Available SKUs: {', '.join(available[:20])}"
                + (" …" if len(available) > 20 else "")
            )

    header = (
        f"## 📈 Demand Forecast\n\n"
        f"{'SKU: `' + sku + '`' if sku else 'All SKUs'} · "
        f"{min(limit, len(records))} of {len(records)} rows\n\n"
    )
    return header + _format_table(records, max_rows=limit)


# ── Tool 5: Inventory recommendations ────────────────────────────────────────
@mcp.tool
def get_inventory_recommendations(
    risk_filter: Optional[str] = None,
    limit: int = 50,
) -> str:
    """Return inventory recommendations with risk classifications.

    Args:
        risk_filter: Filter by risk status. One of: "Stockout Risk",
                     "Overstock Risk", "Healthy". If omitted, returns all.
        limit: Maximum rows to return (default 50).

    Columns: sku, avg_daily_forecast, stock_on_hand, lead_time_days,
    safety_stock, reorder_point, suggested_order_qty, days_of_cover, risk_status.
    """
    state = _require_state()
    records: List[Dict] = state.get("recommendations_df", [])
    if not records:
        return "No inventory recommendations available."

    if risk_filter:
        records = [r for r in records if r.get("risk_status") == risk_filter]
        if not records:
            return f"No SKUs found with risk status: `{risk_filter}`."

    # Risk summary
    all_rec = state.get("recommendations_df", [])
    so = sum(1 for r in all_rec if r.get("risk_status") == "Stockout Risk")
    ov = sum(1 for r in all_rec if r.get("risk_status") == "Overstock Risk")
    hh = sum(1 for r in all_rec if r.get("risk_status") == "Healthy")

    header = (
        f"## 📦 Inventory Recommendations\n\n"
        f"**Risk Summary:** 🔴 {so} Stockout · 🟡 {ov} Overstock · 🟢 {hh} Healthy\n\n"
        + (f"**Filter:** `{risk_filter}`\n\n" if risk_filter else "")
        + f"Showing {min(limit, len(records))} of {len(records)} SKUs\n\n"
    )
    return header + _format_table(records, max_rows=limit)


# ── Tool 6: SKU health report ─────────────────────────────────────────────────
@mcp.tool
def get_sku_health(sku: Optional[str] = None, grade_filter: Optional[str] = None) -> str:
    """Return per-SKU health grades from the data quality assessment.

    Args:
        sku: Filter by a specific SKU identifier.
        grade_filter: Filter by grade. One of: "A", "B", "C", "D".
                      Grade A = score ≥90, B = ≥75, C = ≥55, D = <55.

    Columns: sku, score, grade, null_pct, negatives, duplicates, cv_pct, row_count.
    """
    state = _require_state()
    health: List[Dict] = state.get("quality", {}).get("sku_health", [])
    if not health:
        return "No SKU health data available."

    if sku:
        health = [h for h in health if str(h.get("sku", "")) == str(sku)]
    if grade_filter:
        health = [h for h in health if h.get("grade") == grade_filter.upper()]

    if not health:
        return f"No SKU health records match the given filters."

    grade_counts = {}
    for h in state.get("quality", {}).get("sku_health", []):
        g = h.get("grade", "?")
        grade_counts[g] = grade_counts.get(g, 0) + 1

    header = (
        f"## 🏥 Per-SKU Health Report\n\n"
        f"**Grade distribution:** "
        + " · ".join(f"{g}: {n}" for g, n in sorted(grade_counts.items()))
        + f"\n\nShowing {len(health)} SKUs\n\n"
    )
    return header + _format_table(health)


# ── Tool 7: Top at-risk SKUs ──────────────────────────────────────────────────
@mcp.tool
def get_top_at_risk_skus(n: int = 10) -> str:
    """Return the top N most urgent at-risk SKUs requiring immediate action.

    Stockout-risk SKUs are ranked by lowest days-of-cover (most urgent first).
    Overstock-risk SKUs are ranked by highest days-of-cover (most bloated first).

    Args:
        n: Number of SKUs to return for each risk category (default 10).
    """
    state = _require_state()
    records: List[Dict] = state.get("recommendations_df", [])
    if not records:
        return "No recommendation data available."

    stockout = sorted(
        [r for r in records if r.get("risk_status") == "Stockout Risk"],
        key=lambda r: float(r.get("days_of_cover", 999)),
    )[:n]

    overstock = sorted(
        [r for r in records if r.get("risk_status") == "Overstock Risk"],
        key=lambda r: -float(r.get("days_of_cover", 0)),
    )[:n]

    lines = [f"## 🚨 Top {n} At-Risk SKUs", ""]

    if stockout:
        lines += [
            f"### 🔴 Stockout Risk — Lowest Days of Cover",
            "",
            _format_table(stockout),
            "",
        ]
    else:
        lines += ["### 🔴 Stockout Risk\n\n_No stockout-risk SKUs detected._\n"]

    if overstock:
        lines += [
            f"### 🟡 Overstock Risk — Highest Days of Cover",
            "",
            _format_table(overstock),
        ]
    else:
        lines += ["### 🟡 Overstock Risk\n\n_No overstock-risk SKUs detected._"]

    return "\n".join(lines)


# ── Tool 8: Executive summary ─────────────────────────────────────────────────
@mcp.tool
def get_executive_summary() -> str:
    """Return the full executive summary report from the last pipeline run.

    Includes forecast readiness, data quality observations, inventory risk
    overview, top at-risk SKUs, and recommended next actions.
    If NVIDIA NIM was configured, returns the LLM-generated narrative.
    Otherwise returns the structured local analysis report.
    """
    state = _require_state()
    summary = state.get("summary")
    if not summary:
        return "No executive summary available."
    provider = state.get("llm_provider", "Unknown")
    model = state.get("model") or "N/A"
    header = f"_Provider: **{provider}** · Model: `{model}`_\n\n---\n\n"
    return header + summary


# ── Tool 9: Temporal gap analysis ────────────────────────────────────────────
@mcp.tool
def get_temporal_gaps(min_gap_days: int = 7) -> str:
    """Return SKUs with temporal gaps in their sales history.

    Useful for identifying data completeness issues before forecasting.

    Args:
        min_gap_days: Only return gaps larger than this many days (default 7).
    """
    state = _require_state()
    gaps: List[Dict] = state.get("quality", {}).get("gap_details", [])
    if not gaps:
        return "✅ No significant temporal gaps detected in the dataset."

    filtered = [g for g in gaps if g.get("max_gap_days", 0) >= min_gap_days]
    if not filtered:
        return f"No gaps larger than {min_gap_days} days found."

    total = state.get("quality", {}).get("total_gaps", 0)
    max_gap = state.get("quality", {}).get("max_gap_days", 0)
    header = (
        f"## ⏳ Temporal Gap Analysis\n\n"
        f"**Total gaps detected:** {total} · **Largest gap:** {max_gap} days\n"
        f"**Filter:** gaps ≥ {min_gap_days} days · showing {len(filtered)} SKUs\n\n"
    )
    return header + _format_table(sorted(filtered, key=lambda x: -x.get("max_gap_days", 0)))


# ── Tool 10: Outlier report ───────────────────────────────────────────────────
@mcp.tool
def get_outlier_report(min_pct: float = 5.0) -> str:
    """Return SKUs with significant demand outliers.

    Outliers are detected using both IQR (1.5×) and Z-score (3σ) methods.

    Args:
        min_pct: Only show SKUs where outliers exceed this % of their
                 total rows (default 5.0%).
    """
    state = _require_state()
    outliers: List[Dict] = state.get("quality", {}).get("outlier_details", [])
    if not outliers:
        return "✅ No demand outliers detected across any SKU."

    filtered = [o for o in outliers if o.get("pct_outliers", 0) >= min_pct]
    if not filtered:
        return f"No SKUs with outlier rate ≥ {min_pct}%."

    total = state.get("quality", {}).get("total_outliers", 0)
    header = (
        f"## 🚨 Outlier Report\n\n"
        f"**Total outlier rows:** {total} · "
        f"**SKUs affected:** {len(outliers)}\n"
        f"**Filter:** outlier % ≥ {min_pct}% · showing {len(filtered)} SKUs\n\n"
    )
    return header + _format_table(
        sorted(filtered, key=lambda x: -x.get("pct_outliers", 0))
    )


# ── Resources ─────────────────────────────────────────────────────────────────
@mcp.resource("forecast://all")
def resource_forecast_all() -> str:
    """Complete forecast dataset as JSON."""
    if not state_exists():
        return json.dumps({"error": "No pipeline state. Run the Streamlit app first."})
    state = load_state() or {}
    return json.dumps(state.get("forecast_df", []), indent=2)


@mcp.resource("recommendations://all")
def resource_recommendations_all() -> str:
    """Complete inventory recommendations as JSON."""
    if not state_exists():
        return json.dumps({"error": "No pipeline state."})
    state = load_state() or {}
    return json.dumps(state.get("recommendations_df", []), indent=2)


@mcp.resource("quality://report")
def resource_quality_report() -> str:
    """Full quality report as JSON."""
    if not state_exists():
        return json.dumps({"error": "No pipeline state."})
    state = load_state() or {}
    q = dict(state.get("quality", {}))
    q.pop("sku_health", None)  # keep response compact
    return json.dumps(q, indent=2)


@mcp.resource("profile://dataset")
def resource_dataset_profile() -> str:
    """Dataset profile metadata as JSON."""
    if not state_exists():
        return json.dumps({"error": "No pipeline state."})
    state = load_state() or {}
    return json.dumps(state.get("profile", {}), indent=2)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    mcp.run()
