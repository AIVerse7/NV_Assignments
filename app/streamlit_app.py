"""Streamlit UI for the Agentic Demand Forecasting & Inventory Advisor.

Blueprint reference: NVIDIA RAG Blueprint (https://build.nvidia.com/nvidia/build-a-rag-pipeline)
Skills reference:    rag-blueprint, accelerated-computing-cudf (https://github.com/NVIDIA/skills)
"""


from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))

from agents import AGNO_AVAILABLE, OPTIONAL_COLUMNS, REQUIRED_COLUMNS, run_agentic_pipeline  # noqa: E402

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Agentic Demand Forecasting — NVIDIA NIM", layout="wide")

st.title("Agentic Demand Forecasting & Inventory Advisor")
st.caption(
    "NVIDIA RAG Blueprint pattern · agno.agent.Agent → NVIDIA NIM · "
    "Skills: rag-blueprint, accelerated-computing-cudf"
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")
    horizon_days = st.slider("Forecast horizon (days)", min_value=3, max_value=30, value=7)
    st.markdown("**Required columns:** `date`, `sku`, `sales_qty`")
    st.markdown("**Optional columns:** `stock_on_hand`, `lead_time_days`, `unit_price`, `location`")
    st.caption("⚡ Column names are auto-detected. If they differ, a mapping UI appears after upload.")
    st.divider()

    st.subheader("NVIDIA NIM")
    api_key_input = st.text_input(
        "NVIDIA API Key",
        type="password",
        help="Set to enable the Executive Summary Agent via agno → NVIDIA NIM. Fallback to local summary if absent.",
    )
    model_input = st.text_input(
        "NVIDIA Model",
        value=os.getenv("NVIDIA_MODEL", "meta/llama-3.1-70b-instruct"),
    )
    if api_key_input:
        os.environ["NVIDIA_API_KEY"] = api_key_input
    if model_input:
        os.environ["NVIDIA_MODEL"] = model_input

    st.divider()
    st.subheader("Framework Status")
    st.markdown(f"**Agno:** {'✅ available' if AGNO_AVAILABLE else '❌ not installed'}")
    nim_configured = bool(os.getenv("NVIDIA_API_KEY", "").strip())
    st.markdown(f"**NVIDIA NIM:** {'✅ configured' if nim_configured else '⚠️ no API key — local fallback'}")

    st.divider()
    st.subheader("NVIDIA References")
    st.markdown("- [RAG Blueprint](https://build.nvidia.com/nvidia/build-a-rag-pipeline)")
    st.markdown("- [NVIDIA Skills](https://github.com/NVIDIA/skills)")
    st.markdown("- [rag-blueprint skill](https://github.com/NVIDIA/skills/tree/main/skills/rag-blueprint)")
    st.markdown("- [cuDF skill](https://github.com/NVIDIA/skills/tree/main/skills/accelerated-computing-cudf)")

# ── File upload ───────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload sales CSV or Excel",
    type=["csv", "xlsx", "xls"],
    help="Use sample_data/sample_sales.csv for a quick demo.",
)

if uploaded_file is None:
    st.info("Upload a CSV/Excel file to start. Use `sample_data/sample_sales.csv` for a quick test.")
    st.stop()

# ── Read file to detect columns ───────────────────────────────────────────────
uploaded_file.seek(0)
if uploaded_file.name.endswith(".csv"):
    preview_df = pd.read_csv(uploaded_file)
else:
    preview_df = pd.read_excel(uploaded_file)

preview_df.columns = [str(c).strip().lower() for c in preview_df.columns]
detected_cols = list(preview_df.columns)

# Check if mapping is needed (required columns not already present)
already_valid = REQUIRED_COLUMNS.issubset(set(detected_cols))

if not already_valid:
    st.warning(
        f"Your file columns **{detected_cols}** don't match the required schema. "
        f"Please map them below."
    )
    st.subheader("🗂️ Column Mapping")
    st.caption("Map your CSV columns to the expected schema. Required fields must be mapped.")

    NONE_OPTION = "— skip —"
    col_options = [NONE_OPTION] + detected_cols

    def best_guess(target: str) -> str:
        """Return the column name most likely matching target, or NONE_OPTION."""
        # Exact match after lower+strip already done
        if target in detected_cols:
            return target
        # Partial / common alias matching
        aliases = {
            "date": [
                "order_date", "orderdate", "transaction_date", "sale_date",
                "trans_date", "dt", "period", "shipdate", "deliverydate",
                "procureddate",
            ],
            "sku": [
                "product_id", "_productid", "item_id", "product_code",
                "item_code", "article", "product", "item", "productid",
            ],
            "sales_qty": [
                "quantity", "qty", "units", "sales", "demand", "sold",
                "sales_quantity", "quantity_sold", "order_quantity",
                "order quantity",
            ],
            "stock_on_hand": [
                "stock", "inventory", "on_hand", "soh", "current_stock",
            ],
            "lead_time_days": [
                "lead_time", "leadtime", "lt", "replenishment_days",
            ],
            "unit_price": [
                "price", "unit_cost", "cost", "selling_price",
                "unit price", "unitprice",
            ],
            "location": [
                "warehouse", "store", "site", "region", "branch",
                "warehousecode", "warehouse_code",
            ],
        }
        for alias in aliases.get(target, []):
            if alias in detected_cols:
                return alias
        return NONE_OPTION

    mapping = {}
    req_cols = sorted(REQUIRED_COLUMNS)
    opt_cols = sorted(OPTIONAL_COLUMNS)

    st.markdown("**Required columns** *(must be mapped)*")
    req_map_cols = st.columns(len(req_cols))
    for col_ui, req in zip(req_map_cols, req_cols):
        default = best_guess(req)
        default_idx = col_options.index(default) if default in col_options else 0
        mapping[req] = col_ui.selectbox(
            f"`{req}` ✳️",
            options=col_options,
            index=default_idx,
            key=f"map_{req}",
        )

    st.markdown("**Optional columns** *(leave as — skip — if not present)*")
    opt_map_cols = st.columns(len(opt_cols))
    for col_ui, opt in zip(opt_map_cols, opt_cols):
        default = best_guess(opt)
        default_idx = col_options.index(default) if default in col_options else 0
        mapping[opt] = col_ui.selectbox(
            f"`{opt}`",
            options=col_options,
            index=default_idx,
            key=f"map_{opt}",
        )

    # Validate required mappings
    missing_req = [r for r in req_cols if mapping.get(r) == NONE_OPTION]
    if missing_req:
        st.error(f"Please map all required columns. Missing: {missing_req}")
        st.stop()

    # Apply mapping: rename columns in preview_df
    rename_map = {
        mapping[target]: target
        for target in mapping
        if mapping[target] != NONE_OPTION and mapping[target] != target
    }
    # Drop unmapped optional columns from the rename consideration; keep others as-is
    mapped_df = preview_df.rename(columns=rename_map)

    # Convert back to a file-like buffer for the pipeline
    buf = io.BytesIO()
    mapped_df.to_csv(buf, index=False)
    buf.seek(0)
    buf.name = uploaded_file.name  # type: ignore[attr-defined]
    file_for_pipeline = buf
else:
    # Columns already match — pass file directly
    uploaded_file.seek(0)
    file_for_pipeline = uploaded_file

if not already_valid:
    with st.expander("Preview remapped data", expanded=False):
        st.dataframe(mapped_df.head(10), width="stretch")

# ── Run pipeline ──────────────────────────────────────────────────────────────
with st.spinner("Running agentic pipeline…"):
    try:
        results, artifacts = run_agentic_pipeline(file_for_pipeline, horizon_days=horizon_days)
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")
        st.stop()

st.success("Five-agent pipeline completed.")

# ── Agent handoff trace ───────────────────────────────────────────────────────
st.subheader("Agent Handoff Trace")
st.caption("Each agent maps to a stage in the NVIDIA RAG Blueprint pipeline.")
cols = st.columns(5)
stage_labels = {
    "ingestion": "① Ingest",
    "quality": "② Quality Gate",
    "forecast": "③ Reasoning",
    "inventory": "④ Advisory",
    "summary": "⑤ Report Gen",
}
for col, (key, stage) in zip(cols, stage_labels.items()):
    result = results[key]
    with col:
        st.metric(stage, result.status.upper())
        st.caption(f"**{result.agent_name}**")
        st.caption(result.message)

st.divider()


# ── 1. Dataset profile ────────────────────────────────────────────────────────
st.subheader("1 · Data Ingestion Agent — Dataset Profile")

_df  = artifacts["df"]
_pro = artifacts["profile"]

# ── KPI banner ────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
kpi_style = (
    "background:linear-gradient(135deg,#1e293b,#0f172a);"
    "border-radius:12px;padding:18px 16px;text-align:center;"
)
def _kpi(col, icon, label, value, sub=""):
    col.markdown(
        f"""<div style="{kpi_style}">
            <div style="font-size:28px">{icon}</div>
            <div style="font-size:22px;font-weight:800;color:#f1f5f9;margin:4px 0">{value}</div>
            <div style="font-size:12px;color:#94a3b8">{label}</div>
            {"" if not sub else f'<div style="font-size:11px;color:#64748b;margin-top:2px">{sub}</div>'}
        </div>""",
        unsafe_allow_html=True,
    )

_kpi(k1, "📦", "Total Rows",    f"{_pro['rows']:,}")
_kpi(k2, "🏷️", "Unique SKUs",   f"{_pro['sku_count']:,}")
_kpi(k3, "📅", "Date From",     str(_pro["date_min"]))
_kpi(k4, "📅", "Date To",       str(_pro["date_max"]))
_kpi(k5, "🗂️", "Columns",       f"{len(_pro['columns'])}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Date coverage timeline ────────────────────────────────────────────────────
st.markdown("#### 📆 Sales Volume Over Time")
if "date" in _df.columns and "sales_qty" in _df.columns:
    daily = _df.groupby("date")["sales_qty"].sum().reset_index().sort_values("date")
    fig_tl, ax_tl = plt.subplots(figsize=(11, 2.8))
    ax_tl.fill_between(daily["date"], daily["sales_qty"], alpha=0.25, color="#6366f1")
    ax_tl.plot(daily["date"], daily["sales_qty"], color="#6366f1", linewidth=1.2)
    ax_tl.set_xlabel("Date")
    ax_tl.set_ylabel("Total Sales Qty")
    ax_tl.set_title("Aggregated Daily Sales Volume", fontsize=11, fontweight="bold")
    ax_tl.tick_params(axis="x", rotation=30)
    fig_tl.tight_layout()
    st.pyplot(fig_tl)
    plt.close(fig_tl)

# ── Top SKUs + SKU distribution ───────────────────────────────────────────────
col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("#### 🏆 Top 15 SKUs by Total Sales")
    top_skus = (
        _df.groupby("sku")["sales_qty"].sum()
        .sort_values(ascending=False).head(15).reset_index()
    )
    fig_sku, ax_sku = plt.subplots(figsize=(7, 4))
    colors_sku = plt.cm.Blues(
        [0.3 + 0.7 * (1 - i / len(top_skus)) for i in range(len(top_skus))]
    )
    ax_sku.barh(top_skus["sku"][::-1].astype(str), top_skus["sales_qty"][::-1],
                color=colors_sku, height=0.6)
    ax_sku.set_xlabel("Total Sales Qty")
    ax_sku.set_title("Top 15 SKUs", fontsize=11, fontweight="bold")
    fig_sku.tight_layout()
    st.pyplot(fig_sku)
    plt.close(fig_sku)

with col_right:
    st.markdown("#### 📊 Sales Qty per SKU (distribution)")
    sku_totals = _df.groupby("sku")["sales_qty"].sum()
    fig_box, ax_box = plt.subplots(figsize=(4.5, 4))
    ax_box.boxplot(sku_totals.values, vert=True, patch_artist=True,
                   boxprops=dict(facecolor="#6366f1", alpha=0.5),
                   medianprops=dict(color="#f1f5f9", linewidth=2))
    ax_box.set_ylabel("Total Sales Qty")
    ax_box.set_xticks([])
    ax_box.set_title("SKU Sales Distribution", fontsize=11, fontweight="bold")
    fig_box.tight_layout()
    st.pyplot(fig_box)
    plt.close(fig_box)

# ── Column schema table ───────────────────────────────────────────────────────
st.markdown("#### 🗂️ Column Schema")
schema_rows = []
for col in _df.columns:
    null_n = int(_df[col].isna().sum())
    null_p = round(null_n / len(_df) * 100, 1) if len(_df) else 0
    unique_n = _df[col].nunique()
    sample = str(_df[col].dropna().iloc[0]) if _df[col].notna().any() else "—"
    schema_rows.append({
        "Column": col,
        "Type": str(_df[col].dtype),
        "Non-Null": len(_df) - null_n,
        "Null %": f"{null_p}%",
        "Unique": unique_n,
        "Sample Value": sample[:40],
    })
schema_df = pd.DataFrame(schema_rows)
st.dataframe(schema_df, width="stretch", hide_index=True)

# ── Data preview ──────────────────────────────────────────────────────────────
with st.expander("🔍 Interactive Data Preview (first 200 rows)", expanded=False):
    search_col = st.selectbox("Filter by column", ["— all —"] + list(_df.columns), key="preview_filter_col")
    search_val = st.text_input("Contains value", key="preview_filter_val")
    preview = _df.head(200)
    if search_col != "— all —" and search_val:
        mask = preview[search_col].astype(str).str.contains(search_val, case=False, na=False)
        preview = preview[mask]
    st.dataframe(preview, width="stretch", hide_index=True)
    st.caption(f"Showing {len(preview)} rows after filter.")


# ── 2. Data quality ───────────────────────────────────────────────────────────
st.subheader("2 · Data Quality Agent — Advanced Quality Report")
qd = artifacts["quality"]
score = qd["quality_score"]

# ── Score banner ──────────────────────────────────────────────────────────────
score_color = "#22c55e" if score >= 80 else "#f59e0b" if score >= 55 else "#ef4444"
score_label = "Excellent" if score >= 80 else "Needs Attention" if score >= 55 else "Poor"
st.markdown(
    f"""
    <div style="background:linear-gradient(135deg,#1e293b,#0f172a);border-radius:16px;
                padding:24px 32px;display:flex;align-items:center;gap:32px;margin-bottom:16px;">
        <div style="text-align:center;min-width:110px;">
            <div style="font-size:56px;font-weight:800;color:{score_color};line-height:1">{score}</div>
            <div style="color:#94a3b8;font-size:13px;margin-top:4px">out of 100</div>
        </div>
        <div>
            <div style="font-size:22px;font-weight:700;color:#f1f5f9">{score_label} Data Quality</div>
            <div style="color:#94a3b8;font-size:14px;margin-top:4px">
                Composite score across 9 quality dimensions · Weighted assessment
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Dimension scores ──────────────────────────────────────────────────────────
dim_scores = qd.get("dim_scores", {})
dim_labels = {
    "completeness": "Completeness",
    "uniqueness":   "Uniqueness",
    "validity":     "Validity",
    "consistency":  "Consistency",
    "temporal":     "Temporal",
    "outliers":     "Outliers",
    "distribution": "Distribution",
    "cross_column": "Cross-Column",
    "sku_health":   "SKU Health",
}
if dim_scores:
    st.markdown("#### 📊 Quality Dimensions")
    dim_cols = st.columns(len(dim_scores))
    for col_ui, (dim, label) in zip(dim_cols, dim_labels.items()):
        val = dim_scores.get(dim, 100)
        c = "#22c55e" if val >= 80 else "#f59e0b" if val >= 55 else "#ef4444"
        col_ui.markdown(
            f"""<div style="background:#1e293b;border-radius:10px;padding:12px 8px;text-align:center;">
                <div style="font-size:26px;font-weight:700;color:{c}">{val:.0f}</div>
                <div style="color:#94a3b8;font-size:11px;margin-top:2px">{label}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    # Bar chart of dimension scores
    fig_dim, ax_dim = plt.subplots(figsize=(10, 3))
    labels = [dim_labels[d] for d in dim_labels if d in dim_scores]
    values = [dim_scores[d] for d in dim_labels if d in dim_scores]
    colors = ["#22c55e" if v >= 80 else "#f59e0b" if v >= 55 else "#ef4444" for v in values]
    bars = ax_dim.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.55)
    ax_dim.set_xlim(0, 100)
    ax_dim.axvline(80, color="#22c55e", linestyle="--", linewidth=0.8, alpha=0.6, label="Good (80)")
    ax_dim.axvline(55, color="#f59e0b", linestyle="--", linewidth=0.8, alpha=0.6, label="Fair (55)")
    ax_dim.set_xlabel("Score")
    ax_dim.set_title("Quality Dimension Breakdown", fontsize=12, fontweight="bold")
    ax_dim.legend(fontsize=9)
    for bar, val in zip(bars, values[::-1]):
        ax_dim.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0f}", va="center", fontsize=9)
    fig_dim.tight_layout()
    st.pyplot(fig_dim)
    plt.close(fig_dim)

st.divider()

# ── Key metrics row ───────────────────────────────────────────────────────────
st.markdown("#### 🔍 Key Metrics")
km1, km2, km3, km4, km5, km6 = st.columns(6)
km1.metric("Duplicates",     qd.get("duplicate_count", 0))
km2.metric("Negative Sales", qd.get("negative_sales", 0))
km3.metric("Zero Sales",     qd.get("zero_sales", 0))
km4.metric("Outliers",       qd.get("total_outliers", 0))
km5.metric("Temporal Gaps",  qd.get("total_gaps", 0))
km6.metric("Max Gap (days)", qd.get("max_gap_days", 0))

# ── Completeness heatmap ──────────────────────────────────────────────────────
null_pct = qd.get("null_pct", {})
if null_pct:
    st.markdown("#### 🟥 Completeness Heatmap")
    null_df = pd.DataFrame(
        {"Column": list(null_pct.keys()), "Null %": list(null_pct.values())}
    ).sort_values("Null %", ascending=False)
    fig_null, ax_null = plt.subplots(figsize=(10, max(2, len(null_df) * 0.45)))
    bar_colors = ["#ef4444" if v > 20 else "#f59e0b" if v > 5 else "#22c55e" for v in null_df["Null %"]]
    ax_null.barh(null_df["Column"][::-1], null_df["Null %"][::-1], color=bar_colors[::-1], height=0.5)
    ax_null.set_xlim(0, 100)
    ax_null.axvline(5,  color="#f59e0b", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_null.axvline(20, color="#ef4444", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_null.set_xlabel("Null %")
    ax_null.set_title("Column Completeness (% missing)", fontsize=11, fontweight="bold")
    fig_null.tight_layout()
    st.pyplot(fig_null)
    plt.close(fig_null)

# ── Distribution stats ────────────────────────────────────────────────────────
skewness = qd.get("skewness")
kurtosis = qd.get("kurtosis")
if skewness is not None:
    st.markdown("#### 📈 Sales Distribution")
    d1, d2, d3 = st.columns(3)
    d1.metric("Skewness", f"{skewness:.3f}",
              help="Values >2 or <-2 indicate heavy tails — consider log-transform.")
    d2.metric("Kurtosis", f"{kurtosis:.3f}",
              help="High kurtosis means extreme values are more likely.")
    d3.metric("Distribution Shape",
              "Skewed ⚠️" if abs(skewness) > 2 else "Near-Normal ✅")
    # Histogram of sales_qty
    if "df" in artifacts:
        sales_vals = artifacts["df"]["sales_qty"].dropna()
        fig_hist, ax_hist = plt.subplots(figsize=(8, 3))
        ax_hist.hist(sales_vals, bins=50, color="#6366f1", edgecolor="none", alpha=0.8)
        ax_hist.set_xlabel("sales_qty")
        ax_hist.set_ylabel("Frequency")
        ax_hist.set_title("Sales Quantity Distribution", fontsize=11, fontweight="bold")
        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

# ── Outlier detail table ──────────────────────────────────────────────────────
outlier_details = qd.get("outlier_details", [])
if outlier_details:
    st.markdown("#### 🚨 Outlier Breakdown by SKU")
    out_df = pd.DataFrame(outlier_details).sort_values("pct_outliers", ascending=False)
    st.dataframe(out_df, width="stretch", hide_index=True)

# ── Temporal gap table ────────────────────────────────────────────────────────
gap_details = qd.get("gap_details", [])
if gap_details:
    st.markdown("#### ⏳ Temporal Gap Analysis")
    gap_df = pd.DataFrame(gap_details).sort_values("max_gap_days", ascending=False)
    st.dataframe(gap_df, width="stretch", hide_index=True)

# ── Per-SKU health table ──────────────────────────────────────────────────────
sku_health = qd.get("sku_health", [])
if sku_health:
    st.markdown("#### 🏥 Per-SKU Health Report")
    sh_df = pd.DataFrame(sku_health).sort_values("score", ascending=False)

    def _grade_color(grade: str) -> str:
        return {"A": "background-color:#14532d;color:#bbf7d0",
                "B": "background-color:#1e3a5f;color:#bfdbfe",
                "C": "background-color:#78350f;color:#fef3c7",
                "D": "background-color:#7f1d1d;color:#fecaca"}.get(grade, "")

    st.dataframe(
        sh_df.style.map(_grade_color, subset=["grade"]),
        width="stretch",
        hide_index=True,
    )

# ── Issues & Recommendations ──────────────────────────────────────────────────
st.markdown("#### ⚠️ Issues Detected")
issues_list = qd.get("issues", [])
for iss in issues_list:
    st.markdown(f"- {iss}")

recs = qd.get("recommendations", [])
if recs:
    st.markdown("#### ✅ Remediation Recommendations")
    for r in recs:
        st.success(r)


# ── 3. Forecast ───────────────────────────────────────────────────────────────
st.subheader("3 · Forecast Agent — Demand Forecast")
st.dataframe(artifacts["forecast_df"], width="stretch")

selected_sku = st.selectbox("Select SKU for forecast chart", sorted(artifacts["forecast_df"]["sku"].unique()))
fdf = artifacts["forecast_df"][artifacts["forecast_df"]["sku"] == selected_sku]
fig, ax = plt.subplots()
ax.plot(fdf["date"], fdf["forecast_qty"], marker="o", label="Forecast")
ax.fill_between(fdf["date"], fdf["lower_bound"], fdf["upper_bound"], alpha=0.2, label="Confidence range")
ax.set_title(f"Demand Forecast — {selected_sku}")
ax.set_xlabel("Date")
ax.set_ylabel("Forecast Qty")
ax.tick_params(axis="x", rotation=45)
ax.legend()
st.pyplot(fig)

# ── 4. Inventory advisor ──────────────────────────────────────────────────────
st.subheader("4 · Inventory Advisor Agent — Recommendations")
rec_df = artifacts["recommendations_df"]

risk_counts = rec_df["risk_status"].value_counts()
r1, r2, r3 = st.columns(3)
r1.metric("🔴 Stockout Risk", int(risk_counts.get("Stockout Risk", 0)))
r2.metric("🟡 Overstock Risk", int(risk_counts.get("Overstock Risk", 0)))
r3.metric("🟢 Healthy", int(risk_counts.get("Healthy", 0)))

st.dataframe(rec_df, width="stretch")

st.download_button(
    "Download recommendations as CSV",
    rec_df.to_csv(index=False),
    file_name="inventory_recommendations.csv",
    mime="text/csv",
)

# ── 5. Executive summary ──────────────────────────────────────────────────────
st.subheader("5 · Executive Summary Agent — NVIDIA NIM Report")

provider  = artifacts.get("llm_provider", "Unknown")
model     = artifacts.get("model") or "N/A"
agno_used = artifacts.get("agno_used", False)
nim_err   = artifacts.get("nim_error")

# ── Provider / model badge row ────────────────────────────────────────────────
is_nim = "NIM" in provider
badge_bg = "#14532d" if is_nim else "#1e3a5f" if not nim_err else "#78350f"
badge_label = "🟢 NVIDIA NIM" if is_nim else "🔵 Local Analysis"
st.markdown(
    f"""<div style="display:flex;align-items:center;gap:16px;margin-bottom:16px;">
        <div style="background:{badge_bg};border-radius:8px;padding:8px 18px;
                    font-weight:700;font-size:14px;color:#f1f5f9;">
            {badge_label}
        </div>
        <div style="color:#94a3b8;font-size:13px;">
            Model: <code style="color:#cbd5e1">{model}</code> &nbsp;·&nbsp;
            Agno Agent: {"<span style='color:#22c55e'>✅ Yes</span>" if agno_used else "<span style='color:#f59e0b'>Fallback</span>"}
        </div>
    </div>""",
    unsafe_allow_html=True,
)

if nim_err:
    st.info(f"ℹ️ NVIDIA NIM not configured — showing detailed local analysis report. Add your `NVIDIA_API_KEY` in the sidebar to enable LLM narrative.", icon="💡")

# ── Risk summary strip ────────────────────────────────────────────────────────
rec_df_sum = artifacts.get("recommendations_df", pd.DataFrame())
if not rec_df_sum.empty:
    risk_counts = rec_df_sum["risk_status"].value_counts()
    so = int(risk_counts.get("Stockout Risk", 0))
    ov = int(risk_counts.get("Overstock Risk", 0))
    hh = int(risk_counts.get("Healthy", 0))
    total = so + ov + hh
    so_pct = so / total * 100 if total else 0
    ov_pct = ov / total * 100 if total else 0
    hh_pct = hh / total * 100 if total else 0
    bar_html = (
        f'<div style="height:10px;border-radius:6px;overflow:hidden;display:flex;margin:8px 0 16px;">'
        f'<div style="width:{so_pct:.1f}%;background:#ef4444;"></div>'
        f'<div style="width:{ov_pct:.1f}%;background:#f59e0b;"></div>'
        f'<div style="width:{hh_pct:.1f}%;background:#22c55e;"></div>'
        f'</div>'
    )
    sr1, sr2, sr3 = st.columns(3)
    sr1.markdown(f"<div style='text-align:center'><span style='font-size:28px;font-weight:800;color:#ef4444'>{so}</span><br><span style='color:#94a3b8;font-size:12px'>🔴 Stockout Risk</span></div>", unsafe_allow_html=True)
    sr2.markdown(f"<div style='text-align:center'><span style='font-size:28px;font-weight:800;color:#f59e0b'>{ov}</span><br><span style='color:#94a3b8;font-size:12px'>🟡 Overstock Risk</span></div>", unsafe_allow_html=True)
    sr3.markdown(f"<div style='text-align:center'><span style='font-size:28px;font-weight:800;color:#22c55e'>{hh}</span><br><span style='color:#94a3b8;font-size:12px'>🟢 Healthy</span></div>", unsafe_allow_html=True)
    st.markdown(bar_html, unsafe_allow_html=True)

# ── Rendered report ───────────────────────────────────────────────────────────
summary_text = artifacts["summary"]
st.markdown(
    f"""<div style="background:linear-gradient(135deg,#0f172a,#1e293b);border-radius:14px;
                    padding:28px 32px;border:1px solid #334155;margin-top:8px;">""",
    unsafe_allow_html=True,
)
st.markdown(summary_text)
st.markdown("</div>", unsafe_allow_html=True)

# ── Download button ───────────────────────────────────────────────────────────
st.download_button(
    "📥 Download Report (.md)",
    data=summary_text,
    file_name="executive_summary.md",
    mime="text/markdown",
)
