"""Multi-agent demand forecasting pipeline.

Architecture follows the NVIDIA RAG Blueprint pattern
(https://build.nvidia.com/nvidia/build-a-rag-pipeline):
  Ingest → Quality Gate → Reasoning/Forecasting → Advisory → Report Generation

Each stage is a discrete agent with a single responsibility and a structured
AgentResult output that is handed to the next agent in the chain.

The deterministic agents (DataIngestion, DataQuality, Forecast, InventoryAdvisor)
run locally so the demo is reliable without GPU or API access.

ExecutiveSummaryAgent is a real agno.agent.Agent backed by NVIDIA NIM
(meta/llama-3.1-70b-instruct via the OpenAI-compatible endpoint). It falls
back to a local deterministic summary when the API key is absent.

NVIDIA Skills used
------------------
* rag-blueprint  — pipeline decomposition pattern (ingest → retrieve → reason → report)
  https://github.com/NVIDIA/skills/tree/main/skills/rag-blueprint
* accelerated-computing-cudf — cuDF/RAPIDS drop-in guidance for production scale-out
  https://github.com/NVIDIA/skills/tree/main/skills/accelerated-computing-cudf
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nim_client import NvidiaNIMClient

# ── Agno + NIM model wiring ──────────────────────────────────────────────────
try:
    from agno.agent import Agent as AgnoAgent
    from agno.models.openai.like import OpenAILike

    def _build_nim_agno_agent(name: str, description: str) -> Optional[AgnoAgent]:
        """Return an agno.Agent backed by NVIDIA NIM, or None if key is absent."""
        api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        base_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()
        model_id = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-70b-instruct").strip()
        if not api_key:
            return None
        nim_model = OpenAILike(
            id=model_id,
            api_key=api_key,
            base_url=base_url,
            temperature=0.2,
            max_tokens=700,
        )
        return AgnoAgent(model=nim_model, name=name, description=description)

    AGNO_AVAILABLE = True
except Exception:  # pragma: no cover
    AgnoAgent = None  # type: ignore
    AGNO_AVAILABLE = False

    def _build_nim_agno_agent(name: str, description: str) -> None:  # type: ignore
        return None


# ── Schema ───────────────────────────────────────────────────────────────────
REQUIRED_COLUMNS = {"date", "sku", "sales_qty"}
OPTIONAL_COLUMNS = {"stock_on_hand", "lead_time_days", "unit_price", "location"}


@dataclass
class AgentResult:
    agent_name: str
    status: str
    message: str
    data: Dict[str, Any]


# ── Agent 1: Data Ingestion ───────────────────────────────────────────────────
class DataIngestionAgent:
    """Ingest stage — mirrors the 'document ingestion' node in the RAG Blueprint.

    Validates schema, normalises types, and emits a structured DataFrame with
    a dataset profile for downstream agents.
    """

    name = "Data Ingestion Agent"

    def run(self, uploaded_file: Any) -> AgentResult:
        filename = getattr(uploaded_file, "name", "uploaded_file")
        if filename.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            raise ValueError("Unsupported file type. Please upload CSV or Excel.")

        df.columns = [str(c).strip().lower() for c in df.columns]
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["sales_qty"] = pd.to_numeric(df["sales_qty"], errors="coerce")
        for col in ["stock_on_hand", "lead_time_days", "unit_price"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["date", "sku", "sales_qty"])
        df = df.sort_values(["sku", "date"]).reset_index(drop=True)

        # Production note: replace pd.read_csv with cudf.read_csv (RAPIDS / cuDF skill)
        # for GPU-accelerated ingestion at millions-of-rows scale.

        profile = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "sku_count": int(df["sku"].nunique()),
            "date_min": str(df["date"].min().date()) if len(df) else None,
            "date_max": str(df["date"].max().date()) if len(df) else None,
        }
        return AgentResult(self.name, "success", "File ingested and normalised successfully.", {"df": df, "profile": profile})


# ── Agent 2: Data Quality ─────────────────────────────────────────────────────
class DataQualityAgent:
    """Advanced quality gate — multi-dimensional data quality assessment.

    Runs 9 quality dimensions and produces a weighted quality score,
    per-SKU health grades, temporal gap analysis, and actionable remediation
    recommendations passed to downstream agents.
    """

    name = "Data Quality Agent"

    # Dimension weights (must sum to 1.0)
    _WEIGHTS = {
        "completeness":   0.20,
        "uniqueness":     0.15,
        "validity":       0.15,
        "consistency":    0.10,
        "temporal":       0.15,
        "outliers":       0.10,
        "distribution":   0.05,
        "cross_column":   0.05,
        "sku_health":     0.05,
    }

    def run(self, df: pd.DataFrame) -> AgentResult:
        issues: List[str] = []
        recommendations: List[str] = []
        dim_scores: Dict[str, float] = {}

        # ── 1. Completeness ───────────────────────────────────────────────────
        null_pct = (df.isna().mean() * 100).round(2).to_dict()
        critical_null = {c: v for c, v in null_pct.items()
                         if c in {"date", "sku", "sales_qty"} and v > 0}
        non_critical_null = {c: v for c, v in null_pct.items()
                             if c not in {"date", "sku", "sales_qty"} and v > 30}
        completeness_penalty = sum(critical_null.values()) * 3 + sum(non_critical_null.values()) * 0.5
        dim_scores["completeness"] = max(0, 100 - completeness_penalty)
        if critical_null:
            issues.append(f"Critical nulls in required columns: { {k: f'{v:.1f}%' for k, v in critical_null.items()} }")
            recommendations.append("Impute or drop rows with missing date/sku/sales_qty before forecasting.")
        if non_critical_null:
            issues.append(f"High nulls (>30%) in optional columns: { {k: f'{v:.1f}%' for k, v in non_critical_null.items()} }")

        # ── 2. Uniqueness (duplicates) ────────────────────────────────────────
        dup_cols = ["date", "sku"] + (["location"] if "location" in df.columns else [])
        dup_mask = df.duplicated(subset=dup_cols, keep=False)
        duplicate_count = int(dup_mask.sum())
        dup_rate = duplicate_count / len(df) * 100 if len(df) else 0
        dim_scores["uniqueness"] = max(0, 100 - dup_rate * 5)
        if duplicate_count:
            issues.append(f"{duplicate_count} duplicate date/SKU records ({dup_rate:.1f}% of rows).")
            recommendations.append("Aggregate duplicates by summing sales_qty per date/SKU/location.")

        # ── 3. Validity (type & range checks) ────────────────────────────────
        date_parse_failures = int(df["date"].isna().sum()) - int(df["date"].isna().sum())  # already parsed
        invalid_dates = int(pd.to_datetime(df["date"], errors="coerce").isna().sum())
        negative_sales = int((df["sales_qty"] < 0).sum())
        zero_sales = int((df["sales_qty"] == 0).sum())
        validity_issues = invalid_dates * 5 + negative_sales * 3 + zero_sales * 0.2
        dim_scores["validity"] = max(0, 100 - validity_issues)
        if invalid_dates:
            issues.append(f"{invalid_dates} rows with unparseable dates.")
            recommendations.append("Standardise date format to ISO-8601 (YYYY-MM-DD).")
        if negative_sales:
            issues.append(f"{negative_sales} rows with negative sales_qty (likely returns).")
            recommendations.append("Decide whether to treat negatives as returns and filter or invert them.")
        if zero_sales:
            issues.append(f"{zero_sales} rows with zero sales_qty ({zero_sales/len(df)*100:.1f}% of rows).")

        # ── 4. Consistency (price / stock sanity) ────────────────────────────
        consistency_score = 100.0
        price_issues = 0
        stock_issues = 0
        if "unit_price" in df.columns:
            neg_price = int((df["unit_price"].dropna() < 0).sum())
            price_issues += neg_price
            if neg_price:
                issues.append(f"{neg_price} rows with negative unit_price.")
                recommendations.append("Review negative unit_price entries — likely data entry errors.")
        if "stock_on_hand" in df.columns:
            neg_stock = int((df["stock_on_hand"].dropna() < 0).sum())
            stock_issues += neg_stock
            if neg_stock:
                issues.append(f"{neg_stock} rows with negative stock_on_hand.")
        consistency_score = max(0, 100 - (price_issues + stock_issues) * 5)
        dim_scores["consistency"] = consistency_score

        # ── 5. Temporal continuity (gap detection) ────────────────────────────
        gap_details: List[Dict] = []
        total_gaps = 0
        max_gap_days = 0
        for sku, grp in df.groupby("sku"):
            dates = grp["date"].dropna().sort_values().drop_duplicates()
            if len(dates) < 2:
                continue
            diffs = dates.diff().dropna()
            median_freq = diffs.median()
            gaps = diffs[diffs > median_freq * 2]
            total_gaps += len(gaps)
            if not gaps.empty:
                worst = gaps.max()
                max_gap_days = max(max_gap_days, int(worst.days))
                gap_details.append({
                    "sku": sku,
                    "gap_count": len(gaps),
                    "max_gap_days": int(worst.days),
                })
        temporal_penalty = min(50, total_gaps * 2 + (max_gap_days // 7) * 3)
        dim_scores["temporal"] = max(0, 100 - temporal_penalty)
        if total_gaps > 0:
            issues.append(f"{total_gaps} temporal gaps detected across {len(gap_details)} SKUs (max gap: {max_gap_days} days).")
            recommendations.append("Fill temporal gaps with forward-fill or interpolation before modelling.")

        # ── 6. Outlier detection (IQR + Z-score) ─────────────────────────────
        outlier_details: List[Dict] = []
        total_outliers = 0
        for sku, grp in df.groupby("sku"):
            sales = grp["sales_qty"].dropna()
            if len(sales) < 4:
                continue
            q1, q3 = sales.quantile(0.25), sales.quantile(0.75)
            iqr = q3 - q1
            iqr_outliers = int(((sales < q1 - 1.5 * iqr) | (sales > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            mean, std = sales.mean(), sales.std()
            z_outliers = int((((sales - mean).abs() / std) > 3).sum()) if std > 0 else 0
            n = max(iqr_outliers, z_outliers)
            total_outliers += n
            if n > 0:
                outlier_details.append({
                    "sku": sku,
                    "iqr_outliers": iqr_outliers,
                    "z_outliers": z_outliers,
                    "pct_outliers": round(n / len(sales) * 100, 1),
                })
        outlier_penalty = min(40, total_outliers * 1.5)
        dim_scores["outliers"] = max(0, 100 - outlier_penalty)
        if total_outliers:
            issues.append(f"{total_outliers} demand outliers detected across {len(outlier_details)} SKUs.")
            recommendations.append("Cap or winsorise outliers at 3σ before feeding into the forecast model.")

        # ── 7. Distribution analysis ──────────────────────────────────────────
        sales = df["sales_qty"].dropna()
        skewness = float(sales.skew()) if len(sales) > 2 else 0.0
        kurtosis = float(sales.kurt()) if len(sales) > 2 else 0.0
        dist_score = 100.0
        if abs(skewness) > 2:
            dist_score -= 20
            issues.append(f"High sales_qty skewness ({skewness:.2f}) — distribution is non-normal.")
            recommendations.append("Consider log-transforming sales_qty for model stability.")
        dim_scores["distribution"] = dist_score

        # ── 8. Cross-column consistency ───────────────────────────────────────
        cross_score = 100.0
        if "unit_price" in df.columns and "stock_on_hand" in df.columns:
            corr = df[["sales_qty", "unit_price"]].dropna().corr().iloc[0, 1]
            if not np.isnan(corr) and corr < -0.7:
                cross_score -= 10
                issues.append(f"Strong negative price–sales correlation ({corr:.2f}) — check pricing data.")
        dim_scores["cross_column"] = cross_score

        # ── 9. Per-SKU health scoring ─────────────────────────────────────────
        sku_health: List[Dict] = []
        for sku, grp in df.groupby("sku"):
            s = grp["sales_qty"].dropna()
            sku_null_pct = float(grp.isna().mean().mean() * 100)
            sku_neg = int((s < 0).sum())
            sku_dup = int(grp.duplicated(subset=["date"]).sum())
            sku_cv = float(s.std() / s.mean() * 100) if s.mean() > 0 else 0.0
            sku_score = max(0, 100 - sku_null_pct * 2 - sku_neg * 5 - sku_dup * 3)
            grade = "A" if sku_score >= 90 else "B" if sku_score >= 75 else "C" if sku_score >= 55 else "D"
            sku_health.append({
                "sku": str(sku),
                "score": round(sku_score, 1),
                "grade": grade,
                "null_pct": round(sku_null_pct, 1),
                "negatives": sku_neg,
                "duplicates": sku_dup,
                "cv_pct": round(sku_cv, 1),
                "row_count": len(grp),
            })
        avg_sku_score = float(np.mean([s["score"] for s in sku_health])) if sku_health else 100.0
        dim_scores["sku_health"] = avg_sku_score

        # ── Weighted composite score ──────────────────────────────────────────
        quality_score = int(max(0, min(100, sum(
            dim_scores[dim] * w for dim, w in self._WEIGHTS.items()
        ))))

        data = {
            "quality_score":   quality_score,
            "dim_scores":      {k: round(v, 1) for k, v in dim_scores.items()},
            "null_pct":        null_pct,
            "duplicate_count": duplicate_count,
            "negative_sales":  negative_sales,
            "zero_sales":      zero_sales,
            "total_outliers":  total_outliers,
            "outlier_details": outlier_details,
            "total_gaps":      total_gaps,
            "max_gap_days":    max_gap_days,
            "gap_details":     gap_details,
            "skewness":        round(skewness, 3),
            "kurtosis":        round(kurtosis, 3),
            "sku_health":      sku_health,
            "issues":          issues or ["No major data quality issues detected."],
            "recommendations": recommendations or ["Dataset meets all quality thresholds — ready for forecasting."],
        }
        msg = f"Advanced quality scan: score {quality_score}/100 across {len(dim_scores)} dimensions."
        return AgentResult(self.name, "success", msg, data)


# ── Agent 3: Forecast ─────────────────────────────────────────────────────────
class ForecastAgent:
    """Reasoning stage — weighted moving-average baseline per SKU.

    Baseline model: 7-day linearly weighted moving average with IQR-bounded
    confidence intervals. Swap in a NIM-hosted time-series model or
    RAPIDS cuML Prophet for production-grade forecasting.
    """

    name = "Forecast Agent"

    def run(self, df: pd.DataFrame, horizon_days: int = 7) -> AgentResult:
        forecasts = []
        for sku, group in df.groupby("sku"):
            group = group.sort_values("date")
            last_date = group["date"].max()
            sales = group["sales_qty"].astype(float).values

            if len(sales) >= 7:
                recent = sales[-7:]
                weights = np.arange(1, len(recent) + 1)
                baseline = float(np.average(recent, weights=weights))
            else:
                baseline = float(np.mean(sales))

            volatility = float(np.std(sales[-min(len(sales), 14):])) if len(sales) > 1 else 0.0

            for day in range(1, horizon_days + 1):
                forecasts.append({
                    "date": (last_date + pd.Timedelta(days=day)).date().isoformat(),
                    "sku": sku,
                    "forecast_qty": round(max(0.0, baseline), 2),
                    "lower_bound": round(max(0.0, baseline - volatility), 2),
                    "upper_bound": round(max(0.0, baseline + volatility), 2),
                })

        forecast_df = pd.DataFrame(forecasts)
        return AgentResult(
            self.name, "success",
            f"Generated {horizon_days}-day demand forecast for {df['sku'].nunique()} SKUs.",
            {"forecast_df": forecast_df},
        )


# ── Agent 4: Inventory Advisor ────────────────────────────────────────────────
class InventoryAdvisorAgent:
    """Advisory stage — translates forecasts into actionable inventory decisions.

    Computes safety stock, reorder point, suggested order quantity, days of cover,
    and risk classification (Stockout Risk / Overstock Risk / Healthy) per SKU.
    """

    name = "Inventory Advisor Agent"

    def run(self, original_df: pd.DataFrame, forecast_df: pd.DataFrame) -> AgentResult:
        recommendations = []
        for sku, fgroup in forecast_df.groupby("sku"):
            hist = original_df[original_df["sku"] == sku].sort_values("date")
            avg_daily = float(fgroup["forecast_qty"].mean())

            lead_time = (
                float(hist["lead_time_days"].dropna().iloc[-1])
                if "lead_time_days" in hist and hist["lead_time_days"].notna().any()
                else 7.0
            )
            stock = (
                float(hist["stock_on_hand"].dropna().iloc[-1])
                if "stock_on_hand" in hist and hist["stock_on_hand"].notna().any()
                else 0.0
            )

            safety_stock = round(avg_daily * 2, 2)
            reorder_point = round(avg_daily * lead_time + safety_stock, 2)
            suggested_order = round(max(0.0, reorder_point - stock), 2)
            days_of_cover = round(stock / avg_daily, 1) if avg_daily else 999

            risk = (
                "Stockout Risk" if stock < reorder_point
                else "Overstock Risk" if days_of_cover > 30
                else "Healthy"
            )

            recommendations.append({
                "sku": sku,
                "avg_daily_forecast": round(avg_daily, 2),
                "stock_on_hand": round(stock, 2),
                "lead_time_days": round(lead_time, 1),
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "suggested_order_qty": suggested_order,
                "days_of_cover": days_of_cover,
                "risk_status": risk,
            })

        rec_df = pd.DataFrame(recommendations)
        return AgentResult(self.name, "success", "Inventory recommendations generated.", {"recommendations_df": rec_df})


# ── Agent 5: Executive Summary (real Agno + NIM) ─────────────────────────────
class ExecutiveSummaryAgent:
    """Report generation stage — backed by a real agno.agent.Agent on NVIDIA NIM.

    Uses agno's OpenAILike model wrapper to call meta/llama-3.1-70b-instruct
    via the NVIDIA NIM OpenAI-compatible endpoint. Falls back to a deterministic
    local summary when NVIDIA_API_KEY is not set.

    This mirrors the 'response generation' node in the NVIDIA RAG Blueprint:
    structured context is assembled from upstream agents and passed to the LLM
    for natural-language synthesis.
    """

    name = "Executive Summary Agent"

    def __init__(self) -> None:
        self._agno_agent: Optional[AgnoAgent] = _build_nim_agno_agent(
            name=self.name,
            description=(
                "Senior supply-chain planning advisor. Synthesises demand forecast results "
                "and inventory risk signals into a concise executive summary for business users."
            ),
        )
        # Fallback NIM client (direct OpenAI-compatible call) used when agno is unavailable.
        self._nim_client = NvidiaNIMClient()

    def run(
        self,
        profile: Dict[str, Any],
        quality: Dict[str, Any],
        recommendations_df: pd.DataFrame,
    ) -> AgentResult:
        stockout = int((recommendations_df["risk_status"] == "Stockout Risk").sum()) if not recommendations_df.empty else 0
        overstock = int((recommendations_df["risk_status"] == "Overstock Risk").sum()) if not recommendations_df.empty else 0
        healthy = int((recommendations_df["risk_status"] == "Healthy").sum()) if not recommendations_df.empty else 0

        system_prompt = (
            "You are a senior supply-chain planning advisor. Summarise demand forecast results "
            "and inventory risk clearly for business users. Be concise, practical, and specific."
        )
        user_prompt = f"""Create an executive summary for this demand forecasting workflow result.

Dataset profile:
{profile}

Data quality:
{quality}

Inventory recommendations:
{recommendations_df.to_dict(orient='records')}

Include:
1. Overall forecast readiness
2. Data quality observations
3. Stockout and overstock risks with SKU counts
4. Recommended next actions for the supply planner
5. One sentence on how NVIDIA NIM and RAPIDS/cuDF extend this pipeline to production scale
"""

        # Path 1: real agno.agent.Agent → NVIDIA NIM
        if self._agno_agent is not None:
            try:
                response = self._agno_agent.run(user_prompt)
                content = response.content if hasattr(response, "content") else str(response)
                if content and content.strip():
                    nim_model = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-70b-instruct")
                    return AgentResult(
                        self.name, "success",
                        f"Summary generated via agno.agent.Agent → NVIDIA NIM ({nim_model})",
                        {
                            "summary": content,
                            "llm_provider": "NVIDIA NIM (via Agno)",
                            "model": nim_model,
                            "agno_used": True,
                        },
                    )
            except Exception as exc:  # pragma: no cover
                pass  # fall through to direct NIM client

        # Path 2: direct NIM client (openai package, no agno)
        nim_summary = self._nim_client.generate(system_prompt, user_prompt)
        if nim_summary:
            return AgentResult(
                self.name, "success",
                f"Summary generated via NVIDIA NIM ({self._nim_client.model})",
                {
                    "summary": nim_summary,
                    "llm_provider": "NVIDIA NIM (direct)",
                    "model": self._nim_client.model,
                    "agno_used": False,
                },
            )

        # Path 3: deterministic local fallback
        fallback = self._local_summary(profile, quality, stockout, overstock, healthy, recommendations_df)
        return AgentResult(
            self.name, "success",
            "Summary generated locally (set NVIDIA_API_KEY to enable NIM).",
            {
                "summary": fallback,
                "llm_provider": "Local fallback",
                "model": None,
                "agno_used": False,
                "nim_error": self._nim_client.last_error,
            },
        )

    @staticmethod
    def _local_summary(
        profile: Dict[str, Any],
        quality: Dict[str, Any],
        stockout: int,
        overstock: int,
        healthy: int,
        recommendations_df: Optional[pd.DataFrame] = None,
    ) -> str:
        rows       = profile.get("rows", 0)
        sku_count  = profile.get("sku_count", 0)
        date_min   = profile.get("date_min", "—")
        date_max   = profile.get("date_max", "—")
        q_score    = quality.get("quality_score", 0)
        dim_scores = quality.get("dim_scores", {})
        issues     = quality.get("issues", [])
        recs_q     = quality.get("recommendations", [])
        total_sku  = stockout + overstock + healthy
        readiness  = "✅ Ready" if q_score >= 80 else "⚠️ Needs Attention" if q_score >= 55 else "🚨 Poor Quality"

        # Top at-risk SKUs
        top_stockout, top_overstock = [], []
        if recommendations_df is not None and not recommendations_df.empty:
            so = recommendations_df[recommendations_df["risk_status"] == "Stockout Risk"]
            ov = recommendations_df[recommendations_df["risk_status"] == "Overstock Risk"]
            if not so.empty:
                top_stockout = so.nsmallest(5, "days_of_cover")[["sku", "days_of_cover", "suggested_order_qty"]].to_dict("records")
            if not ov.empty:
                top_overstock = ov.nlargest(5, "days_of_cover")[["sku", "days_of_cover", "stock_on_hand"]].to_dict("records")

        lines = [
            "# 📊 Executive Demand Forecast Report",
            "",
            f"**Generated by:** Agentic Demand Forecasting Pipeline (Local Analysis)  ",
            f"**Dataset:** {rows:,} transactions · {sku_count} SKUs · {date_min} → {date_max}",
            "",
            "---",
            "",
            "## 1 · Forecast Readiness",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Overall Readiness | {readiness} |",
            f"| Data Quality Score | **{q_score}/100** |",
            f"| Total SKUs Analysed | {total_sku} |",
            f"| Stockout Risk SKUs | 🔴 {stockout} |",
            f"| Overstock Risk SKUs | 🟡 {overstock} |",
            f"| Healthy SKUs | 🟢 {healthy} |",
            "",
        ]

        # Quality dimension breakdown
        if dim_scores:
            lines += [
                "## 2 · Data Quality Breakdown",
                "",
                "| Dimension | Score | Status |",
                "|-----------|-------|--------|",
            ]
            for dim, score in dim_scores.items():
                status = "✅ Good" if score >= 80 else "⚠️ Fair" if score >= 55 else "🚨 Poor"
                lines.append(f"| {dim.replace('_', ' ').title()} | {score:.0f}/100 | {status} |")
            lines.append("")

        # Issues
        if issues and issues != ["No major data quality issues detected."]:
            lines += ["## 3 · Quality Issues Detected", ""]
            for iss in issues[:8]:
                lines.append(f"- ⚠️ {iss}")
            lines.append("")

        # Top stockout SKUs
        if top_stockout:
            lines += [
                "## 4 · Top Stockout-Risk SKUs (Urgent Action Required)",
                "",
                "| SKU | Days of Cover | Suggested Order Qty |",
                "|-----|--------------|---------------------|",
            ]
            for r in top_stockout:
                lines.append(f"| {r['sku']} | {r['days_of_cover']} days | {r['suggested_order_qty']:,} units |")
            lines.append("")

        # Top overstock SKUs
        if top_overstock:
            lines += [
                "## 5 · Top Overstock SKUs (Review Required)",
                "",
                "| SKU | Days of Cover | Stock on Hand |",
                "|-----|--------------|---------------|",
            ]
            for r in top_overstock:
                lines.append(f"| {r['sku']} | {r['days_of_cover']} days | {r['stock_on_hand']:,} units |")
            lines.append("")

        # Recommended actions
        actions = []
        if stockout > 0:
            actions.append(f"🔴 **Immediate:** Expedite replenishment for {stockout} stockout-risk SKUs — prioritise by lowest days-of-cover.")
        if overstock > 0:
            actions.append(f"🟡 **Review:** Halt or reduce POs for {overstock} overstock SKUs to free working capital.")
        if q_score < 80:
            actions.append("📋 **Data:** Resolve data quality issues before next forecasting cycle.")
        for r in recs_q[:3]:
            actions.append(f"📌 {r}")
        actions.append("🚀 **Scale:** Deploy NVIDIA NIM for LLM-powered forecasting and RAPIDS cuDF for GPU-accelerated data processing at production scale.")

        lines += ["## 6 · Recommended Next Actions", ""]
        for i, a in enumerate(actions, 1):
            lines.append(f"{i}. {a}")

        lines += [
            "",
            "---",
            "*Report generated by the Agentic Demand Forecasting Pipeline · Set `NVIDIA_API_KEY` to enable LLM-powered narrative via NVIDIA NIM.*",
        ]
        return "\n".join(lines)



# ── Pipeline orchestrator ─────────────────────────────────────────────────────
def run_agentic_pipeline(
    uploaded_file: Any,
    horizon_days: int = 7,
) -> Tuple[Dict[str, AgentResult], Dict[str, Any]]:
    """Run the full five-agent pipeline and return results + artifact bundle."""
    ingestion = DataIngestionAgent().run(uploaded_file)
    df = ingestion.data["df"]

    quality = DataQualityAgent().run(df)
    forecast = ForecastAgent().run(df, horizon_days=horizon_days)
    inventory = InventoryAdvisorAgent().run(df, forecast.data["forecast_df"])
    summary = ExecutiveSummaryAgent().run(
        ingestion.data["profile"],
        quality.data,
        inventory.data["recommendations_df"],
    )

    results = {
        "ingestion": ingestion,
        "quality": quality,
        "forecast": forecast,
        "inventory": inventory,
        "summary": summary,
    }
    artifacts = {
        "df": df,
        "profile": ingestion.data["profile"],
        "quality": quality.data,
        "forecast_df": forecast.data["forecast_df"],
        "recommendations_df": inventory.data["recommendations_df"],
        "summary": summary.data["summary"],
        "llm_provider": summary.data.get("llm_provider"),
        "model": summary.data.get("model"),
        "agno_used": summary.data.get("agno_used", False),
        "nim_error": summary.data.get("nim_error"),
    }
    return results, artifacts
