# Agentic Demand Forecasting & Inventory Advisor

A multi-agent supply-chain intelligence application built on **NVIDIA NIM** and **Agno**, submitted as Assignment 1 for the NVIDIA Senior Developer Relations Manager — India Sovereign AI role.

---

## NVIDIA Blueprint Reference

This application adapts the **NVIDIA RAG Blueprint** from [build.nvidia.com](https://build.nvidia.com/nvidia/build-a-rag-pipeline).

The RAG Blueprint defines a canonical pipeline pattern:

```
Ingest → Quality Gate → Retrieval/Reasoning → Advisory → Report Generation
```

This project maps that pattern directly to a supply-chain forecasting domain:

| RAG Blueprint Stage | This Application |
|---|---|
| Document Ingestion | Data Ingestion Agent (CSV/Excel → normalised DataFrame) |
| Retrieval Quality Filter | Data Quality Agent (nulls, duplicates, outlier detection) |
| Reasoning / Retrieval | Forecast Agent (weighted moving average baseline per SKU) |
| Advisory / Synthesis | Inventory Advisor Agent (safety stock, reorder point, risk classification) |
| Response Generation | Executive Summary Agent (agno.agent.Agent → NVIDIA NIM LLM) |

---

## NVIDIA Skills Used

Two skills from [github.com/NVIDIA/skills](https://github.com/NVIDIA/skills) informed the architecture and production extension path:

**[`rag-blueprint`](https://github.com/NVIDIA/skills/tree/main/skills/rag-blueprint)**
Pipeline decomposition pattern — discrete agent stages with structured handoffs, mirroring the RAG Blueprint's ingestion → reasoning → report architecture.

**[`accelerated-computing-cudf`](https://github.com/NVIDIA/skills/tree/main/skills/accelerated-computing-cudf)**
Production scale-out guidance — the ingestion and preprocessing stages use pandas today. The cuDF skill provides the drop-in migration path (`import cudf as pd`) to GPU-accelerated DataFrames via RAPIDS for citizen-scale data volumes (millions of rows).

---

## Architecture

```
CSV / Excel upload
        ↓
DataIngestionAgent      — schema validation, type normalisation, dataset profile
        ↓
DataQualityAgent        — null %, duplicates, negative values, IQR outlier detection
        ↓
ForecastAgent           — 7-day weighted moving average per SKU with confidence bounds
        ↓
InventoryAdvisorAgent   — safety stock, reorder point, days of cover, risk status
        ↓
ExecutiveSummaryAgent   — agno.agent.Agent → NVIDIA NIM (llama-3.1-70b-instruct)
                          falls back to deterministic local summary if key absent
```

### Why Agno

Agno provides a clean `Agent` abstraction with pluggable model backends. `ExecutiveSummaryAgent` is a real `agno.agent.Agent` instance using `OpenAILike` to call NVIDIA NIM's OpenAI-compatible endpoint. This means swapping the underlying NIM model (e.g., to a fine-tuned Nemotron or a sovereign Indian AI model) requires a one-line change to `NVIDIA_MODEL`.

---

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Upload `sample_data/sample_sales.csv` to run an end-to-end demo without any API key.

---

## NVIDIA NIM Setup

**Option 1 — Streamlit sidebar:** enter your NVIDIA API key at runtime.

**Option 2 — environment variables:**

```bash
export NVIDIA_API_KEY="nvapi-your-key-here"
export NVIDIA_BASE_URL="https://integrate.api.nvidia.com/v1"
export NVIDIA_MODEL="meta/llama-3.1-70b-instruct"
streamlit run app/streamlit_app.py
```

PowerShell:

```powershell
$env:NVIDIA_API_KEY = "nvapi-your-key-here"
$env:NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
$env:NVIDIA_MODEL = "meta/llama-3.1-70b-instruct"
streamlit run app/streamlit_app.py
```

When `NVIDIA_API_KEY` is set, `ExecutiveSummaryAgent` runs as a real `agno.agent.Agent` calling NIM. When absent, the app uses a deterministic local summary — all other agents run locally in both cases.

---

## Input Schema

**Required columns:** `date`, `sku`, `sales_qty`

**Optional columns:** `stock_on_hand`, `lead_time_days`, `unit_price`, `location`

---

## Production Extension Path

| Current (Demo) | Production |
|---|---|
| `pandas` DataFrame ingestion | `cudf.read_csv` via RAPIDS (cuDF skill) for GPU-accelerated ETL |
| Weighted moving average forecast | NIM-hosted time-series model or RAPIDS cuML Prophet |
| Single-process pipeline | NVIDIA NIM microservices — horizontally scalable inference |
| Streamlit UI | REST API + enterprise frontend |
| Local agno agent | Agno multi-agent team with memory and tool-calling |

---

## Relevant Files

```
app/
  agents.py           — five agent classes + pipeline orchestrator
  nim_client.py       — NVIDIA NIM OpenAI-compatible client with fallback
  streamlit_app.py    — Streamlit UI
sample_data/
  sample_sales.csv    — demo dataset (8 SKUs, 90 days)
requirements.txt
.env.example
```
