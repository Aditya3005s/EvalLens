# EvalLens — RAG Evaluation & Hallucination Detection Platform

EvalLens is a modular Retrieval-Augmented Generation (RAG) evaluation, failure-diagnostics, and configuration-benchmarking platform built with **Streamlit, Qdrant, Sentence-Transformers, Google Gemini, and RAGAS**.

Instead of treating a RAG pipeline as a black box, EvalLens decouples **retrieval latency** from **LLM generation latency**, automates **synthetic Q&A dataset generation**, scores responses across **5 RAGAS metrics**, decomposes answers into **atomic claims** to pinpoint unsupported hallucinations, and runs **isolated A/B benchmarks** across chunk sizes, Top-K settings, and embedding models.

---

## System Architecture

```mermaid
flowchart TD
    UI["Streamlit Multi-Page UI (app.py)<br/>Dashboard | Doc Manager | RAG Playground | Evaluation Lab | Perf Analysis"]

    UI --> DP["Document Processor<br/>(PyMuPDF)"]
    UI --> VS["Vector Store<br/>(Qdrant)"]
    UI --> RP["RAG Pipeline<br/>(Gemini)"]
    UI --> RE["RAGAS & Claim Audit<br/>(Pydantic)"]
    UI --> AB["Config A/B Benchmark<br/>(Temp Collections)"]

    DP --> CORE["all-MiniLM-L6-v2 (384-D) + Google Gemini API (GenAI SDK)"]
    VS --> CORE
    RP --> CORE
    RE --> CORE
    AB --> CORE
```

---

## Key Capabilities

1. **Deterministic Document Ingestion (`utils/document_processor.py`, `utils/vector_store.py`)**
   * Extracts page-level text from PDFs (via PyMuPDF) and TXT files with sentence-aware overlapping chunking.
   * Uses deterministic `uuid5` point IDs (`source + page + chunk_id`) in local persistent Qdrant storage so re-indexing updates existing vectors cleanly without creating duplicates.
2. **Grounded RAG Pipeline with Fallback (`utils/llm_generator.py`, `utils/rag_pipeline.py`)**
   * Enforces strict context-only answering with `[filename, Page N]` citations and automatic 3-tier Gemini model fallback on `429`/`503` errors.
   * Measures `retrieval_latency`, `llm_latency`, and `total_latency` independently per query.
3. **Synthetic Test Dataset Generation (`evaluation/dataset_generator.py`)**
   * Samples substantial document chunks and uses Gemini structured outputs (`response_schema=QAPair`) to generate grounded `(question, reference_answer)` pairs editable directly in the UI.
4. **5-Metric RAGAS Evaluation & Atomic Hallucination Inspector (`evaluation/ragas_evaluator.py`, `evaluation/hallucination_detector.py`)**
   * Evaluates **Faithfulness, Answer Relevance, Context Precision, Context Recall, and Answer Correctness**.
   * Flags failure modes automatically (`Hallucination Risk`, `Retrieval Miss`, `Noisy Retrieval`, `Low Correctness`) and decomposes answers into individual factual claims verified against retrieved evidence chunks.
5. **Isolated Configuration A/B Benchmarking (`evaluation/benchmark.py`)**
   * Spins up temporary Qdrant collections per configuration, indexes and evaluates identical test sets across different chunk sizes, Top-K values, and embedding models, and cleans up temporary collections automatically.

---

## Empirical Benchmark Findings

Testing EvalLens on technical course notes (`NIC_Unit_1_Exam_Notes.pdf`) demonstrated the measurable tradeoff between retrieval breadth and response latency:

| Configuration | Avg Total Latency | Faithfulness | Answer Relevance | Context Precision | Context Recall | Answer Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fast & Compact** (`chunk=350`, `K=2`, `MiniLM`) | `4.107s` | `1.000` | `0.671` | `1.000` | `1.000` | `0.488` |
| **High-Context Recall** (`chunk=800`, `K=5`, `MiniLM`) | `12.586s` | `1.000` | `0.651` | `0.878` | `1.000` | `0.880` |

*Larger chunks (`800` chars) and higher `Top-K` (`5`) preserved multi-sentence definitions needed for complete answers (+80% Answer Correctness), while introducing minor context noise (`Context Precision` `1.000` -> `0.878`) and higher token-processing latency.*

---

## Project Structure

```text
EvalLens/
├── app.py                              # Multi-page Streamlit dashboard & UI orchestration
├── utils/
│   ├── document_processor.py           # PDF/TXT extraction & overlapping text chunker
│   ├── embeddings.py                   # Batched Sentence-Transformers vector encoder
│   ├── vector_store.py                 # Persistent Qdrant client & deterministic uuid5 upsert
│   ├── llm_generator.py                # Grounded Gemini prompt builder & 3-tier retry/fallback
│   └── rag_pipeline.py                 # End-to-end ingestion & query pipeline with latency telemetry
├── evaluation/
│   ├── dataset_generator.py            # Pydantic-enforced synthetic Q&A dataset generator
│   ├── ragas_evaluator.py              # RAGAS 0.4+ 5-metric evaluation runner
│   ├── hallucination_detector.py       # Threshold failure diagnoser & atomic claim verifier
│   └── benchmark.py                    # Isolated multi-configuration A/B benchmarking engine
├── data/                               # Uploaded source documents (gitignored)
├── qdrant_db/                          # Local Qdrant vector storage (gitignored)
├── .env                                # GEMINI_API_KEY configuration (gitignored)
└── pyproject.toml                      # uv / Python dependency manifest
```

---

## Setup & Quickstart

1. **Clone the repository and install dependencies (`uv`):**
   ```bash
   git clone <your-repo-url>
   cd EvalLens
   uv sync
   ```
2. **Configure your Gemini API key:**
   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
3. **Launch the Streamlit app:**
   ```bash
   uv run streamlit run app.py
   ```