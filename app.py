import os
import pandas as pd
import streamlit as st

from utils.embeddings import load_embedding_model
from utils.vector_store import get_qdrant_client, DEFAULT_COLLECTION_NAME
from utils.rag_pipeline import ingest_document, ask_rag
from evaluation.dataset_generator import generate_eval_dataset
from evaluation.ragas_evaluator import evaluate_dataset
from evaluation.hallucination_detector import diagnose_failure, analyze_answer_claims
from evaluation.benchmark import run_configuration_benchmark

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

METRIC_SPECS = [
    ("Faithfulness", "faithfulness"),
    ("Answer Relevance", "answer_relevance"),
    ("Context Precision", "context_precision"),
    ("Context Recall", "context_recall"),
    ("Answer Correctness", "answer_correctness"),
]

BENCHMARK_PRESETS = {
    "Fast & Compact (Chunk=350, Top-K=2, MiniLM)": {
        "name": "Fast & Compact (350 / K=2)",
        "chunk_size": 350,
        "chunk_overlap": 70,
        "top_k": 2,
        "embed_model": "all-MiniLM-L6-v2",
    },
    "Balanced Default (Chunk=500, Top-K=3, MiniLM)": {
        "name": "Balanced Default (500 / K=3)",
        "chunk_size": 500,
        "chunk_overlap": 100,
        "top_k": 3,
        "embed_model": "all-MiniLM-L6-v2",
    },
    "High-Context Recall (Chunk=800, Top-K=5, MiniLM)": {
        "name": "High-Context Recall (800 / K=5)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "top_k": 5,
        "embed_model": "all-MiniLM-L6-v2",
    },
    "BGE-Small Embedding (Chunk=500, Top-K=3, BAAI/bge-small-en-v1.5)": {
        "name": "BGE-Small (500 / K=3)",
        "chunk_size": 500,
        "chunk_overlap": 100,
        "top_k": 3,
        "embed_model": "BAAI/bge-small-en-v1.5",
    },
}


# Block 1: Cache heavy AI resources once across all Streamlit reruns
@st.cache_resource
def get_resources():
    return load_embedding_model(), get_qdrant_client()


embedding_model, qdrant_client = get_resources()

# Block 2: Initialize persistent session state defaults in one loop
for key, default in [("eval_df", None), ("eval_results", None), ("eval_history", []), ("messages", []), ("bench_df", None)]:
    st.session_state.setdefault(key, default)


# Block 3: Reusable UI helpers to eliminate duplicated metric-card and evidence rendering
def render_metric_cards(res_df: pd.DataFrame, decimals: int = 3) -> None:
    for col, (label, key) in zip(st.columns(5), METRIC_SPECS):
        val = res_df[key].dropna().mean()
        col.metric(label, f"{val:.{decimals}f}" if pd.notna(val) else "N/A")


def render_evidence_expander(chunks: list[dict], meta: dict) -> None:
    st.caption(
        f"Latency — Retrieval: {meta['retrieval_latency']}s | "
        f"LLM: {meta['llm_latency']}s | Total: {meta['total_latency']}s"
    )
    with st.expander("View Retrieved Chunks (Evidence)"):
        for i, ch in enumerate(chunks, start=1):
            st.markdown(f"**Chunk {i}** — `{ch['source']}` (Page {ch['page']}) | Similarity: `{ch['score']}`")
            st.write(ch["text"])
            st.divider()


# Block 4: App header & sidebar navigation
st.title("EvalLens")
st.write("RAG Evaluation & Hallucination Detection Platform")

st.sidebar.title("Navigation")
selected_page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Document Management", "RAG Playground", "Evaluation Lab", "Performance Analysis"],
)
st.header(selected_page)

# Page 1: Dashboard
if selected_page == "Dashboard":
    st.write("Welcome to EvalLens!")
    total_chunks = qdrant_client.count(DEFAULT_COLLECTION_NAME).count if qdrant_client.collection_exists(DEFAULT_COLLECTION_NAME) else 0

    c1, c2, c3 = st.columns(3)
    c1.metric("Uploaded Documents", len(os.listdir(DATA_DIR)))
    c2.metric("Indexed Chunks in Qdrant", total_chunks)
    c3.metric("Evaluation Runs", len(st.session_state.eval_history))

    if st.session_state.eval_results:
        st.subheader("Latest Evaluation Summary")
        render_metric_cards(pd.DataFrame(st.session_state.eval_results), decimals=2)

# Page 2: Document Management
elif selected_page == "Document Management":
    st.write("Upload, parse, chunk, and index your documents into Qdrant.")

    if uploaded := st.file_uploader("Upload PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True):
        for file in uploaded:
            with open(os.path.join(DATA_DIR, file.name), "wb") as f:
                f.write(file.getbuffer())
        st.success(f"Saved {len(uploaded)} file(s) to `{DATA_DIR}/`.")

    st.subheader("Stored Documents")
    if stored_files := os.listdir(DATA_DIR):
        for filename in stored_files:
            file_path = os.path.join(DATA_DIR, filename)
            c1, c2 = st.columns([3, 1])
            c1.write(f"• **{filename}** ({round(os.path.getsize(file_path) / 1024, 2)} KB)")

            if c2.button("Index into Qdrant", key=f"index_{filename}"):
                with st.spinner(f"Chunking & embedding {filename}..."):
                    stats = ingest_document(file_path, embedding_model, qdrant_client)
                st.success(
                    f"Indexed **{filename}**: {stats['pages_extracted']} pages → "
                    f"{stats['chunks_stored']} chunks in {stats['ingestion_time']}s"
                )
    else:
        st.info("No documents uploaded yet.")

# Page 3: RAG Playground
elif selected_page == "RAG Playground":
    st.write("Chat with your uploaded documents using the EvalLens RAG pipeline.")
    top_k = st.sidebar.slider("Top-K Chunks to Retrieve", 1, 8, 3)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                render_evidence_expander(msg["meta"]["retrieved_chunks"], msg["meta"])

    if user_prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.write(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving context and generating grounded answer..."):
                rag_res = ask_rag(user_prompt, embedding_model, qdrant_client, top_k=top_k)
            st.write(rag_res["answer"])
            render_evidence_expander(rag_res["retrieved_chunks"], rag_res)

        st.session_state.messages.append({
            "role": "assistant",
            "content": rag_res["answer"],
            "meta": {k: rag_res[k] for k in ("retrieved_chunks", "retrieval_latency", "llm_latency", "total_latency")},
        })

# Page 4: Evaluation Lab
elif selected_page == "Evaluation Lab":
    st.write("Generate synthetic test questions, run RAGAS metrics, and inspect hallucinations.")

    if not (stored_files := os.listdir(DATA_DIR)):
        st.warning("Please upload and index at least one document in Document Management first.")
    else:
        st.subheader("1. Generate Evaluation Dataset")
        c1, c2 = st.columns([2, 1])
        num_questions = c1.number_input("Number of questions to generate", 1, 20, 3)

        if c2.button("Generate Dataset"):
            with st.spinner(f"Generating {num_questions} evaluation Q&A pairs with Gemini..."):
                dataset = generate_eval_dataset([os.path.join(DATA_DIR, f) for f in stored_files], int(num_questions))
            if dataset:
                st.session_state.eval_df = pd.DataFrame(dataset)
                st.session_state.eval_results = None
                st.success(f"Generated {len(dataset)} Q&A pairs!")
            else:
                st.error("Could not generate questions. Ensure your documents contain readable text.")

        if st.session_state.eval_df is not None:
            st.subheader("2. Review & Edit Test Cases")
            st.caption("Double-click any cell to edit text, or add/delete rows before evaluating.")
            st.session_state.eval_df = st.data_editor(
                st.session_state.eval_df[["question", "reference_answer", "source", "page"]],
                num_rows="dynamic",
                use_container_width=True,
                key="eval_dataset_editor",
            )

            st.subheader("3. Run RAGAS Evaluation")
            eval_top_k = st.slider("Top-K Retrieval for Evaluation", 1, 8, 3)

            if st.button("Run RAGAS Evaluation", type="primary"):
                eval_rows = st.session_state.eval_df.to_dict(orient="records")
                bar = st.progress(0.0, text="Evaluating RAG responses with RAGAS...")
                results = evaluate_dataset(
                    eval_rows,
                    embedding_model,
                    qdrant_client,
                    top_k=eval_top_k,
                    progress_callback=lambda p: bar.progress(p, text=f"Evaluated {int(p * len(eval_rows))}/{len(eval_rows)} questions..."),
                )
                bar.empty()
                st.session_state.eval_results = results

                if results:
                    df_run = pd.DataFrame(results)
                    st.session_state.eval_history.append({
                        "run_id": len(st.session_state.eval_history) + 1,
                        "top_k": eval_top_k,
                        "num_questions": len(results),
                        **{k: round(df_run[k].dropna().mean(), 3) for _, k in METRIC_SPECS},
                        "avg_retrieval_latency": round(df_run["retrieval_latency"].mean(), 3),
                        "avg_llm_latency": round(df_run["llm_latency"].mean(), 3),
                        "avg_total_latency": round(df_run["total_latency"].mean(), 3),
                    })

        if st.session_state.eval_results:
            st.divider()
            st.subheader("4. Evaluation Scores & Hallucination Detection")
            res_df = pd.DataFrame(st.session_state.eval_results)
            render_metric_cards(res_df, decimals=3)

            cols = ["question", "faithfulness", "answer_relevance", "context_precision", "context_recall", "answer_correctness", "total_latency"]
            st.dataframe(res_df[cols], use_container_width=True)

            st.subheader("5. Hallucination & Evidence Inspector")
            for idx, item in enumerate(st.session_state.eval_results):
                flags = diagnose_failure(item, threshold=0.8)
                has_err = bool(item.get("error"))
                unscored = item.get("faithfulness") is None and item.get("answer_relevance") is None
                badge = (
                    "API ERROR (Skipped Scoring)" if has_err
                    else "UNSCORED (Judge Rate-Limited — Check Terminal)" if unscored
                    else f"FLAGGED: {', '.join(flags)}" if flags
                    else "PASSED (Faithful & Grounded)"
                )

                with st.expander(f"Q{idx + 1}: {item['question']}  —  [{badge}]", expanded=bool(flags or has_err or unscored)):
                    c1, c2 = st.columns(2)
                    c1.markdown("**Generated Answer (RAG):**")
                    c1.write(item["generated_answer"])
                    c2.markdown("**Reference Answer (Ground Truth):**")
                    c2.write(item["reference_answer"] or "_No reference provided_")

                    st.markdown("**Retrieved Evidence Chunks:**")
                    for c_idx, ch in enumerate(item["retrieved_chunks"], start=1):
                        st.caption(f"Chunk {c_idx} | {ch['source']} (Page {ch['page']}) | Score: {ch['score']}")
                        st.text(ch["text"])

                    if st.button("Verify Claims Against Evidence", key=f"verify_claims_{idx}"):
                        with st.spinner("Auditing every factual claim in the answer..."):
                            claims = analyze_answer_claims(item["generated_answer"], item["retrieved_chunks"])
                        if claims:
                            for cl in claims:
                                fn = st.success if cl["supported"] else st.error
                                prefix = "SUPPORTED" if cl["supported"] else "UNSUPPORTED CLAIM (HALLUCINATION)"
                                fn(f"{prefix}: {cl['claim']} — ({cl['evidence_or_reason']})")
                        else:
                            st.warning("Could not extract individual claims from this response.")

# Page 5: Performance Analysis
elif selected_page == "Performance Analysis":
    st.write("Benchmark retrieval quality, RAGAS scores, and latency across RAG configurations.")

    # Block 1: Historical Evaluation Lab Runs
    if st.session_state.eval_history:
        st.subheader("1. Evaluation Lab Run History")
        hist_df = pd.DataFrame(st.session_state.eval_history)
        st.dataframe(hist_df, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.markdown("**Latency Breakdown by Run (Seconds)**")
        c1.bar_chart(hist_df.set_index("run_id")[["avg_retrieval_latency", "avg_llm_latency"]])

        c2.markdown("**RAG Quality Scores by Run**")
        c2.bar_chart(hist_df.set_index("run_id")[["faithfulness", "context_recall", "answer_correctness"]])
    else:
        st.info("Run at least one evaluation in the Evaluation Lab to populate historical run charts.")

    st.divider()

    # Block 2: Multi-Configuration A/B Benchmark
    st.subheader("2. Compare RAG Configurations (Quality vs. Latency)")
    if not (stored_files := os.listdir(DATA_DIR)) or st.session_state.eval_df is None or st.session_state.eval_df.empty:
        st.warning("Generate an evaluation dataset in the Evaluation Lab first to run configuration benchmarks.")
    else:
        selected = st.multiselect(
            "Select 2 or more configurations to compare:",
            options=list(BENCHMARK_PRESETS.keys()),
            default=[
                "Fast & Compact (Chunk=350, Top-K=2, MiniLM)",
                "High-Context Recall (Chunk=800, Top-K=5, MiniLM)",
            ],
        )

        if st.button("Run Configuration Benchmark", type="primary", disabled=not selected):
            file_paths = [os.path.join(DATA_DIR, f) for f in stored_files]
            eval_rows = st.session_state.eval_df.to_dict(orient="records")
            chosen = [BENCHMARK_PRESETS[k] for k in selected]

            bar = st.progress(0.0, text="Running multi-configuration benchmark...")
            st.session_state.bench_df = run_configuration_benchmark(
                file_paths,
                eval_rows,
                qdrant_client,
                chosen,
                progress_callback=lambda p: bar.progress(p, text=f"Completed {int(p * len(chosen))}/{len(chosen)} configurations..."),
            )
            bar.empty()

        # Block 3: Render Comparison Table & Side-by-Side Tradeoff Charts
        if st.session_state.bench_df is not None:
            bdf = st.session_state.bench_df
            st.dataframe(bdf, use_container_width=True)

            c1, c2 = st.columns(2)
            c1.markdown("**Latency Comparison (Seconds)**")
            c1.bar_chart(bdf.set_index("Configuration")[["Avg Retrieval (s)", "Avg LLM (s)", "Avg Total Latency (s)"]])

            c2.markdown("**Quality Metrics Comparison**")
            c2.bar_chart(bdf.set_index("Configuration")[["Faithfulness", "Context Precision", "Context Recall", "Answer Correctness"]])