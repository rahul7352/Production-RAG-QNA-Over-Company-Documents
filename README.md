# Permission-Aware RAG over Company Documents

Question-answering system over internal company documents (`PDF`, `DOCX`, `MD`, `TXT`) with role-based access control enforced **inside retrieval**, hybrid semantic + BM25 search, mandatory sentence-level citations, structured tracing, and an automated CI evaluation gate.

```text
docs (PDF/DOCX/MD) -> loader -> structure-aware chunker -> embeddings -> ChromaDB (+ role flags)
                                                      \-> BM25 per role (allowed chunks only)
question + role -> access filter -> semantic + BM25 -> RRF fusion (+ optional rerank) -> top K=5
                -> prompt (allowed chunks only) -> cited answer or refusal -> trace + trace_id
```

## Quick Start

```bash
pip install -r requirements-dev.txt                      # add requirements-notebook.txt for notebooks
python rag_pipeline.py ingest --docs data/docs --index index
python qa_engine.py "What is the daily meal limit when travelling?" --role employee --trace
python qa_engine.py "What was Q3 revenue?" --role intern        # refusal
python qa_engine.py "What was Q3 revenue?" --role finance       # cited answer
python -m pytest tests -q                                        # unit & regression tests
python evals/run_evals.py                                        # eval suite + CI gate
```

## Model Backends

The pipeline auto-selects a provider from environment variables and falls back to **offline mode** (deterministic local hashing embedder + extractive generator) when no API key is set:

| Mode | Embeddings | Generator (`qa_engine.py`) | Reranker (`--rerank`) |
|---|---|---|---|
| **OpenAI** (`OPENAI_API_KEY`) | `text-embedding-3-small` | `gpt-4o-mini` | Lexical RRF + term coverage |
| **Cohere** (`COHERE_API_KEY` / `CO_API_KEY`) | `embed-english-v3.0` | `command-a-03-2025` | `rerank-v3.5` |
| **Offline** (no key) | `local-hash-512` | `extractive-offline` | Lexical RRF + term coverage |

Override defaults with environment variables:
* `RAG_EMBEDDINGS=openai|cohere|local` (or `provider:model`; re-run `ingest` after switching embedders)
* `RAG_LLM=openai|cohere|extractive` and `RAG_LLM_MODEL=<model>`
* `RAG_RERANK=cohere|lexical` and `RAG_RERANK_MODEL=<model>`
* `RAG_JUDGE_MODEL=<model>` (used with `evals/run_evals.py --llm-judge`)

## Core Design

* **Structure-aware chunking:** Splits by heading sections, preserves heading paths, keeps tables intact as self-contained rows, and recovers PDF headings by font size.
* **Hybrid retrieval:** Combines ChromaDB cosine similarity and per-role BM25 using Reciprocal Rank Fusion (`k=60`, `K=5`), with optional `--rerank`.
* **Access control inside retrieval:** Chunks carry `role_<name>` metadata flags; Chroma queries filter via `where` and BM25 indexes only allowed chunks per role. Missing/invalid metadata fails closed to `restricted` (`exec` only), and unknown roles see nothing.
* **Cited answers & fail-closed refusals:** Every sentence must include a valid `[n]` citation marker; uncited claims, invalid markers, empty responses, or API errors return the standard refusal (`I don't have enough information to answer that.`) without revealing whether restricted documents exist.
* **Tracing & resilience:** Each query appends a JSON trace (`trace_id`, access filter, retrieval scores, prompt, citations, latency breakdown) to `traces/traces.jsonl`. `get_trace()` restricts access to the originating role. API calls use a 30 s timeout with 3 retries and degrade gracefully (semantic → keyword, Cohere rerank → lexical, LLM → refusal).

## Evaluation & CI

* [.github/workflows/evals.yml](.github/workflows/evals.yml) runs `pytest`, rebuilds the index, executes `evals/run_evals.py`, publishes [evals/results/metrics.md](evals/results/metrics.md) to the job summary, and uploads `evals/results/`.
* The gate fails on any threshold miss in [evals/thresholds.json](evals/thresholds.json), any unrefused permission-trap question, or any permission leak (verbatim text, forbidden strings, restricted doc names, or restricted-only numbers/proper nouns).
* Use `--llm-judge` with `OPENAI_API_KEY` or `COHERE_API_KEY` for LLM-based faithfulness judging instead of the default lexical check.

## Project Structure

| Path | Description |
|---|---|
| `rag_pipeline.py` | Document loading, structure-aware chunking, embeddings, ChromaDB/BM25 indexing, hybrid search, reranking |
| `qa_engine.py` | `QAEngine`, prompt construction, citation validation, refusal logic, JSONL tracing |
| `evals/run_evals.py` | Eval runner, leak detector, and CI gate (`eval_questions.json`, `eval_questions_hard.json`, `thresholds.json`) |
| `evals/results/` | Latest metrics (`metrics.md`, `metrics.json`) and per-question outputs |
| `tests/` | Regression and Cohere integration unit tests |
| `notebooks/rag_experiments.ipynb` | Chunking, search-mode, reranking, and leak-detection experiments |
| `data/docs/`, `data/manifest.json` | Synthetic corpus (36 documents across 6 departments) and access metadata |
| `generate_dataset.py` | Regenerates the synthetic dataset and evaluation questions |
