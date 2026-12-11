# Permission-aware RAG over company documents

Question answering over a folder of company documents. Search combines keywords (BM25) with meaning
(embeddings), every answer cites its sources, access rules are enforced **inside retrieval**, every answer
is traced, and an eval suite runs in CI and fails the build on a quality drop or a single permission leak.

```
docs (PDF/DOCX/MD) -> loader -> structure-aware chunker -> embeddings -> ChromaDB (+ role flags)
                                                      \-> BM25 per role (allowed chunks only)
question + role -> access filter -> semantic top-N + BM25 top-N -> RRF fusion -> top K=5
               -> prompt (allowed chunks only) -> cited answer or refusal -> trace + trace_id
```

## Quick start

```bash
pip install -r requirements-dev.txt                      # add requirements-notebook.txt for the notebook
python generate_dataset.py --out .                      # 36 docs, 6 departments, 34 eval questions
python rag_pipeline.py ingest --docs data/docs --index index
python qa_engine.py "What is the daily meal limit when travelling?" --role employee --trace
python qa_engine.py "What was Q3 revenue?" --role intern        # refusal
python qa_engine.py "What was Q3 revenue?" --role finance       # cited answer
python -m pytest tests -q                                        # regression tests
python evals/run_evals.py                                        # metrics + CI gate
```

Models: with `OPENAI_API_KEY` set, embeddings use `text-embedding-3-small` and answers use `gpt-4o-mini`
(`RAG_LLM_MODEL` to change). With `COHERE_API_KEY` (or `CO_API_KEY`) set, embeddings use
`embed-english-v3.0`, answers use `command-a-03-2025`, and `--rerank` uses `rerank-v3.5`
(`RAG_RERANK_MODEL` to change). Without a key the pipeline runs **offline** with a local hashing
embedder and an extractive generator, so CI and tests need no secrets. Force a mode with
`RAG_EMBEDDINGS=openai|cohere|local` and `RAG_LLM=openai|cohere|extractive`. Re-run `ingest` after
switching embedders.

## Files

| Path | What it is |
|---|---|
| `rag_pipeline.py` | Part A: loading, structure-aware chunking, embeddings, ChromaDB, BM25, hybrid search (RRF), access filtering |
| `qa_engine.py` | Part B: `ask(question, user_role)`, citations, refusals, tracing |
| `evals/run_evals.py` | Eval runner and CI gate; `thresholds.json`; questions in `eval_questions.json` (34) and `eval_questions_hard.json` (12 paraphrased, retrieval only) |
| `tests/test_regressions.py` | 11 regression tests (negation, per-claim citations, duplicate ids, default-restrictive metadata, roles, leak detector, trace access, injection, LLM outage) |
| `.github/workflows/evals.yml` | Runs the suite on every pull request |
| `notebooks/rag_experiments.ipynb` | Chunking, search-mode and reranking experiments, one failure + fix, leak regression demo |
| `data/docs/`, `data/manifest.json` | Dataset (36 docs, access rules in frontmatter or `.meta.json` sidecars) |
| `generate_dataset.py` | Regenerates the dataset and eval questions, with self-consistency checks |
| `METRICS.md` | Latest metrics table |

## How the requirements are met

* **Structure-aware chunking.** One chunk per heading section, tables kept whole (one `Header: value` line per row),
  heading path (`Travel and Expense Policy > Meals`) on every chunk. PDF headings are recovered from font size.
* **Hybrid search.** Chroma cosine search + BM25 fused with reciprocal rank fusion (k=60), K=5. Optional `--rerank`.
* **Access control.** Each chunk stores `role_<name>` booleans. The Chroma query uses a `where` filter and BM25 is built
  per role over only the chunks that role may read, so restricted text never reaches the prompt. Missing or invalid
  access rules default to `restricted`, `allowed_roles=[exec]`. Unknown roles see nothing.
* **Cited answers and refusals.** The prompt requires `[n]` markers; *every sentence* must carry a valid marker, otherwise
  (or on an invalid marker, an empty answer, or an LLM error) the whole answer becomes the refusal. The reason is stored in the trace. A role without access and a question the documents cannot answer get the *same* refusal text, so a refusal
  never reveals that a restricted document exists.
* **Tracing.** One JSON line per answer in `traces/traces.jsonl`: question, role, access filter, retrieved chunks with
  semantic/keyword/RRF scores, prompt, answer, citations, per-stage latency, `trace_id` (also returned with the answer).
* **Evals in CI.** Recall@K, MRR, answer correctness, citation accuracy, faithfulness, permission leak rate, latency
  p50/p95. The job fails if any metric is below its threshold, if any permission-trap question is not refused, or if one leak
  is found. Leaks are checked in retrieved chunks, the prompt context, the answer and the citations: verbatim restricted
  text, forbidden strings, restricted doc names, and **paraphrased** leaks (a number or proper noun that exists only in
  documents the role cannot read).

## Results

See `METRICS.md`. The numbers committed there come from the **offline** mode, so they are a regression baseline for
CI, not a measure of OpenAI or Cohere model quality. Run `evals/run_evals.py` with `OPENAI_API_KEY` or `COHERE_API_KEY` set (and add `--llm-judge`
for an LLM faithfulness judge) and use those numbers in your report.

## Security notes

* Roles are case-insensitive; an unknown role sees nothing. The role is **trusted from the caller** here; in production take
  it from an authenticated session, never from user input.
* Traces contain the prompt, which includes confidential chunk text. `get_trace` only returns a trace to the role that produced
  it; also protect `traces/` on disk and set a retention period.
* Prompt injection: the prompt marks passages as untrusted data and ingestion drops paragraphs that look like instructions to
  the model. This is a heuristic, not a complete defence.
* Permission changes need a re-ingest (no incremental updates), so ACL edits are not live until the index is rebuilt.
* External API calls (OpenAI / Cohere) have a 30 s timeout and retries; an embedding outage degrades to keyword search, a rerank outage falls back to lexical rerank, and an LLM outage returns the refusal.

## Known limitations

* The offline generator and embedder are deterministic stand-ins. Perfect offline scores mostly show that the
  pipeline plumbing and the permission model work; the standard question set is easy (wording close to the documents).
  The `hard` set and the notebook are where methods differ.
* Faithfulness defaults to a lexical-support check (with a negation guard); use `--llm-judge` for a stronger one.
* The dataset is small and synthetic (generated by `generate_dataset.py`). Thresholds (0.95 / 0.90) were set just under the
  offline baseline; recalibrate them after your first OpenAI run.
* To reuse your Milestone 1 `fs_tools`, replace `load_document()` in `rag_pipeline.py`; it must return
  `(raw_metadata, blocks)` where blocks are `("h1".."h4" | "p" | "table", payload)`.
