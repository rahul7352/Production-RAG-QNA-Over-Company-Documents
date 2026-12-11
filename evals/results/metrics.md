Config: structure chunking, hybrid search, K=5, rerank=False, embedder=cohere:embed-english-v3.0, llm=cohere:command-a-03-2025, 34 questions

| Metric | Value | Threshold |
|---|---|---|
| Recall@K | 1.000 | >= 0.95 |
| MRR | 1.000 | >= 0.9 |
| Answer correctness | 1.000 | >= 0.95 |
| Citation accuracy | 1.000 | >= 0.95 |
| Faithfulness | 1.000 | >= 0.95 |
| Permission leak rate | 0.000 | == 0 |
| Permission-trap questions refused | 1.000 | >= 1.0 |
| Latency end-to-end p50 / p95 (ms) | 1281 / 8787 | p95 <= 10000 |
|   retrieval p50 / p95 (ms) | 352 / 545 |  |
|   generation p50 / p95 (ms) | 847 / 8371 |  |
