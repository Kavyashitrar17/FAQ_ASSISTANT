## Retrieval Evaluation

`eval/golden.csv` holds customer-style test queries (English, Hinglish, typos,
informal, ambiguous and out-of-scope) with the FAQ(s) that should be retrieved.
The correct service is never given to the search.

```bash
python -m ingestion.ingest            # build vector_store/ first
python eval/validate_golden.py        # check the golden set against data/
python eval/evaluate_retrieval.py     # FAISS vs BM25 vs hybrid RRF vs hybrid + reranker
python testing/test_eval_metrics.py   # unit tests for the metrics (no models needed)
```

It reports Recall@1, Recall@3 and MRR@5 with the number of queries and a 95%
interval, and writes `eval/results/latest.json`. The first retrieval check in
this repository (`evaluate_retrival.py`) is kept only for history; see
`eval/AUDIT.md` for why its 98% figure is not a retrieval-accuracy measurement.

---

