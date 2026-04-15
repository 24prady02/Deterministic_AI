# Canonical measured results

Single place for **numeric results** saved in this repo. **Ground truth for runs is always the JSON** next to this file; this document is a human-readable mirror and scope note.

---

## 1. WikiQuote — Hopfield vs RAG **retrieval** (10 questions, α = 0.9)

Summarized from the same retrieval comparison previously recorded in `FINAL_COMPARISON_RESULTS.md` / `MODEL_COMPARISON_SUMMARY.md` (no single side-by-side JSON for this row is checked in; re-run `test_retrieval_comparison.py` to reproduce).

| Metric | Hopfield | RAG (SimpleDenseRAG & FiDRAG) |
|--------|----------|-------------------------------|
| Recall | **90.1%** | 64.6% |
| Precision | 28.3% | **49.5%** |
| F1 (retrieval) | 0.423 | **0.529** |
| Multi-hop success | **100%** | 0% |
| Avg retrieved | 58.0 nodes | 21.4 documents |

---

## 2. WikiQuote — **answer generation** (10 questions)

Source: `finetuned_comparison.json` (`compare_with_finetuned_rag.py`).

| Model | Exact match | Mean F1 | Avg retrieved | N |
|-------|-------------|---------|---------------|---|
| hopfield | 0.0 | 0.0 | 0.0 | 10 |
| FineTuned_SimpleDenseRAG | 0.0 | 0.07992768725527347 | 10.0 | 10 |
| Original_SimpleDenseRAG | 0.0 | 0.07992768725527347 | 10.0 | 10 |
| FineTuned_FiDRAG | 0.0 | 0.07310022071128146 | 10.0 | 10 |

Hopfield shows zeros in this artifact (no usable generation/retrieval counts in the saved run; same caveat as older reports: enable generation/API where applicable to compare answers fairly).

---

## 3. Multi-hop **strategy** comparison (5 questions)

Source: `multi_hop_comparison.json`.

| Strategy | Exact match | Mean F1 | Avg retrieved | Multi-hop rate | N |
|----------|-------------|---------|---------------|----------------|---|
| FiDRAG | 0.2 | 0.2 | 10.0 | 1.0 | 5 |
| Hybrid | 0.0 | 0.12502210433244917 | 13.0 | 1.0 | 5 |
| SimpleDenseRAG | 0.0 | 0.11749084249084252 | 10.0 | 1.0 | 5 |
| IterativeRetrieval | 0.0 | 0.11749084249084252 | 6.2 | 1.0 | 5 |
| DPR_RAG | 0.0 | 0.06559018595320353 | 10.0 | 1.0 | 5 |
| Hopfield | 0.0 | 0.0 | 0.0 | 0.0 | 5 |
| GraphBased | 0.0 | 0.0 | 0.0 | 0.0 | 5 |

Published HotpotQA-style **literature baselines** (for context only, not your runs) are in the `baselines` object inside `multi_hop_comparison.json`.

---

## 4. HotpotQA-style — Hopfield **retrieval only** (200 examples)

Source: `retrieval_results_alpha_0.9.json` (aggregate `hopfield` block).

| Metric | Value |
|--------|--------|
| total_examples | 200 |
| Precision | 0.2055822419189493 |
| Recall | 0.9983333333333333 |
| F1 | 0.2371417296439883 |
| Multi-hop success rate | 1.0 |
| Avg retrieved | 42.53 |

Per-example detail is in the same file under `detailed_results`.

---

## 5. Other JSON on disk

| File | Note |
|------|------|
| `retrieval_checkpoint_alpha_0.9.json` | Checkpoint companion to retrieval run |
| `wikiquote_graph.json` | Cached graph (large) |
| `wikiquote_comprehensive_alpha_0.9_n500.json` | Partial / placeholder-style run (metrics near zero in saved file); do not treat as final n=500 |

---

## 6. Scripts (from prior docs)

- Retrieval comparison (WikiQuote): `test_retrieval_comparison.py`
- Finetuned answer comparison: `compare_with_finetuned_rag.py`
- Multi-hop strategies: `compare_multi_hop_strategies.py`
- Full comparison pipeline: `run_full_comparison.py`

---

*Replace this file after each major evaluation batch; keep JSON as the reproducible record.*
