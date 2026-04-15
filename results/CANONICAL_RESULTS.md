# Canonical retrieval results

Human-readable summary of **retrieval-only** measurements. Per-run ground truth is the JSON files in this folder.

---

## 1. WikiQuote — Hopfield vs RAG retrieval (10 questions, α = 0.9)

From the same retrieval comparison previously archived in the repo (re-run `test_retrieval_comparison.py` to reproduce; no single checked-in side-by-side JSON for this row).

| Metric | Hopfield | RAG (SimpleDenseRAG & FiDRAG) |
|--------|----------|-------------------------------|
| Recall | **90.1%** | 64.6% |
| Precision | 28.3% | **49.5%** |
| F1 (retrieval) | 0.423 | **0.529** |
| Multi-hop success | **100%** | 0% |
| Avg retrieved | 58.0 nodes | 21.4 documents |

---

## 2. HotpotQA-style — Hopfield retrieval only (200 examples)

Source: `retrieval_results_alpha_0.9.json` (aggregate `hopfield` block).

| Metric | Value |
|--------|--------|
| total_examples | 200 |
| Precision | 0.2055822419189493 |
| Recall | 0.9983333333333333 |
| F1 | 0.2371417296439883 |
| Multi-hop success rate | 1.0 |
| Avg retrieved | 42.53 |

Per-example detail: `detailed_results` in the same file.

---

## 3. Related JSON files (retrieval)

| File | Role |
|------|------|
| `retrieval_results_alpha_0.9.json` | Full Hopfield retrieval run (200 examples) |
| `retrieval_checkpoint_alpha_0.9.json` | Checkpoint companion |
| `wikiquote_graph.json` | Cached WikiQuote graph (used for graph retrieval) |
| `wikiquote_comprehensive_alpha_0.9_n500.json` | Partial run in saved form; not used as a final n=500 retrieval benchmark |

Answer-generation or end-to-end QA tables (e.g. `finetuned_comparison.json`, `multi_hop_comparison.json`) are intentionally omitted here.

---

## 4. Scripts

- WikiQuote Hopfield vs RAG retrieval: `test_retrieval_comparison.py`
- Retrieval-only Hotpot-style evaluation: `evaluate_retrieval_only.py`
- Full comparison pipeline (may write additional artifacts): `run_full_comparison.py`

---

*Update this file when you complete a new retrieval evaluation batch.*
