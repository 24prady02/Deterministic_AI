# Retrieval-Only Evaluation Mode - Summary

## Changes Made

### 1. FastEvaluator.evaluate_single()
- Added `retrieval_only` parameter (default: True)
- When `retrieval_only=True`:
  - **Skips generation step** (no LLM calls)
  - Computes retrieval metrics: precision, recall, F1
  - Compares retrieved nodes to supporting facts
- When `retrieval_only=False`:
  - Full end-to-end evaluation with answer generation

### 2. Retrieval Metrics Computation
- New method: `_compute_retrieval_metrics()`
- Computes:
  - **Precision**: Intersection / Retrieved nodes
  - **Recall**: Intersection / Gold supporting facts
  - **F1**: Harmonic mean of precision and recall

### 3. comprehensive_evaluation.py
- Updated to use retrieval-only mode by default
- Metrics now include:
  - Precision, Recall, F1 (retrieval)
  - Statistical significance tests for retrieval metrics
  - Confidence intervals

## Expected Speed Improvement

**Before (End-to-End):**
- ~60 seconds per example
- 1000 examples = ~16 hours

**After (Retrieval-Only):**
- ~2-4 seconds per example (estimated)
- 1000 examples = ~33-67 minutes
- **~10-15x faster!**

## Usage

The evaluation is now running in retrieval-only mode automatically. The current running evaluation will continue with the old mode, but new runs will use retrieval-only.

To restart with retrieval-only mode:
```bash
python comprehensive_evaluation.py --hotpotqa_examples 1000 --wikiquote_questions 500 --alpha 0.9 --checkpoint_interval 100
```

## Output Format

Results now include:
```json
{
  "evaluation_mode": "retrieval_only",
  "metrics": {
    "precision": 0.XX,
    "recall": 0.XX,
    "f1": 0.XX,
    "precision_std": 0.XX,
    "recall_std": 0.XX,
    "f1_std": 0.XX
  },
  "statistical_significance": {
    "precision_confidence_interval": [...],
    "recall_confidence_interval": [...],
    "f1_confidence_interval": [...]
  }
}
```
