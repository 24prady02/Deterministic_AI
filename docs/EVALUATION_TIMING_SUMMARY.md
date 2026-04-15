# Evaluation Timing Summary

## Fresh Evaluation Started
**Start Time:** 2026-01-23 07:02:18

## Configuration
- **HotpotQA:** 1000 examples (RETRIEVAL-ONLY mode)
- **WikiQuote:** 500 questions (RETRIEVAL-ONLY mode)
- **Alpha:** 0.9
- **Checkpoint Interval:** Every 100 examples

## Expected Timing (Retrieval-Only Mode)

### Per-Example Timing:
- **Encoding:** ~0.5-1.0 seconds (with batch processing and caching)
- **Retrieval:** ~0.3-0.5 seconds (Hopfield network update)
- **Generation:** **SKIPPED** (retrieval-only mode)
- **Total per example:** **~2-4 seconds**

### Total Estimated Time:

| Dataset | Examples | Time per Example | Total Time |
|---------|----------|------------------|------------|
| HotpotQA | 1000 | 2-4 seconds | **33-67 minutes** |
| WikiQuote | 500 | 2-4 seconds | **17-33 minutes** |
| **TOTAL** | **1500** | **2-4 seconds** | **~50-100 minutes** |

**Target:** Complete within 2 hours ✓ (Estimated: 50-100 minutes)

## Speed Comparison

### Before (End-to-End Mode):
- Time per example: ~60 seconds
- Total time for 1000 examples: ~16 hours
- **Bottleneck:** LLM generation (40-50 seconds per example)

### After (Retrieval-Only Mode):
- Time per example: ~2-4 seconds
- Total time for 1000 examples: ~33-67 minutes
- **Speedup:** **~10-15x faster**

## Monitoring

Check progress anytime with:
```bash
python get_progress.py
```

Check detailed status with:
```bash
python check_evaluation_status_detailed.py
```

Monitor real-time timing with:
```bash
python monitor_timing.py
```

## Checkpoints

Checkpoints are saved every 100 examples:
- `results/hotpotqa_checkpoint_100_alpha_0.9.json`
- `results/hotpotqa_checkpoint_200_alpha_0.9.json`
- etc.

## Final Results

Results will be saved to:
- `results/hotpotqa_comprehensive_alpha_0.9_n1000.json`
- `results/wikiquote_comprehensive_alpha_0.9_n500.json`
- `results/evaluation_summary_*.json`

## Metrics Evaluated (Retrieval-Only)

### HotpotQA:
- **Precision:** Retrieved correct nodes / Total retrieved nodes
- **Recall:** Retrieved correct nodes / Total supporting facts
- **F1:** Harmonic mean of precision and recall

### WikiQuote:
- **Retrieval Statistics:** Number of nodes retrieved, retrieval ratio
- (No supporting facts available for WikiQuote)
