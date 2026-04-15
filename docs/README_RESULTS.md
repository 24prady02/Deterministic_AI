# Results Organization Guide

## Where to read results

**Human-readable summary:** `../results/CANONICAL_RESULTS.md` (retrieval tables + scope notes).

**Machine-readable records:** JSON files in `../results/` (see `CANONICAL_RESULTS.md` for which file backs each table).

Optional layout from `run_full_comparison.py` may still create:

```
results/hopfield_vs_rag_comparison/
├── json_results/
│   └── comparison_results_alpha_0.9.json
├── tables/
└── summaries/
```

## How to Run Full Comparison

```bash
# Run comparison with 50 examples (quick test)
python run_full_comparison.py --max_examples 50 --alpha 0.9

# Run comparison with 100 examples (recommended)
python run_full_comparison.py --max_examples 100 --alpha 0.9

# Run comparison with 1000 examples (full evaluation)
python run_full_comparison.py --max_examples 1000 --alpha 0.9

# Custom output directory
python run_full_comparison.py --max_examples 100 --output_dir ./my_results
```

## What Gets Compared

1. **Hopfield Architecture** (your system)
2. **SimpleDenseRAG** (baseline)
3. **FiDRAG** (baseline)

## Metrics Compared

- **Recall**: How much relevant information is retrieved
- **Precision**: How much retrieved is relevant
- **F1 Score**: Harmonic mean of precision and recall
- **Multi-Hop Success Rate**: Can system connect information across nodes?
- **Average Retrieved**: Number of nodes/documents retrieved

## Results Files

### 1. JSON Results (`json_results/comparison_results_alpha_0.9.json`)
- Complete detailed results
- Per-example breakdowns
- All metrics for all models
- Use for: Deep analysis, plotting, further processing

### 2. Comparison Table (`tables/comparison_table.md`)
- Formatted markdown table
- Easy to read comparison
- Use for: Paper, presentations, quick reference

### 3. Executive Summary (`summaries/executive_summary.md`)
- Quick overview
- Key findings
- Use for: Quick understanding, reports

## Example Output

After running, you'll see:

```
results/hopfield_vs_rag_comparison/
├── json_results/
│   └── comparison_results_alpha_0.9.json
├── tables/
│   └── comparison_table.md
└── summaries/
    └── executive_summary.md
```

## For Your Paper

Use the **comparison_table.md** file - it's formatted and ready to paste into your paper!







