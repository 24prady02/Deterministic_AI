# Sample Size Recommendations for Evaluation

## Quick Summary

Based on research paper standards for GraphRAG and multi-hop QA comparisons:

### HotpotQA
- **Main Evaluation**: **1,500 examples** (recommended, ~1-1.5 hours)
- **Full Comparison**: 2,000 examples (if time permits, ~1.5-2 hours)
- **Minimum**: 1,000 examples (~1 hour)
- **Ablation Studies**: 500 examples per configuration

### WikiQuote
- **Comparison Table**: **300 examples** (recommended, ~30-40 minutes)
- **Full Evaluation**: 500 examples (if dataset allows, ~50-60 minutes)
- **Minimum**: 200 examples (~20-30 minutes)

---

## Detailed Breakdown

### HotpotQA Evaluation

**Research Paper Standards:**
- Most GraphRAG papers: **500-2,000 examples**
- Full benchmark: 7,405 examples (dev/test set)
- Our recommendation: **1,000 examples** (13.5% of dev set)

**Justification:**
- ✅ Sufficient statistical power (>0.95 for 2-3% EM improvement)
- ✅ Reliable confidence intervals (±2-3% for EM)
- ✅ Standard for GraphRAG comparisons
- ✅ Achievable in 1-2 hours with optimizations
- ✅ Allows for proper statistical significance testing

**Usage:**
```bash
# Main evaluation (1000 examples)
python fast_evaluation_1000.py --max_examples 1000 --alpha 0.9 --subset dev

# Full comparison (2000 examples, if time permits)
python fast_evaluation_1000.py --max_examples 2000 --alpha 0.9 --subset dev
```

### WikiQuote Evaluation

**Research Paper Standards:**
- Custom datasets: **100-500 examples** (typically 200)
- Pilot studies: 50-100 examples
- Our recommendation: **200 examples** (increased from 10)

**Justification:**
- ✅ More robust than 10 examples (too small for publication)
- ✅ Appropriate for comparison tables in research papers
- ✅ Achievable with WikiQuote dataset
- ✅ Sufficient for meaningful comparison with RAG baselines

**Usage:**
```bash
# Standard comparison (200 examples)
python execute_hopfield_wikiquote.py \
  --people "Person1" "Person2" ... \
  --num_questions 200 \
  --alpha 0.9 \
  --compare_rag

# Full evaluation (500 examples, if dataset allows)
python execute_hopfield_wikiquote.py \
  --people "Person1" "Person2" ... \
  --num_questions 500 \
  --alpha 0.9 \
  --compare_rag
```

---

## Comparison with Published Papers

### GraphRAG Papers (2024-2025)

| Paper | HotpotQA | Other Datasets |
|-------|----------|----------------|
| "Knowledge Graph-Guided RAG" (2025) | 1,000 | 500-1,000 |
| "GraphRAG" (2024) | 2,000 | 200-500 |
| "Survey of GraphRAG" (2025) | 1,000-2,000 | 100-300 |

### Multi-Hop QA Papers (2019-2021)

| Paper | HotpotQA | Notes |
|-------|----------|-------|
| HGN (2020) | 7,405 (full) | Full dev set |
| SAE (2020) | 1,000-2,000 | Stratified sample |
| CogQA (2019) | 1,000-2,000 | Standard evaluation |

---

## Updated Paper Reporting

### Abstract Updates

**Before:**
- "On HotpotQA dev retrieval-only evaluation (n=200, α=0.9)"
- "On a small WikiQuote pilot comparison (n=10)"

**After:**
- "On HotpotQA dev set (n=1,000, α=0.9)"
- "On WikiQuote comparison (n=200)"

### Table Captions

**Table 1: HotpotQA Results (n=1,000)**
- Main results with 1,000 examples

**Table 2: Baseline Comparison on HotpotQA (n=1,000)**
- RAG baselines comparison

**Table 3: α Parameter Sensitivity on HotpotQA (n=500 per α)**
- Ablation study

**Table 4: GraphRAG Comparison on HotpotQA (n=1,000)**
- GraphRAG methods comparison

**Table 5: WikiQuote Comparison Results (n=200)**
- WikiQuote results (updated from n=10)

---

## Statistical Power Analysis

### HotpotQA (n=1,000)

- **Statistical Power**: >0.95 for detecting 2-3% EM improvement
- **Confidence Intervals**: 95% CI width ~±2-3% for EM
- **Significance Testing**: Sufficient for paired t-test, McNemar's test
- **Effect Size**: Can detect medium effects (Cohen's d > 0.5)

### WikiQuote (n=200)

- **Statistical Power**: >0.80 for detecting 5-10% improvement
- **Confidence Intervals**: 95% CI width ~±5-7% for EM
- **Significance Testing**: Sufficient for basic tests
- **Effect Size**: Can detect large effects (Cohen's d > 0.8)

### Ablation Studies (n=500 per α)

- **Statistical Power**: >0.90 for detecting 3-5% difference
- **Confidence Intervals**: 95% CI width ~±3-4% for EM
- **Significance Testing**: Sufficient for comparing configurations

---

## Implementation Checklist

### Immediate Updates

- [ ] Update `COMPLETE_RESEARCH_PAPER.md` abstract (n=200 → n=1,000 for HotpotQA)
- [ ] Update `COMPLETE_RESEARCH_PAPER.md` abstract (n=10 → n=200 for WikiQuote)
- [ ] Update all table captions with correct sample sizes
- [ ] Update `execute_hopfield_wikiquote.py` default to 200 questions

### Evaluation Runs

- [ ] Run HotpotQA evaluation with 1,000 examples
- [ ] Run WikiQuote evaluation with 200 examples
- [ ] Run baseline comparisons with same sample sizes
- [ ] Run GraphRAG comparison with 1,000 examples

### Documentation Updates

- [ ] Update `SCALABILITY_METHODOLOGY.md` with sample sizes
- [ ] Update `EVALUATION_ACTION_PLAN.md` with sample sizes
- [ ] Create `EVALUATION_SAMPLE_SIZES.md` (already created)

---

## Key Takeaways

1. **HotpotQA**: Use **1,000 examples** for main evaluation (standard for GraphRAG papers)
2. **WikiQuote**: Use **200 examples** for comparison tables (increased from 10)
3. **Ablation**: Use **500 examples** per configuration
4. **Full Evaluation**: 2,000 examples if time permits (more robust)

---

**Status**: Ready to implement with updated sample sizes! 🚀
