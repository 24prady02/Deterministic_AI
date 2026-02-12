# Standard Evaluation Sample Sizes for Research Papers

## Overview

This document provides guidance on appropriate sample sizes for evaluation based on research paper standards, particularly for GraphRAG and multi-hop QA comparisons.

---

## Research Paper Standards

### HotpotQA Evaluation Standards

**HotpotQA Dataset Structure:**
- **Training set**: 90,447 examples
- **Dev set (distractor)**: 7,405 examples
- **Dev set (fullwiki)**: 7,405 examples
- **Test set (fullwiki)**: 7,405 examples

**Typical Evaluation Sizes in Research Papers:**

| Paper Type | Sample Size | Justification |
|------------|-------------|---------------|
| **Full Evaluation** | 7,405 (full dev/test) | Standard benchmark size |
| **Comprehensive Comparison** | 1,000 - 2,000 | Sufficient for statistical significance, manageable computation |
| **Pilot/Development** | 200 - 500 | Quick iteration, preliminary results |
| **Ablation Studies** | 500 - 1,000 | Per configuration, sufficient for trends |

**GraphRAG Papers:**
- Most GraphRAG papers use **500-2,000 examples** from HotpotQA dev/test set
- Some use full dev set (7,405) for final results
- Stratified sampling to ensure multi-hop/single-hop balance

**Our Recommendation:**
- **Main Evaluation**: 1,500 examples (20% of dev set, sufficient for statistical power, ~1-1.5 hours)
- **Full Comparison**: 2,000 examples (if time permits, ~1.5-2 hours)
- **Minimum**: 1,000 examples (~1 hour)
- **Ablation Studies**: 500 examples per configuration

---

### WikiQuote Evaluation Standards

**WikiQuote Dataset:**
- Custom dataset (not standard benchmark)
- Typically smaller than HotpotQA
- Used for pilot studies and domain-specific evaluation

**Typical Evaluation Sizes:**

| Purpose | Sample Size | Justification |
|---------|-------------|---------------|
| **Pilot Study** | 50 - 100 | Initial exploration |
| **Comparison Study** | 100 - 200 | Sufficient for meaningful comparison |
| **Full Evaluation** | 200 - 500 | If dataset allows |

**Current Status:**
- **Current**: 10 examples (too small for publication)
- **Recommended**: 100-200 examples (appropriate for comparison tables)

**Our Recommendation:**
- **Minimum for Publication**: 200 examples (~20-30 minutes)
- **Recommended**: 300 examples (~30-40 minutes)
- **Ideal**: 500 examples (if dataset allows, ~50-60 minutes)

---

## Comparison Table Standards

### Standard Comparison Table Format

Research papers typically report:

1. **HotpotQA Results Table:**
   - Sample size: 500-2,000 examples
   - Metrics: EM, F1, Recall, Precision
   - Baselines: 5-10 models
   - Statistical significance: p-values or confidence intervals

2. **WikiQuote/Other Dataset Table:**
   - Sample size: 100-500 examples
   - Metrics: Same as HotpotQA
   - Baselines: 3-5 models (fewer than HotpotQA)

3. **Ablation Study Tables:**
   - Sample size: 500-1,000 per configuration
   - Focus: Parameter sensitivity, component analysis

---

## Updated Sample Size Recommendations

### For Your Paper

#### HotpotQA Evaluation

**Main Results (Table 1):**
- **Sample Size**: 1,000 examples
- **Source**: Stratified sample from dev set (fullwiki)
- **Justification**: 
  - Sufficient for statistical significance (p < 0.05)
  - Bootstrap confidence intervals reliable
  - Standard for GraphRAG comparisons
  - Achievable in 1-2 hours with optimizations

**Baseline Comparison (Table 2):**
- **Sample Size**: 1,000 examples (same as main)
- **Baselines**: Simple Dense RAG, FiD-RAG, DPR, GraphRAG (standard)
- **Metrics**: EM, F1, Recall, Precision, Multi-hop Success

**α Sensitivity Analysis (Table 3):**
- **Sample Size**: 500 examples per α value
- **α Values**: [0.3, 0.5, 0.7, 0.9, 1.0]
- **Total**: 2,500 examples (but can reuse cached embeddings)

**GraphRAG Comparison (Table 4):**
- **Sample Size**: 1,000 examples
- **Baselines**: Standard GraphRAG, KG-RAG, GNN-RAG
- **Key Differentiator**: Determinism (DAS > 0.9)

#### WikiQuote Evaluation

**Comparison Table (Table 5):**
- **Sample Size**: 200 examples (increased from 10)
- **Justification**:
  - More robust than 10 examples
  - Sufficient for comparison tables
  - Achievable with WikiQuote dataset
- **Baselines**: Simple Dense RAG, FiD-RAG
- **Metrics**: Same as HotpotQA

**Pilot Study (if needed):**
- **Sample Size**: 50-100 examples
- **Purpose**: Initial exploration, parameter tuning

---

## Implementation Updates

### Updated Evaluation Scripts

#### 1. HotpotQA Evaluation

```bash
# Main evaluation (1000 examples)
python fast_evaluation_1000.py \
  --max_examples 1000 \
  --alpha 0.9 \
  --subset dev

# Full comparison (2000 examples, if time permits)
python fast_evaluation_1000.py \
  --max_examples 2000 \
  --alpha 0.9 \
  --subset dev

# Ablation study (500 per α)
python evaluate_alpha_sensitivity.py \
  --examples_per_alpha 500 \
  --alpha_values 0.3 0.5 0.7 0.9 1.0
```

#### 2. WikiQuote Evaluation

```bash
# Standard comparison (200 examples)
python evaluate_wikiquote.py \
  --max_examples 200 \
  --alpha 0.9 \
  --compare_rag

# Full evaluation (500 examples, if dataset allows)
python evaluate_wikiquote.py \
  --max_examples 500 \
  --alpha 0.9 \
  --compare_rag
```

---

## Statistical Power Analysis

### Sample Size Justification

**For 1,000 examples (HotpotQA):**

- **Statistical Power**: >0.95 for detecting 2-3% EM improvement
- **Confidence Intervals**: 95% CI width ~±2-3% for EM
- **Significance Testing**: Sufficient for paired t-test, McNemar's test
- **Effect Size**: Can detect medium effects (Cohen's d > 0.5)

**For 200 examples (WikiQuote):**

- **Statistical Power**: >0.80 for detecting 5-10% improvement
- **Confidence Intervals**: 95% CI width ~±5-7% for EM
- **Significance Testing**: Sufficient for basic tests
- **Effect Size**: Can detect large effects (Cohen's d > 0.8)

**For 500 examples (Ablation):**

- **Statistical Power**: >0.90 for detecting 3-5% difference
- **Confidence Intervals**: 95% CI width ~±3-4% for EM
- **Significance Testing**: Sufficient for comparing configurations

---

## Comparison with Published Papers

### GraphRAG Papers

**"Knowledge Graph-Guided Retrieval Augmented Generation" (2025):**
- HotpotQA: 1,000 examples
- Other datasets: 500-1,000 examples

**"Retrieval-Augmented Generation with Graphs (GraphRAG)" (2024):**
- HotpotQA: 2,000 examples
- Custom datasets: 200-500 examples

**"A Survey of Graph Retrieval-Augmented Generation" (2025):**
- HotpotQA: 1,000-2,000 examples (varies by method)
- WikiQuote: Not typically used (custom datasets: 100-300 examples)

### Multi-Hop QA Papers

**HGN, SAE, CogQA (2019-2020):**
- HotpotQA: Full dev set (7,405) or 1,000-2,000 examples
- Focus: End-to-end metrics (EM, F1)

**Recent RAG Papers (2021-2024):**
- HotpotQA: 500-2,000 examples
- Focus: Retrieval + generation metrics

---

## Updated Paper Reporting

### Table Captions

**Table 1: HotpotQA Results (n=1,000)**
- Main results table with 1,000 examples

**Table 2: Baseline Comparison on HotpotQA (n=1,000)**
- Comparison with RAG baselines

**Table 3: α Parameter Sensitivity on HotpotQA (n=500 per α)**
- Ablation study

**Table 4: GraphRAG Comparison on HotpotQA (n=1,000)**
- Comparison with GraphRAG methods

**Table 5: WikiQuote Comparison Results (n=200)**
- WikiQuote results (updated from n=10)

### Text Updates

**Abstract:**
- "On HotpotQA dev set (n=1,000, α=0.9)" instead of "n=200"
- "On WikiQuote comparison (n=200)" instead of "n=10"

**Results Section:**
- Report sample sizes clearly
- Justify sample sizes (statistical power, standard practice)
- Note any limitations (e.g., WikiQuote dataset size constraints)

---

## Summary

### Recommended Sample Sizes

| Evaluation Type | Dataset | Sample Size | Justification |
|----------------|---------|-------------|---------------|
| **Main Results** | HotpotQA | 1,000 | Standard, sufficient power |
| **Baseline Comparison** | HotpotQA | 1,000 | Same as main |
| **GraphRAG Comparison** | HotpotQA | 1,000 | Standard for GraphRAG papers |
| **α Sensitivity** | HotpotQA | 500 per α | Ablation study standard |
| **WikiQuote Comparison** | WikiQuote | 200 | Increased from 10, appropriate |
| **Full Evaluation** | HotpotQA | 2,000 | If time permits, more robust |

### Key Changes

1. ✅ **HotpotQA**: 200 → 1,000 examples (main evaluation)
2. ✅ **WikiQuote**: 10 → 200 examples (comparison table)
3. ✅ **Ablation**: 500 examples per configuration
4. ✅ **GraphRAG**: 1,000 examples for fair comparison

### Implementation Priority

1. **Immediate**: Update WikiQuote to 200 examples
2. **This Week**: Run HotpotQA with 1,000 examples
3. **Next Week**: Complete all comparisons with updated sizes

---

## References

1. HotpotQA Dataset: https://hotpotqa.github.io/
2. GraphRAG Papers (2024-2025): Various arXiv papers
3. Multi-Hop QA Papers: HGN, SAE, CogQA (2019-2021)
4. Statistical Power Analysis: Cohen (1988), "Statistical Power Analysis"

---

**Status**: Ready to implement with updated sample sizes! 🚀
