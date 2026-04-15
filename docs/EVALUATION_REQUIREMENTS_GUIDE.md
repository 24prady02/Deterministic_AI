# Evaluation Requirements: Sample Size and End-to-End Protocol

This guide answers: **How many examples do I need?** and **What does end-to-end evaluation mean?**

---

## 1. Sample Size Requirements

### For HotpotQA (Main Benchmark)

**Minimum for Publication:**
- **1,000 examples** from HotpotQA dev set
- **Justification**: 
  - Sufficient for statistical significance (p < 0.05)
  - Standard practice in GraphRAG/multi-hop QA papers
  - Bootstrap confidence intervals reliable
  - Achievable in 1-2 hours with optimizations

**Recommended for Strong Results:**
- **2,000 examples** from HotpotQA dev set
- **Justification**:
  - More robust statistical power
  - Narrower confidence intervals (±1-2% vs ±2-3%)
  - Better for detecting small improvements
  - Still manageable (2-3 hours)

**Full Evaluation (If Time Permits):**
- **7,405 examples** (full HotpotQA dev set)
- **Justification**:
  - Most comprehensive
  - Directly comparable to published baselines
  - Best statistical power
  - Takes 6-8 hours

**What Published Papers Use:**
- **HGN, SAE, CogQA**: Full dev set (7,405) or 1,000-2,000 examples
- **Recent RAG Papers**: 500-2,000 examples
- **GraphRAG Papers**: 1,000-2,000 examples
- **HALoGEN**: 10,923 prompts (but across 9 domains, not just HotpotQA)

### For WikiQuote (Secondary Dataset)

**Minimum:**
- **200 examples**
- **Justification**: 
  - Sufficient for comparison table
  - More robust than 10 examples
  - Achievable with WikiQuote dataset

**Recommended:**
- **500 examples** (if dataset allows)
- **Justification**: Better statistical power

### For Ablation Studies

**Per Configuration:**
- **500 examples** per α value or configuration
- **Total**: 2,500 examples for 5 α values (but can reuse cached embeddings)

---

## 2. What Does "End-to-End" Mean?

### End-to-End Evaluation = Full Pipeline Evaluation

**End-to-End** means evaluating the **complete system** from input to final output:

```
Query → Graph Encoding → Retrieval → Generation → Answer → Evaluation
```

### NOT End-to-End (What You Currently Have):

**Retrieval-Only Evaluation:**
```
Query → Retrieval → Retrieved Nodes → Metrics (Recall, Precision)
❌ Missing: Generation and Answer Quality
```

**Current Status:**
- ✅ You have retrieval metrics (Recall: 90.1%, Multi-hop: 100%)
- ❌ You DON'T have end-to-end metrics (EM, F1 on final answers)

### End-to-End Evaluation (What You Need):

**Complete Pipeline:**
```
Query → Graph Encoding → Retrieval → Generation → Answer → Evaluation
                                                          ↓
                                    Metrics: EM, F1, Faithfulness, CI
```

**Required Steps:**

1. **Input**: Question from HotpotQA
2. **Graph Encoding**: Encode paragraphs into graph-Hopfield network
3. **Retrieval**: Retrieve relevant nodes using your α-controlled retrieval
4. **Generation**: Generate answer using your consistency-preserving generator
5. **Output**: Final answer text
6. **Evaluation**: 
   - **Exact Match (EM)**: Compare answer to gold answer
   - **F1 Score**: Token-level overlap with gold answer
   - **Faithfulness**: Check if answer is supported by retrieved context
   - **Contradiction Index**: Check for contradictions in answer
   - **Multi-Hop Success**: Check if multi-hop questions answered correctly

### Why End-to-End Matters

**For Fair Comparison with Baselines:**
- Published baselines (SAE: 75.2 EM, HGN: 74.3 EM) report **end-to-end** metrics
- You need end-to-end metrics to compare directly
- Retrieval-only metrics (recall, precision) are not directly comparable

**For Paper Publication:**
- Reviewers expect end-to-end results
- Standard benchmarks (HotpotQA) require end-to-end evaluation
- Your contributions (determinism, multi-hop) need to be evaluated end-to-end

---

## 3. Complete Evaluation Protocol

### Step 1: End-to-End Evaluation on HotpotQA

**Command:**
```bash
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --alpha 0.9 \
  --compute_das \
  --compare_baselines \
  --output_format latex
```

**What This Does:**
1. Loads 1,000 examples from HotpotQA dev set
2. For each example:
   - Encodes graph
   - Retrieves nodes
   - Generates answer
   - Evaluates answer (EM, F1)
   - Computes faithfulness, CI
3. Aggregates results
4. Compares with baselines
5. Reports DAS (determinism)

**Output Metrics:**
- Exact Match (EM)
- F1 Score
- Recall (retrieval)
- Precision (retrieval)
- Multi-Hop Success Rate
- Contradiction Index (CI)
- Determinism Adherence Score (DAS)
- Faithfulness Score

**Time Estimate:** 1-2 hours

### Step 2: Baseline Comparison

**Command:**
```bash
python run_comparison.py \
  --use_hotpotqa \
  --max_examples 1000 \
  --compare_rag \
  --alpha 0.9
```

**What This Does:**
- Runs your system on 1,000 examples
- Runs RAG baselines (SimpleDenseRAG, FiD, DPR) on same examples
- Compares results side-by-side

**Output:** Comparison table with all metrics

### Step 3: Ablation Study (α Sensitivity)

**Command:**
```bash
python evaluate_alpha_sensitivity.py \
  --examples_per_alpha 500 \
  --alpha_values 0.3 0.5 0.7 0.9 1.0
```

**What This Does:**
- Evaluates each α value on 500 examples
- Shows how determinism affects performance

**Output:** Table showing DAS, Recall, Multi-hop for each α

### Step 4: WikiQuote Evaluation

**Command:**
```bash
python execute_hopfield_wikiquote.py \
  --max_examples 200 \
  --alpha 0.9 \
  --compare_rag
```

**What This Does:**
- End-to-end evaluation on WikiQuote
- Compares with RAG baselines

---

## 4. Sample Size Justification for Paper

### Statistical Power Analysis

**For 1,000 Examples (HotpotQA):**
- **Statistical Power**: >0.95 for detecting 2-3% EM improvement
- **Confidence Intervals**: 95% CI width ~±2-3% for EM
- **Significance Testing**: Sufficient for paired t-test, McNemar's test
- **Effect Size**: Can detect medium effects (Cohen's d > 0.5)

**For 200 Examples (WikiQuote):**
- **Statistical Power**: >0.80 for detecting 5-10% improvement
- **Confidence Intervals**: 95% CI width ~±5-7% for EM
- **Significance Testing**: Sufficient for basic tests
- **Effect Size**: Can detect large effects (Cohen's d > 0.8)

### Comparison with Published Papers

**Multi-Hop QA Papers:**
- HGN, SAE: Full dev set (7,405) or 1,000-2,000 examples
- Focus: End-to-end metrics (EM, F1)

**RAG Papers:**
- FiD, RAG: 500-2,000 examples
- Focus: Retrieval + generation metrics

**GraphRAG Papers:**
- Recent papers: 1,000-2,000 examples
- Focus: Graph structure + end-to-end metrics

**Your Paper:**
- **Main Results**: 1,000 examples (standard, sufficient)
- **Ablation**: 500 per configuration
- **WikiQuote**: 200 examples (appropriate for secondary dataset)

---

## 5. What You Need to Do

### Immediate Actions:

1. **Run End-to-End Evaluation:**
   ```bash
   python evaluate_hotpotqa.py --max_examples 1000 --alpha 0.9
   ```
   - This will give you EM, F1 scores (end-to-end)
   - Currently you only have retrieval metrics

2. **Verify Generation Component Works:**
   - Make sure your `ConsistencyRepairLayer` generates answers
   - Check that answers are evaluated against gold answers
   - Verify EM and F1 are computed correctly

3. **Run Baseline Comparison:**
   ```bash
   python run_comparison.py --use_hotpotqa --max_examples 1000
   ```
   - Compare your end-to-end results with RAG baselines

### For Paper:

**Report in Results Section:**
- "We evaluate on 1,000 examples from HotpotQA dev set (stratified sample)"
- "We report end-to-end metrics: Exact Match (EM) and F1 Score"
- "We also report retrieval metrics: Recall, Precision, Multi-Hop Success Rate"
- "For WikiQuote, we evaluate on 200 examples"

**In Tables:**
- Table 1: "HotpotQA Results (n=1,000)"
- Table 2: "Baseline Comparison (n=1,000)"
- Table 3: "WikiQuote Results (n=200)"

---

## 6. Summary

### Sample Sizes:

| Evaluation Type | Dataset | Sample Size | Justification |
|----------------|---------|-------------|---------------|
| **Main Results** | HotpotQA | **1,000** | Standard, sufficient power |
| **Strong Results** | HotpotQA | **2,000** | More robust, better power |
| **Full Evaluation** | HotpotQA | **7,405** | Most comprehensive |
| **Ablation Study** | HotpotQA | **500 per α** | Standard for ablation |
| **WikiQuote** | WikiQuote | **200** | Appropriate for secondary dataset |

### End-to-End Requirements:

✅ **Must Include:**
- Query → Retrieval → Generation → Answer → Evaluation
- Metrics: EM, F1 (on final answers)
- Also report: Retrieval metrics, Faithfulness, CI, DAS

❌ **Not Sufficient:**
- Retrieval-only metrics (Recall, Precision)
- No generation or answer evaluation

### Time Estimates:

- **1,000 examples**: 1-2 hours
- **2,000 examples**: 2-3 hours
- **7,405 examples**: 6-8 hours

### Next Steps:

1. ✅ Run end-to-end evaluation on 1,000 HotpotQA examples
2. ✅ Verify generation component produces answers
3. ✅ Compare with RAG baselines
4. ✅ Report EM, F1, and all other metrics

---

**Status**: You need to run **end-to-end evaluation** (not just retrieval) on **1,000 examples minimum** for publication-quality results.
