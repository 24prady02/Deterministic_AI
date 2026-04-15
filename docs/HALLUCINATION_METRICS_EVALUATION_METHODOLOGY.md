# Hallucination Metrics Evaluation Methodology: Sample Size and Protocol

This document describes the **evaluation methodology** for hallucination metrics specifically - how many examples, whether end-to-end, and the evaluation protocol from published papers.

---

## 1. Sample Size Requirements for Hallucination Metrics

### HALoGEN Framework (ACL 2025)

**Sample Size:**
- **10,923 prompts** across 9 domains
- **~150,000 generations** from 14 language models
- **Scale**: Large-scale evaluation

**Evaluation Protocol:**
1. Generate answers from LLMs on test prompts
2. Decompose each answer into atomic facts
3. Verify each atomic fact against knowledge sources
4. Calculate hallucination rate per answer, per model, per domain

**End-to-End?** 
- **YES** - Full pipeline: Prompt → Generation → Decomposition → Verification → Metric
- Evaluates complete generated answers, not just retrieval

**Key Point**: Uses **automatic verifiers** (not manual annotation), enabling large-scale evaluation

---

### RAGTruth Framework (2024)

**Sample Size:**
- **~18,000 naturally generated RAG responses**
- From diverse LLMs using standard RAG pipeline

**Evaluation Protocol:**
1. Generate RAG responses on test set
2. **Manual annotation** at word/span level
3. Label each word/span as hallucinated or not
4. Include hallucination intensity (None, Low, Medium, High)
5. Calculate word-level hallucination rate

**End-to-End?**
- **YES** - Full RAG pipeline: Query → Retrieval → Generation → Answer → Annotation
- Evaluates complete generated answers

**Key Point**: Uses **manual annotation** for high-quality ground truth, but smaller scale than HALoGEN

---

### Faithfulness Score (Standard Metric)

**Sample Size:**
- Typically **500-2,000 examples** per dataset
- Common in RAG evaluation papers

**Evaluation Protocol:**
1. Generate answers on test set
2. Extract claims from each answer
3. Use NLI model to check if claims are entailed by retrieved context
4. Calculate faithfulness = (entailed claims) / (total claims)

**End-to-End?**
- **YES** - Full pipeline: Query → Retrieval → Generation → Answer → Claim Extraction → NLI Verification
- Requires generated answers, not just retrieval

**Key Point**: Uses **automatic NLI models** (no manual annotation), scalable to 1,000-2,000 examples

---

### Contradiction Index

**Sample Size:**
- Typically **500-1,000 examples** for contradiction detection
- Can be evaluated on same set as faithfulness

**Evaluation Protocol:**
1. Generate answers on test set
2. Extract claims from answers
3. Extract facts from retrieved context
4. Use NLI model to detect contradictions between claims and facts
5. Calculate CI = (contradictory claims) / (total claims) × 100

**End-to-End?**
- **YES** - Requires generated answers and retrieved context
- Compares generated claims against retrieved facts

**Key Point**: Uses **NLI models** for automatic contradiction detection

---

## 2. End-to-End Requirements for Hallucination Metrics

### What "End-to-End" Means for Hallucination Metrics

**End-to-End = Complete Generation Pipeline:**

```
Query → Retrieval → Generation → Answer → Hallucination Evaluation
                                              ↓
                    Metrics: Atomic Fact HR, Faithfulness, CI, Retrieval Coverage
```

**NOT End-to-End (Insufficient):**
```
Query → Retrieval → Retrieved Nodes → Metrics (Recall, Precision only)
❌ Missing: Generation and Answer Evaluation
```

### Why End-to-End is Required

1. **Hallucinations occur in generated text**, not in retrieval
   - You need to evaluate the final answer, not just retrieved nodes
   - Retrieval can be perfect, but generation can still hallucinate

2. **Published papers evaluate end-to-end**
   - HALoGEN: Evaluates generated answers, not retrieval
   - RAGTruth: Evaluates generated RAG responses
   - Faithfulness: Evaluates generated claims against context

3. **Metrics require generated answers**
   - Atomic Fact Verification: Needs generated answer to decompose
   - Faithfulness: Needs generated claims to verify
   - Contradiction Index: Needs generated claims to check against facts
   - Retrieval Coverage: Needs generated claims to check against retrieved context

---

## 3. Evaluation Protocol for Your Paper

### Recommended Protocol

**Step 1: Generate Answers (End-to-End)**
```python
# For each example in test set:
query = example['question']
retrieved_nodes = hopfield_retrieve(query)  # Your retrieval
answer = generate_answer(query, retrieved_nodes)  # Your generation
```

**Step 2: Evaluate Hallucination Metrics**

**A. Atomic Fact Verification (HALoGEN methodology):**
```python
# Decompose answer into atomic facts
atomic_facts = decompose_into_atomic_facts(answer)

# Verify each fact against retrieved context
for fact in atomic_facts:
    verified = verify_fact_against_context(fact, retrieved_context)
    
# Calculate hallucination rate
hallucination_rate = (unverified_facts) / (total_facts)
```

**B. Faithfulness Score:**
```python
# Extract claims from answer
claims = extract_claims(answer)

# Check entailment using NLI
for claim in claims:
    entailment = nli_model.check_entailment(retrieved_context, claim)
    
# Calculate faithfulness
faithfulness = (entailed_claims) / (total_claims)
```

**C. Contradiction Index:**
```python
# Extract claims and facts
claims = extract_claims(answer)
facts = extract_facts(retrieved_context)

# Check contradictions using NLI
for claim in claims:
    for fact in facts:
        if nli_model.is_contradiction(fact, claim):
            contradictions += 1
            
# Calculate CI
ci = (contradictions) / (total_claims) × 100
```

**D. Retrieval Coverage:**
```python
# For each claim, check if evidence exists
for claim in claims:
    has_evidence = check_evidence_in_context(claim, retrieved_context)
    
# Calculate coverage
coverage = (claims_with_evidence) / (total_claims)
```

---

## 4. Sample Size Recommendations for Your Paper

### For HotpotQA Evaluation

**Minimum (Publication-Quality):**
- **1,000 examples** with end-to-end evaluation
- **Justification**:
  - Sufficient for statistical significance
  - Standard in GraphRAG/multi-hop QA papers
  - HALoGEN used 10,923 but across 9 domains (you're focusing on QA)
  - Faithfulness papers typically use 500-2,000 examples

**Recommended:**
- **2,000 examples** with end-to-end evaluation
- **Justification**:
  - More robust statistical power
  - Better for detecting small improvements
  - Still manageable (2-3 hours)

**Full Evaluation:**
- **7,405 examples** (full HotpotQA dev set)
- **Justification**:
  - Most comprehensive
  - Directly comparable to published baselines
  - Takes 6-8 hours

### For WikiQuote Evaluation

**Minimum:**
- **200 examples** with end-to-end evaluation
- **Justification**: Appropriate for secondary dataset

**Recommended:**
- **500 examples** (if dataset allows)

---

## 5. Complete Evaluation Methodology

### Protocol from Published Papers

**HALoGEN Protocol:**
1. Generate answers on test set (10,923 prompts)
2. Decompose each answer into atomic facts
3. Verify each fact automatically against knowledge sources
4. Calculate hallucination rate per answer
5. Aggregate across models, domains

**RAGTruth Protocol:**
1. Generate RAG responses on test set (~18,000)
2. Manually annotate at word/span level
3. Calculate word-level hallucination rate
4. Calculate retrieval coverage

**Your Protocol (Recommended):**
1. **Generate answers** on 1,000-2,000 HotpotQA examples (end-to-end)
2. **Decompose** each answer into atomic facts (HALoGEN methodology)
3. **Verify** each fact using NLI model against retrieved context (automatic, like HALoGEN)
4. **Calculate** all metrics:
   - Atomic Fact Hallucination Rate
   - Faithfulness Score
   - Contradiction Index
   - Retrieval Coverage
5. **Report** with confidence intervals and statistical significance

---

## 6. What You Need to Do

### Immediate Actions:

1. **Run End-to-End Generation:**
   ```bash
   python evaluate_hotpotqa.py --max_examples 1000 --alpha 0.9
   ```
   - This should generate final answers (not just retrieve nodes)
   - Currently you may only have retrieval metrics

2. **Implement Hallucination Metrics:**
   - Atomic Fact Verification (decompose + verify)
   - Faithfulness Score (NLI entailment check)
   - Contradiction Index (NLI contradiction check)
   - Retrieval Coverage (evidence verification)

3. **Evaluate on Generated Answers:**
   - Use the generated answers from step 1
   - Apply hallucination metrics to each answer
   - Aggregate results

### For Paper:

**Report in Methodology Section:**
- "We evaluate hallucination metrics on 1,000 examples from HotpotQA dev set"
- "We use end-to-end evaluation: Query → Retrieval → Generation → Answer → Hallucination Metrics"
- "We follow HALoGEN methodology for atomic fact verification"
- "We use NLI models (DeBERTa-v3-base) for faithfulness and contradiction detection"

**Report in Results Section:**
- Table with all hallucination metrics
- Compare with RAG baselines
- Report confidence intervals

---

## 7. Summary

### Sample Sizes for Hallucination Metrics:

| Metric | Minimum | Recommended | Full |
|--------|---------|-------------|------|
| **HotpotQA** | 1,000 | 2,000 | 7,405 |
| **WikiQuote** | 200 | 500 | Full dataset |

### End-to-End Requirements:

✅ **Must Include:**
- Query → Retrieval → Generation → Answer
- Evaluate hallucination metrics on **generated answers**
- Not just retrieval metrics

❌ **Not Sufficient:**
- Retrieval-only evaluation
- No generation or answer evaluation

### Evaluation Protocol:

1. Generate answers (end-to-end)
2. Decompose into atomic facts/claims
3. Verify using NLI models or automatic verifiers
4. Calculate metrics
5. Aggregate and report

### Key Points:

- **HALoGEN**: 10,923 prompts, automatic verification, end-to-end
- **RAGTruth**: ~18,000 responses, manual annotation, end-to-end
- **Faithfulness**: 500-2,000 examples, NLI models, end-to-end
- **Your Paper**: 1,000-2,000 examples, NLI models, end-to-end (recommended)

---

**Status**: You need **end-to-end evaluation** (with generated answers) on **1,000-2,000 examples** to evaluate hallucination metrics properly, following HALoGEN/RAGTruth methodologies.
