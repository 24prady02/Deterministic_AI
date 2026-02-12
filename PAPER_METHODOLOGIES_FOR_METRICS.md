# Research Methodologies for Measuring Hallucination Metrics (From Published Papers)

This document summarizes the **actual methodologies** used in published papers to measure hallucination metrics, as described in their research.

---

## 1. HALoGEN Framework (ACL 2025) - Atomic Fact Verification

### Methodology Description:

**Paper**: "HALoGEN: Fantastic LLM Hallucinations and Where to Find Them" (ACL 2025)

**Process**:

1. **Atomic Unit Decomposition**:
   - Decompose LLM generations into **atomic units** (individual factual claims)
   - Task-specific decomposition:
     - **Programming tasks**: Each code statement is an atomic unit
     - **Scientific attribution**: Each citation claim is an atomic unit
     - **Summarization**: Each factual statement is an atomic unit

2. **Verification Against Knowledge Sources**:
   - For each atomic unit, verify against **high-quality knowledge sources**
   - Use **automatic high-precision verifiers** specific to each domain:
     - Programming: Code execution, syntax checking
     - Scientific: Literature databases, citation verification
     - General: External knowledge bases, fact-checking APIs

3. **Hallucination Classification**:
   - Classify each unverified atomic unit into error types:
     - **Type A**: Incorrect recollection of training data
     - **Type B**: Incorrect knowledge already in training data
     - **Type C**: Complete fabrication

4. **Metric Calculation**:
   - `Hallucination Rate = (Unverified Atomic Facts) / (Total Atomic Facts)`
   - Report separately for each error type (Type A, B, C)

**Scale**: Evaluated ~150,000 generations from 14 language models across 9 domains

**Key Feature**: Uses **automatic verifiers** rather than manual annotation, enabling large-scale evaluation

---

## 2. RAGTruth Framework (2024) - Word-Level Hallucination Detection

### Methodology Description:

**Paper**: "A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models"

**Process**:

1. **Dataset Creation**:
   - Generate ~18,000 naturally generated RAG responses from diverse LLMs
   - Use standard RAG pipeline: retrieval + generation

2. **Word-Level Annotation**:
   - **Manual annotation** at word level (not sentence level)
   - Annotators label each word/span as:
     - Hallucinated
     - Not hallucinated
   - Include **hallucination intensity** annotations (None, Low, Medium, High)

3. **Retrieval Coverage Measurement**:
   - For each claim in generated answer:
     - Check if supporting evidence exists in retrieved context
     - Verify using NLI (Natural Language Inference) models
   - `Retrieval Coverage = (Claims with Evidence) / (Total Claims)`

4. **Metric Calculation**:
   - Word-level hallucination rate
   - Intensity-weighted hallucination rate
   - Retrieval coverage percentage

**Key Feature**: **Manual word-level annotations** provide high-quality ground truth for training/evaluating hallucination detection models

---

## 3. Faithfulness Score (Standard Metric) - NLI-Based Approach

### Methodology Description:

**Common across multiple papers** (e.g., "Faithfulness in Chain-of-Thought Reasoning", "Evaluating the Faithfulness of RAG Systems")

**Process**:

1. **Claim Extraction**:
   - Extract all factual claims from generated answer
   - Can be sentence-level or clause-level

2. **Entailment Checking**:
   - For each claim, use **Natural Language Inference (NLI) model** to check:
     - Does retrieved context **entail** the claim? (Label: ENTAILMENT)
     - Is the claim **contradicted** by context? (Label: CONTRADICTION)
     - Is the claim **neutral** (not supported)? (Label: NEUTRAL)

3. **Model Used**:
   - Typically: RoBERTa-MNLI, DeBERTa-v3-base, or BART-large-MNLI
   - These are pre-trained on MultiNLI/SNLI datasets

4. **Metric Calculation**:
   - `Faithfulness = (Claims with ENTAILMENT label) / (Total Claims)`
   - Or: `Faithfulness = (Consistent Claims) / (Total Claims)`

**Key Feature**: Uses **pre-trained NLI models** for automatic verification, no manual annotation needed

---

## 4. HALT Framework - Latent Representation Probing

### Methodology Description:

**Paper**: "HALT: Hallucination Assessment via Latent Testing"

**Process**:

1. **Probe Training**:
   - Train **lightweight residual probes** on intermediate hidden states
   - Probes read hallucination risk from question token representations at different layers
   - Extract **epistemic signals** (uncertainty signals) from hidden states

2. **Hallucination Detection**:
   - Probe detects uncertainty signals that are **attenuated in final decoding stage**
   - Measures hallucination probability **in parallel with inference** (near-zero latency)

3. **Metrics**:
   - **AUROC** (Area Under Receiver Operating Characteristic)
   - **AURAC** (Area Under Rank-Based Accuracy Curve)

4. **Evaluation**:
   - Test across multiple QA benchmarks
   - Evaluate across different LLM families

**Key Feature**: **No generation needed** - detects hallucination risk from hidden states before decoding

---

## 5. Contradiction Detection (Fact-Checking Literature)

### Methodology Description:

**Common in fact-checking and contradiction detection papers**

**Process**:

1. **Claim Pair Extraction**:
   - Extract all claim pairs from generated answer
   - Or: Extract claims and compare against retrieved facts

2. **Contradiction Detection**:
   - Use **NLI model** to detect contradiction:
     - Input: (Fact, Claim) as premise and hypothesis
     - Check if label = "CONTRADICTION" (Label 2 in 3-class NLI)

3. **Alternative Methods**:
   - **Lexical methods**: Check for negation words, antonym pairs
   - **Semantic methods**: Use sentence embeddings, check cosine similarity
   - **NLI methods**: Use trained NLI models (most accurate)

4. **Metric Calculation**:
   - `Contradiction Index = (Contradictory Claim Pairs) / (Total Claim Pairs) × 100`

**Key Feature**: Uses **NLI models** trained on contradiction detection tasks

---

## 6. Retrieval-Augmented Evaluation (HaluBench)

### Methodology Description:

**Paper**: "HaluBench: A Large-Scale Hallucination Evaluation Benchmark"

**Process**:

1. **Retrieval Quality Metrics**:
   - **MAP** (Mean Average Precision): Measures ranking quality of retrieved documents
   - **NDCG** (Normalized Discounted Cumulative Gain): Evaluates relevance ranking
   - Focus on **top-3 retrieved documents** relevance

2. **LLM Output Quality**:
   - **Accuracy**: Compare against ground truth answers
   - **Hallucination Rate**: Proportion of false/unsupported claims
   - **Rejection Rate**: Model's refusal to answer when uncertain

3. **Evaluation Protocol**:
   - Generate answers using RAG pipeline
   - Evaluate retrieval quality (MAP, NDCG)
   - Evaluate answer quality (accuracy, hallucination rate)
   - Compare against ground truth statements

**Key Feature**: **Two-stage evaluation**: retrieval quality + generation quality

---

## 7. Merlin-Arthur Protocol (Evidence-Based Verification)

### Methodology Description:

**Paper**: "Merlin-Arthur: Evidence-Based Grounding for LLMs"

**Process**:

1. **Interactive Proof System**:
   - **Merlin** (helpful): Provides correct evidence
   - **Morgana** (adversarial): Provides misleading evidence
   - **Arthur** (generator LLM): Receives questions with evidence from both

2. **Evidence Grounding**:
   - Use **linear-time XAI methods** to identify which evidence is most influential
   - Measure whether answers rely on correct evidence (Merlin) or misleading evidence (Morgana)

3. **Metrics**:
   - **Explained Information Fraction (EIF)**: Normalizes mutual-information guarantees relative to model capacity
   - **Groundedness**: Answers rely on provided evidence
   - **Completeness**: All relevant evidence is used
   - **Soundness**: No reliance on misleading evidence
   - **Reject Behavior**: Model rejects when evidence is insufficient

**Key Feature**: **Adversarial evaluation** - tests if model can distinguish helpful vs. misleading evidence

---

## Summary: Common Methodological Patterns

### Pattern 1: Decomposition + Verification
- **HALoGEN**: Atomic fact decomposition → Verify against knowledge sources
- **RAGTruth**: Word-level decomposition → Manual annotation
- **Faithfulness**: Claim extraction → NLI entailment checking

### Pattern 2: NLI-Based Verification
- **Faithfulness Score**: NLI model (entailment check)
- **Contradiction Index**: NLI model (contradiction detection)
- **Retrieval Coverage**: NLI model (evidence verification)

### Pattern 3: Automatic vs. Manual
- **Automatic**: HALoGEN (automatic verifiers), Faithfulness (NLI models), HALT (probes)
- **Manual**: RAGTruth (word-level annotations)

### Pattern 4: Multi-Stage Evaluation
- **HaluBench**: Retrieval quality (MAP, NDCG) + Generation quality (accuracy, hallucination rate)
- **Merlin-Arthur**: Evidence grounding + Answer quality

---

## Key Takeaways for Your Paper

1. **Use Established Methodologies**:
   - Atomic fact decomposition (HALoGEN)
   - NLI-based verification (Faithfulness, Contradiction)
   - Retrieval coverage (RAGTruth)

2. **Cite Methodology Sources**:
   - HALoGEN for atomic fact verification methodology
   - RAGTruth for retrieval coverage methodology
   - Standard NLI papers for faithfulness methodology

3. **Combine Approaches**:
   - Use automatic methods (NLI) for scalability
   - Use your energy-based contradiction detection as novel contribution
   - Report both automatic and manual verification where possible

4. **Report Methodology Clearly**:
   - Describe decomposition process
   - Specify verification method (NLI model, manual, etc.)
   - Report inter-annotator agreement if using manual annotation
   - Report model accuracy if using automatic methods

---

## Citations to Include

1. **HALoGEN**: "HALoGEN: Fantastic LLM Hallucinations and Where to Find Them" (ACL 2025) - Atomic fact verification methodology
2. **RAGTruth**: "A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models" (2024) - Word-level annotation and retrieval coverage
3. **Faithfulness**: Multiple papers on faithfulness evaluation - NLI-based approach
4. **HALT**: "HALT: Hallucination Assessment via Latent Testing" - Latent probing methodology
5. **HaluBench**: "HaluBench: A Large-Scale Hallucination Evaluation Benchmark" - Retrieval + generation evaluation
6. **Merlin-Arthur**: "Merlin-Arthur: Evidence-Based Grounding for LLMs" - Evidence-based verification
