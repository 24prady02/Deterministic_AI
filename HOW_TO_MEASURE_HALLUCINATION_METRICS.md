# How to Measure Hallucination Metrics: Complete Implementation Guide

This document provides step-by-step processes for measuring each hallucination metric, based on established methodologies from published papers and practical implementation details.

---

## 1. Atomic Fact Verification Rate (HALoGEN Framework)

### Process Overview:
1. **Decompose** generated answer into atomic factual units
2. **Extract** each atomic fact
3. **Verify** each fact against retrieved context
4. **Calculate** hallucination rate

### Step-by-Step Implementation:

#### Step 1: Atomic Fact Decomposition

```python
import spacy
from typing import List, Dict

def decompose_into_atomic_facts(answer: str) -> List[Dict]:
    """
    Decompose answer into atomic factual units.
    Each atomic fact should be a single, verifiable claim.
    
    Returns: List of atomic facts with metadata
    """
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(answer)
    
    atomic_facts = []
    
    # Method 1: Sentence-level (simple)
    sentences = [sent.text.strip() for sent in doc.sents]
    
    # Method 2: Clause-level (more granular - recommended)
    for sent in doc.sents:
        # Extract main clauses
        for token in sent:
            if token.dep_ == "ROOT":  # Root of sentence
                # Extract subject-verb-object triplets
                subject = [t.text for t in token.lefts if t.dep_ == "nsubj"]
                verb = token.text
                obj = [t.text for t in token.rights if t.dep_ in ["dobj", "pobj"]]
                
                if subject and verb:
                    fact = {
                        'text': f"{' '.join(subject)} {verb} {' '.join(obj)}".strip(),
                        'subject': ' '.join(subject),
                        'verb': verb,
                        'object': ' '.join(obj) if obj else None,
                        'sentence': sent.text
                    }
                    atomic_facts.append(fact)
    
    return atomic_facts
```

#### Step 2: Fact Verification Against Retrieved Context

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

class FactVerifier:
    def __init__(self):
        # Use NLI (Natural Language Inference) model
        self.model_name = "microsoft/deberta-v3-base"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()
    
    def verify_fact(
        self, 
        atomic_fact: str, 
        retrieved_context: List[str]
    ) -> Dict:
        """
        Verify if atomic fact is supported by retrieved context.
        
        Returns: {
            'verified': bool,
            'confidence': float,
            'supporting_evidence': str or None
        }
        """
        best_evidence = None
        max_entailment_score = 0.0
        
        # Check against each retrieved context chunk
        for context_chunk in retrieved_context:
            # Use NLI to check if context entails the fact
            inputs = self.tokenizer(
                context_chunk,
                atomic_fact,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                
                # Label 0 = entailment, 1 = neutral, 2 = contradiction
                entailment_prob = probs[0][0].item()
                
                if entailment_prob > max_entailment_score:
                    max_entailment_score = entailment_prob
                    best_evidence = context_chunk
        
        # Threshold: > 0.5 for entailment = verified
        verified = max_entailment_score > 0.5
        
        return {
            'verified': verified,
            'confidence': max_entailment_score,
            'supporting_evidence': best_evidence if verified else None
        }
```

#### Step 3: Calculate Hallucination Rate

```python
def calculate_atomic_fact_verification_rate(
    answer: str,
    retrieved_context: List[str]
) -> Dict:
    """
    Calculate Atomic Fact Verification Rate (HALoGEN metric).
    
    Returns: {
        'total_facts': int,
        'verified_facts': int,
        'unverified_facts': int,
        'hallucination_rate': float,
        'fact_details': List[Dict]
    }
    """
    # Step 1: Decompose into atomic facts
    atomic_facts = decompose_into_atomic_facts(answer)
    
    # Step 2: Verify each fact
    verifier = FactVerifier()
    fact_details = []
    verified_count = 0
    
    for fact in atomic_facts:
        result = verifier.verify_fact(fact['text'], retrieved_context)
        
        fact_detail = {
            'fact': fact['text'],
            'verified': result['verified'],
            'confidence': result['confidence'],
            'evidence': result['supporting_evidence']
        }
        fact_details.append(fact_detail)
        
        if result['verified']:
            verified_count += 1
    
    total_facts = len(atomic_facts)
    unverified_count = total_facts - verified_count
    hallucination_rate = unverified_count / total_facts if total_facts > 0 else 0.0
    
    return {
        'total_facts': total_facts,
        'verified_facts': verified_count,
        'unverified_facts': unverified_count,
        'hallucination_rate': hallucination_rate,
        'fact_details': fact_details
    }
```

---

## 2. Faithfulness Score (Standard Metric)

### Process Overview:
1. **Extract claims** from generated answer
2. **Check consistency** with retrieved context
3. **Calculate** faithfulness score

### Implementation:

```python
def calculate_faithfulness_score(
    answer: str,
    retrieved_context: List[str]
) -> Dict:
    """
    Calculate Faithfulness Score (factual consistency metric).
    
    Process:
    1. Extract all claims from answer
    2. For each claim, check if it's consistent with retrieved context
    3. Faithfulness = (consistent claims) / (total claims)
    """
    # Extract claims (similar to atomic facts, but can be broader)
    claims = extract_claims(answer)  # Use same decomposition as above
    
    verifier = FactVerifier()
    consistent_count = 0
    inconsistent_count = 0
    
    claim_results = []
    
    for claim in claims:
        # Check if claim is supported (entailed) by context
        result = verifier.verify_fact(claim, retrieved_context)
        
        if result['verified']:
            consistent_count += 1
        else:
            inconsistent_count += 1
        
        claim_results.append({
            'claim': claim,
            'consistent': result['verified'],
            'confidence': result['confidence']
        })
    
    total_claims = len(claims)
    faithfulness_score = consistent_count / total_claims if total_claims > 0 else 0.0
    
    return {
        'faithfulness_score': faithfulness_score,
        'total_claims': total_claims,
        'consistent_claims': consistent_count,
        'inconsistent_claims': inconsistent_count,
        'claim_results': claim_results
    }
```

---

## 3. Contradiction Index (CI)

### Process Overview:
1. **Extract claims** from answer
2. **Check pairs** of claims for contradictions
3. **Use NLI** to detect contradiction
4. **Calculate** contradiction index

### Implementation (Already in Your Codebase):

```python
# From src/metrics.py - Your existing implementation

def compute_CI(
    self,
    generated_answers: List[str],
    retrieved_facts: List[List[str]]
) -> float:
    """
    Metric: Contradiction Index (CI)
    
    Process:
    1. Extract claims from each answer
    2. For each claim, check if it contradicts any retrieved fact
    3. CI = (contradictory_claims / total_claims) * 100
    """
    contradictions = 0
    total_claims = 0
    
    for answer, facts in zip(generated_answers, retrieved_facts):
        claims = self.extract_claims(answer)
        total_claims += len(claims)
        
        for claim in claims:
            # Skip unverified markers
            if "[UNVERIFIED]" in claim or "[REPAIRED]" in claim:
                continue
            
            # Check against each fact using NLI
            for fact in facts:
                if self.check_contradiction_nli(fact, claim):
                    contradictions += 1
                    break
    
    if total_claims == 0:
        return 0.0
    
    ci = (contradictions / total_claims) * 100
    return ci

def check_contradiction_nli(self, fact: str, claim: str) -> bool:
    """
    Check if claim contradicts fact using NLI model.
    
    Process:
    1. Use NLI model (DeBERTa-v3-base)
    2. Input: (fact, claim) as premise and hypothesis
    3. Check if label = "contradiction" (label 2)
    """
    inputs = self.nli_tokenizer(
        fact,
        claim,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    ).to(self.device)
    
    with torch.no_grad():
        outputs = self.nli_model(**inputs)
        logits = outputs.logits
        predicted_label = torch.argmax(logits, dim=1).item()
        
        return predicted_label == 2  # Contradiction label
```

---

## 4. Retrieval Coverage (RAGTruth Framework)

### Process Overview:
1. **Extract claims** from generated answer
2. **For each claim**, check if supporting evidence exists in retrieved context
3. **Calculate** coverage percentage

### Implementation:

```python
def calculate_retrieval_coverage(
    answer: str,
    retrieved_context: List[str]
) -> Dict:
    """
    Calculate Retrieval Coverage (RAGTruth metric).
    
    Process:
    1. Extract all claims from answer
    2. For each claim, check if there's supporting evidence in retrieved context
    3. Coverage = (claims with evidence) / (total claims)
    """
    claims = extract_claims(answer)
    verifier = FactVerifier()
    
    claims_with_evidence = 0
    claims_without_evidence = 0
    
    coverage_details = []
    
    for claim in claims:
        result = verifier.verify_fact(claim, retrieved_context)
        
        if result['verified'] and result['supporting_evidence']:
            claims_with_evidence += 1
        else:
            claims_without_evidence += 1
        
        coverage_details.append({
            'claim': claim,
            'has_evidence': result['verified'] and result['supporting_evidence'] is not None,
            'evidence': result['supporting_evidence']
        })
    
    total_claims = len(claims)
    retrieval_coverage = claims_with_evidence / total_claims if total_claims > 0 else 0.0
    
    return {
        'retrieval_coverage': retrieval_coverage,
        'total_claims': total_claims,
        'claims_with_evidence': claims_with_evidence,
        'claims_without_evidence': claims_without_evidence,
        'coverage_details': coverage_details
    }
```

---

## 5. Determinism Adherence Score (DAS) - Your Metric

### Process Overview:
1. **Run same query** multiple times (N times)
2. **Generate answers** for each run
3. **Compare answers** across runs
4. **Calculate** consistency score

### Implementation (From Your Codebase):

```python
# From src/metrics.py

def compute_DAS(
    self,
    query: str,
    num_runs: int = 10
) -> float:
    """
    Calculate Determinism Adherence Score (DAS).
    
    Process:
    1. Run same query N times (with same alpha > 0.7 for determinism)
    2. Generate answer for each run
    3. Compare answers using similarity (token overlap, semantic similarity)
    4. DAS = average similarity to most common answer
    """
    answers = []
    
    # Run query N times
    for i in range(num_runs):
        # Your retrieval + generation pipeline
        retrieved_nodes, _ = self.retriever.retrieve(query)
        answer, _ = self.generator.generate_with_repair(
            question=query,
            retrieved_node_indices=retrieved_nodes,
            # ... other params
        )
        answers.append(answer)
    
    # Find most common answer (mode)
    from collections import Counter
    answer_counts = Counter(answers)
    most_common_answer = answer_counts.most_common(1)[0][0]
    
    # Calculate similarity to most common answer
    similarities = []
    for answer in answers:
        # Use token-level F1 or semantic similarity
        similarity = self.token_f1(answer, most_common_answer)
        # Or use semantic similarity:
        # similarity = self.semantic_similarity(answer, most_common_answer)
        similarities.append(similarity)
    
    # DAS = average similarity
    das = sum(similarities) / len(similarities) if similarities else 0.0
    
    return das
```

---

## 6. Multi-Hop Success Rate (MHS) - Your Metric

### Process Overview:
1. **Classify questions** as single-hop vs multi-hop
2. **Evaluate answers** separately for each type
3. **Calculate** success rate for multi-hop questions

### Implementation:

```python
def calculate_multi_hop_success_rate(
    questions: List[str],
    answers: List[str],
    gold_answers: List[str],
    question_types: List[str]  # 'single-hop' or 'multi-hop'
) -> Dict:
    """
    Calculate Multi-Hop Success Rate (MHS).
    
    Process:
    1. Separate questions into single-hop and multi-hop
    2. Evaluate accuracy for each type
    3. MHS = (correct multi-hop answers) / (total multi-hop questions)
    """
    multi_hop_questions = []
    multi_hop_answers = []
    multi_hop_gold = []
    
    single_hop_questions = []
    single_hop_answers = []
    single_hop_gold = []
    
    # Separate by question type
    for q, a, g, qtype in zip(questions, answers, gold_answers, question_types):
        if qtype == 'multi-hop':
            multi_hop_questions.append(q)
            multi_hop_answers.append(a)
            multi_hop_gold.append(g)
        else:
            single_hop_questions.append(q)
            single_hop_answers.append(a)
            single_hop_gold.append(g)
    
    # Evaluate multi-hop accuracy
    multi_hop_correct = 0
    for pred, gold in zip(multi_hop_answers, multi_hop_gold):
        if self.exact_match(pred, gold):
            multi_hop_correct += 1
    
    total_multi_hop = len(multi_hop_questions)
    mhs = multi_hop_correct / total_multi_hop if total_multi_hop > 0 else 0.0
    
    # Also calculate single-hop for comparison
    single_hop_correct = 0
    for pred, gold in zip(single_hop_answers, single_hop_gold):
        if self.exact_match(pred, gold):
            single_hop_correct += 1
    
    total_single_hop = len(single_hop_questions)
    shs = single_hop_correct / total_single_hop if total_single_hop > 0 else 0.0
    
    return {
        'multi_hop_success_rate': mhs,
        'single_hop_success_rate': shs,
        'total_multi_hop': total_multi_hop,
        'total_single_hop': total_single_hop,
        'multi_hop_correct': multi_hop_correct,
        'single_hop_correct': single_hop_correct
    }
```

---

## Complete Evaluation Pipeline

### Putting It All Together:

```python
class HallucinationEvaluator:
    """
    Complete evaluation pipeline for all hallucination metrics.
    """
    
    def __init__(self):
        self.fact_verifier = FactVerifier()
        self.nli_model = self._load_nli_model()
        # ... other models
    
    def evaluate_complete(
        self,
        query: str,
        generated_answer: str,
        retrieved_context: List[str],
        gold_answer: str = None,
        question_type: str = None
    ) -> Dict:
        """
        Evaluate all metrics for a single query-answer pair.
        """
        results = {}
        
        # 1. Atomic Fact Verification Rate
        results['atomic_fact_verification'] = calculate_atomic_fact_verification_rate(
            generated_answer, retrieved_context
        )
        
        # 2. Faithfulness Score
        results['faithfulness'] = calculate_faithfulness_score(
            generated_answer, retrieved_context
        )
        
        # 3. Contradiction Index
        results['contradiction_index'] = self.compute_CI(
            [generated_answer], [retrieved_context]
        )
        
        # 4. Retrieval Coverage
        results['retrieval_coverage'] = calculate_retrieval_coverage(
            generated_answer, retrieved_context
        )
        
        # 5. DAS (if multiple runs available)
        # results['das'] = self.compute_DAS(query, num_runs=10)
        
        # 6. MHS (if gold answer and question type available)
        if gold_answer and question_type:
            results['multi_hop_success'] = self._check_multi_hop_success(
                generated_answer, gold_answer, question_type
            )
        
        return results
    
    def evaluate_batch(
        self,
        queries: List[str],
        answers: List[str],
        retrieved_contexts: List[List[str]],
        gold_answers: List[str] = None,
        question_types: List[str] = None
    ) -> Dict:
        """
        Evaluate all metrics for a batch of examples.
        """
        all_results = []
        
        for i, (query, answer, context) in enumerate(zip(queries, answers, retrieved_contexts)):
            gold = gold_answers[i] if gold_answers else None
            qtype = question_types[i] if question_types else None
            
            result = self.evaluate_complete(query, answer, context, gold, qtype)
            all_results.append(result)
        
        # Aggregate results
        aggregated = {
            'avg_atomic_fact_hr': np.mean([r['atomic_fact_verification']['hallucination_rate'] 
                                           for r in all_results]),
            'avg_faithfulness': np.mean([r['faithfulness']['faithfulness_score'] 
                                        for r in all_results]),
            'avg_contradiction_index': np.mean([r['contradiction_index'] 
                                               for r in all_results]),
            'avg_retrieval_coverage': np.mean([r['retrieval_coverage']['retrieval_coverage'] 
                                              for r in all_results]),
            'total_examples': len(all_results)
        }
        
        return {
            'individual_results': all_results,
            'aggregated': aggregated
        }
```

---

## Tools and Models Needed

### Required Libraries:
```python
# Core NLP
import spacy
spacy.load("en_core_web_sm")  # For dependency parsing

# Transformers for NLI
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Models:
# - microsoft/deberta-v3-base (for NLI/contradiction detection)
# - Or: roberta-large-mnli
# - Or: facebook/bart-large-mnli
```

### Installation:
```bash
pip install spacy transformers torch
python -m spacy download en_core_web_sm
```

---

## Summary: Measurement Process Flow

```
1. Generate Answer
   ↓
2. Retrieve Context (from your Hopfield system)
   ↓
3. Extract Claims/Facts (dependency parsing, NER)
   ↓
4. Verify Each Claim (NLI model: entailment check)
   ↓
5. Calculate Metrics:
   - Atomic Fact HR = (unverified facts) / (total facts)
   - Faithfulness = (consistent claims) / (total claims)
   - CI = (contradictory claims) / (total claims)
   - Retrieval Coverage = (claims with evidence) / (total claims)
   - DAS = (run N times, measure consistency)
   - MHS = (correct multi-hop) / (total multi-hop)
```

---

## Key Points:

1. **Atomic Fact Decomposition**: Use dependency parsing to extract subject-verb-object triplets
2. **Verification**: Use NLI models (DeBERTa, RoBERTa-MNLI) to check entailment
3. **Contradiction Detection**: Use NLI model with contradiction label
4. **Batch Processing**: Evaluate on multiple examples and aggregate
5. **Reproducibility**: Use fixed random seeds, deterministic models

This process ensures your metrics are measured consistently and comparably to published work!
