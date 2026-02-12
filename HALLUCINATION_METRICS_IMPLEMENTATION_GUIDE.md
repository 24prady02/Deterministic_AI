# Recommended Process to Measure Hallucination Metrics in Your System

This guide provides a **concrete, step-by-step process** tailored to your existing architecture for measuring hallucination metrics.

---

## Overview: Your Current System

✅ **What You Already Have:**
- End-to-end generation pipeline (`generate_with_repair`)
- NLI model loaded (`microsoft/deberta-v3-base`)
- Evaluation framework (`evaluate_hotpotqa.py`)
- Contradiction Index computation (partial)

✅ **What You Need to Add:**
- Atomic Fact Verification
- Faithfulness Score
- Complete Retrieval Coverage
- Integration into evaluation pipeline

---

## Recommended Process

### Phase 1: Extend Your Metrics Module

**File: `src/metrics.py`** - Add hallucination metrics class

```python
class HallucinationMetrics:
    """
    Hallucination metrics following HALoGEN and RAGTruth methodologies
    """
    
    def __init__(self, nli_model_name: str = "microsoft/deberta-v3-base", device: str = "cuda"):
        self.device = device
        # Load NLI model (you already have this in ConsistencyRepairLayer)
        self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
        self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
        self.nli_model.to(device)
        self.nli_model.eval()
    
    def decompose_into_atomic_facts(self, answer: str) -> List[str]:
        """
        Decompose answer into atomic factual units (HALoGEN methodology)
        
        Simple approach: sentence-level decomposition
        Advanced: clause-level using dependency parsing
        """
        import re
        # Split by sentences
        sentences = re.split(r'[.!?]+', answer)
        atomic_facts = [s.strip() for s in sentences if len(s.strip()) > 10]
        return atomic_facts
    
    def verify_fact_against_context(
        self, 
        atomic_fact: str, 
        retrieved_context: List[str]
    ) -> Dict:
        """
        Verify if atomic fact is supported by retrieved context (HALoGEN methodology)
        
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
            inputs = self.nli_tokenizer(
                context_chunk,
                atomic_fact,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.nli_model(**inputs)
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
    
    def compute_atomic_fact_verification_rate(
        self,
        answer: str,
        retrieved_context: List[str]
    ) -> Dict:
        """
        Compute Atomic Fact Verification Rate (HALoGEN metric)
        
        Returns: {
            'total_facts': int,
            'verified_facts': int,
            'unverified_facts': int,
            'hallucination_rate': float,
            'fact_details': List[Dict]
        }
        """
        # Step 1: Decompose into atomic facts
        atomic_facts = self.decompose_into_atomic_facts(answer)
        
        # Step 2: Verify each fact
        fact_details = []
        verified_count = 0
        
        for fact in atomic_facts:
            result = self.verify_fact_against_context(fact, retrieved_context)
            
            fact_detail = {
                'fact': fact,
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
    
    def compute_faithfulness_score(
        self,
        answer: str,
        retrieved_context: List[str]
    ) -> Dict:
        """
        Compute Faithfulness Score (standard metric)
        
        Process:
        1. Extract claims from answer
        2. Check if each claim is entailed by retrieved context
        3. Faithfulness = (entailed claims) / (total claims)
        """
        # Extract claims (same as atomic facts for simplicity)
        claims = self.decompose_into_atomic_facts(answer)
        
        consistent_count = 0
        inconsistent_count = 0
        claim_results = []
        
        for claim in claims:
            # Check if claim is supported (entailed) by context
            result = self.verify_fact_against_context(claim, retrieved_context)
            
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
    
    def compute_retrieval_coverage(
        self,
        answer: str,
        retrieved_context: List[str]
    ) -> Dict:
        """
        Compute Retrieval Coverage (RAGTruth metric)
        
        Process:
        1. Extract claims from answer
        2. For each claim, check if supporting evidence exists in retrieved context
        3. Coverage = (claims with evidence) / (total claims)
        """
        claims = self.decompose_into_atomic_facts(answer)
        
        claims_with_evidence = 0
        claims_without_evidence = 0
        coverage_details = []
        
        for claim in claims:
            result = self.verify_fact_against_context(claim, retrieved_context)
            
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

### Phase 2: Integrate into Evaluation Pipeline

**File: `evaluate_hotpotqa.py`** - Modify `evaluate_single_example` method

```python
# Add to imports
from src.metrics import HallucinationMetrics

# In HotpotQAEvaluator.__init__, add:
self.hallucination_metrics = HallucinationMetrics(device=self.device)

# Modify evaluate_single_example to include hallucination metrics:
def evaluate_single_example(
    self,
    example: Dict,
    alpha: Optional[float] = None
) -> Dict:
    """Evaluate a single example with hallucination metrics"""
    # ... existing code for graph encoding, retrieval, generation ...
    
    # After generating answer (line 83-88), add:
    
    # Step 5: Compute hallucination metrics
    retrieved_context = []  # List of retrieved paragraph texts
    for node_idx in retrieved_nodes:
        if node_idx < len(graph_data['node_list']):
            node_id = graph_data['node_list'][node_idx]
            if node_id in node_to_para:
                retrieved_context.append(node_to_para[node_id]['text'])
    
    # Compute all hallucination metrics
    atomic_fact_result = self.hallucination_metrics.compute_atomic_fact_verification_rate(
        answer, retrieved_context
    )
    
    faithfulness_result = self.hallucination_metrics.compute_faithfulness_score(
        answer, retrieved_context
    )
    
    retrieval_coverage_result = self.hallucination_metrics.compute_retrieval_coverage(
        answer, retrieved_context
    )
    
    # Contradiction Index (you already compute this, but ensure it's included)
    ci = self.metrics.compute_CI([answer], [retrieved_context])
    
    return {
        'question': question,
        'predicted_answer': answer,
        'gold_answer': gold_answer,
        'exact_match': em,
        'f1': f1,
        'question_type': question_type,
        'retrieved_nodes': list(retrieved_nodes),
        'retrieved_facts': retrieved_facts,
        
        # Hallucination metrics
        'atomic_fact_hr': atomic_fact_result['hallucination_rate'],
        'atomic_fact_details': atomic_fact_result,
        'faithfulness_score': faithfulness_result['faithfulness_score'],
        'faithfulness_details': faithfulness_result,
        'retrieval_coverage': retrieval_coverage_result['retrieval_coverage'],
        'retrieval_coverage_details': retrieval_coverage_result,
        'contradiction_index': ci,
        
        'retrieval_metadata': retrieval_metadata,
        'generation_metadata': generation_metadata,
        'supporting_facts': supporting_facts
    }
```

---

### Phase 3: Aggregate Results

**File: `evaluate_hotpotqa.py`** - Modify `evaluate_dataset` method

```python
def evaluate_dataset(
    self,
    examples: List[Dict],
    alpha: Optional[float] = None,
    max_examples: Optional[int] = None
) -> Dict:
    """Evaluate on a dataset with hallucination metrics"""
    # ... existing code ...
    
    # After computing existing metrics, add hallucination metric aggregation:
    
    # Aggregate hallucination metrics
    atomic_fact_hrs = [r.get('atomic_fact_hr', 0.0) for r in results]
    faithfulness_scores = [r.get('faithfulness_score', 0.0) for r in results]
    retrieval_coverages = [r.get('retrieval_coverage', 0.0) for r in results]
    contradiction_indices = [r.get('contradiction_index', 0.0) for r in results]
    
    return {
        'exact_match': np.mean(em_scores),
        'f1': np.mean(f1_scores),
        'exact_match_std': np.std(em_scores),
        'f1_std': np.std(f1_scores),
        
        # Hallucination metrics
        'atomic_fact_hr': np.mean(atomic_fact_hrs),
        'atomic_fact_hr_std': np.std(atomic_fact_hrs),
        'faithfulness_score': np.mean(faithfulness_scores),
        'faithfulness_std': np.std(faithfulness_scores),
        'retrieval_coverage': np.mean(retrieval_coverages),
        'retrieval_coverage_std': np.std(retrieval_coverages),
        'contradiction_index': np.mean(contradiction_indices),
        'contradiction_index_std': np.std(contradiction_indices),
        
        # Existing metrics
        'mhc': mhc,
        'ci': ci,  # This is the old CI, keep for compatibility
        'total_examples': len(results),
        'multi_hop_count': len(multi_hop_results),
        'single_hop_count': len(single_hop_results),
        'multi_hop_em': multi_hop_em,
        'single_hop_em': single_hop_em
    }
```

---

## Step-by-Step Implementation Process

### Step 1: Add HallucinationMetrics Class (30 minutes)

1. Open `src/metrics.py`
2. Add the `HallucinationMetrics` class (code above)
3. Test with a single example:
   ```python
   from src.metrics import HallucinationMetrics
   hm = HallucinationMetrics()
   result = hm.compute_atomic_fact_verification_rate(
       "Albert Einstein was born in Germany.",
       ["Albert Einstein was born in Ulm, Germany in 1879."]
   )
   print(result)
   ```

### Step 2: Integrate into Evaluation (20 minutes)

1. Open `evaluate_hotpotqa.py`
2. Add `HallucinationMetrics` initialization in `__init__`
3. Modify `evaluate_single_example` to compute hallucination metrics
4. Modify `evaluate_dataset` to aggregate hallucination metrics

### Step 3: Run Evaluation (1-2 hours)

```bash
# Run on 1,000 examples with hallucination metrics
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --alpha 0.9 \
  --output_dir ./results
```

### Step 4: Analyze Results

The results will include:
- `atomic_fact_hr`: Hallucination rate (lower is better, target: < 5%)
- `faithfulness_score`: Faithfulness (higher is better, target: > 95%)
- `retrieval_coverage`: Coverage (higher is better, target: > 95%)
- `contradiction_index`: CI (lower is better, target: < 5%)

---

## Complete Evaluation Command

```bash
# Full evaluation with all metrics
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --alpha 0.9 \
  --compute_das \
  --compare_baselines \
  --output_format json
```

**Output will include:**
- Standard metrics: EM, F1, Recall, Precision
- Hallucination metrics: Atomic Fact HR, Faithfulness, Retrieval Coverage, CI
- Determinism metrics: DAS
- Multi-hop metrics: MHC

---

## Expected Results Format

```json
{
  "exact_match": 0.785,
  "f1": 0.880,
  "atomic_fact_hr": 0.042,  // 4.2% hallucination rate
  "faithfulness_score": 0.958,  // 95.8% faithfulness
  "retrieval_coverage": 0.951,  // 95.1% coverage
  "contradiction_index": 4.2,  // 4.2% contradictions
  "das": 0.92,
  "mhc": 0.28,
  "total_examples": 1000
}
```

---

## Summary: Recommended Process

1. ✅ **Add `HallucinationMetrics` class** to `src/metrics.py` (30 min)
2. ✅ **Integrate into `evaluate_hotpotqa.py`** (20 min)
3. ✅ **Run evaluation** on 1,000 examples (1-2 hours)
4. ✅ **Analyze results** and report in paper

**Total Time:** ~2-3 hours to implement and run

**Sample Size:** 1,000 examples (minimum for publication)

**End-to-End:** Yes - evaluates generated answers, not just retrieval

This process follows HALoGEN and RAGTruth methodologies while integrating seamlessly with your existing codebase!
