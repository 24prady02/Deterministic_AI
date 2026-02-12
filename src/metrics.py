"""
Evaluation Metrics for Deterministic AI Architecture
"""
import numpy as np
from typing import List, Dict, Tuple, Set
from collections import Counter
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import scipy.stats as stats


class HotpotQAMetrics:
    """Standard HotpotQA evaluation metrics"""
    
    @staticmethod
    def exact_match(predicted: str, gold: str) -> bool:
        """Exact match (case-insensitive)"""
        pred_normalized = predicted.lower().strip()
        gold_normalized = gold.lower().strip()
        return pred_normalized == gold_normalized
    
    @staticmethod
    def token_f1(predicted: str, gold: str) -> float:
        """Token-level F1 score"""
        pred_tokens = predicted.lower().split()
        gold_tokens = gold.lower().split()
        
        if len(gold_tokens) == 0:
            return 1.0 if len(pred_tokens) == 0 else 0.0
        
        # Count overlaps
        pred_counter = Counter(pred_tokens)
        gold_counter = Counter(gold_tokens)
        
        common = sum((pred_counter & gold_counter).values())
        
        if common == 0:
            return 0.0
        
        precision = common / len(pred_tokens) if len(pred_tokens) > 0 else 0.0
        recall = common / len(gold_tokens) if len(gold_tokens) > 0 else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * precision * recall / (precision + recall)
        return f1
    
    @staticmethod
    def joint_f1(predicted: str, gold: str, pred_facts: List[str], gold_facts: List[str]) -> float:
        """Joint F1: answer + supporting facts"""
        answer_f1 = HotpotQAMetrics.token_f1(predicted, gold)
        
        # Supporting facts F1
        pred_facts_set = set([f.lower().strip() for f in pred_facts])
        gold_facts_set = set([f.lower().strip() for f in gold_facts])
        
        if len(gold_facts_set) == 0:
            fact_f1 = 1.0 if len(pred_facts_set) == 0 else 0.0
        else:
            common = len(pred_facts_set & gold_facts_set)
            precision = common / len(pred_facts_set) if len(pred_facts_set) > 0 else 0.0
            recall = common / len(gold_facts_set) if len(gold_facts_set) > 0 else 0.0
            fact_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Average
        joint_f1 = (answer_f1 + fact_f1) / 2
        return joint_f1


class DeterminismMetrics:
    """Novel determinism metrics"""
    
    def __init__(self, nli_model_name: str = "microsoft/deberta-v3-base", device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        try:
            self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
            self.nli_model.to(device)
            self.nli_model.eval()
        except Exception as e:
            print(f"Warning: Could not load NLI model. Using heuristics for contradiction detection.")
            self.nli_model = None
            self.nli_tokenizer = None
    
    def jaccard_similarity(self, set1: Set, set2: Set) -> float:
        """Compute Jaccard similarity between two sets"""
        if len(set1) == 0 and len(set2) == 0:
            return 1.0
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0.0
    
    def compute_DAS(
        self,
        queries: List[str],
        retrieval_function,
        alpha_values: List[float],
        num_runs: int = 10
    ) -> Dict[float, float]:
        """
        Metric 1: Determinism Adherence Score (DAS)
        
        Measures consistency across multiple runs
        DAS = 1 - (variance_in_retrieved_facts / total_facts)
        """
        das_scores = {}
        
        for alpha in alpha_values:
            consistency_scores = []
            
            for query in queries:
                # Run retrieval multiple times
                runs = []
                for _ in range(num_runs):
                    retrieved_nodes, _ = retrieval_function(query, alpha=alpha)
                    runs.append(set(retrieved_nodes))
                
                # Compute pairwise Jaccard similarities
                similarities = []
                for i in range(len(runs)):
                    for j in range(i + 1, len(runs)):
                        sim = self.jaccard_similarity(runs[i], runs[j])
                        similarities.append(sim)
                
                if len(similarities) > 0:
                    consistency_scores.append(np.mean(similarities))
            
            # DAS is the mean consistency across queries
            das = np.mean(consistency_scores) if consistency_scores else 0.0
            das_scores[alpha] = das
        
        return das_scores
    
    def check_contradiction_nli(self, fact: str, claim: str) -> bool:
        """Check contradiction using NLI model"""
        if self.nli_model is None:
            # Simple heuristic
            negation_words = ['not', 'no', 'never', 'none', 'cannot']
            fact_lower = fact.lower()
            claim_lower = claim.lower()
            
            fact_has_neg = any(word in fact_lower for word in negation_words)
            claim_has_neg = any(word in claim_lower for word in negation_words)
            
            if fact_has_neg != claim_has_neg:
                fact_words = set(fact_lower.split())
                claim_words = set(claim_lower.split())
                overlap = fact_words.intersection(claim_words)
                if len(overlap) > 3:
                    return True
            
            return False
        
        # Use NLI model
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
            
            return predicted_label == 2  # Contradiction
    
    def extract_claims(self, text: str) -> List[str]:
        """Extract claims from text"""
        import re
        sentences = re.split(r'[.!?]+', text)
        claims = [s.strip() for s in sentences if len(s.strip()) > 10]
        return claims
    
    def compute_CI(
        self,
        generated_answers: List[str],
        retrieved_facts: List[List[str]]
    ) -> float:
        """
        Metric 2: Contradiction Index (CI)
        
        CI = (contradictory_claims / total_claims) * 100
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
                
                # Check against each fact
                for fact in facts:
                    if self.check_contradiction_nli(fact, claim):
                        contradictions += 1
                        break
        
        if total_claims == 0:
            return 0.0
        
        ci = (contradictions / total_claims) * 100
        return ci
    
    def compute_MHC(
        self,
        predictions: List[str],
        gold_answers: List[str],
        question_types: List[str]
    ) -> float:
        """
        Metric 3: Multi-Hop Capability (MHC)
        
        MHC = accuracy_multi_hop - accuracy_single_hop
        """
        multi_hop_preds = []
        multi_hop_golds = []
        single_hop_preds = []
        single_hop_golds = []
        
        for pred, gold, q_type in zip(predictions, gold_answers, question_types):
            if q_type == 'multi-hop':
                multi_hop_preds.append(pred)
                multi_hop_golds.append(gold)
            else:
                single_hop_preds.append(pred)
                single_hop_golds.append(gold)
        
        # Compute accuracies (using EM)
        multi_hop_acc = np.mean([
            HotpotQAMetrics.exact_match(p, g) for p, g in zip(multi_hop_preds, multi_hop_golds)
        ]) if multi_hop_preds else 0.0
        
        single_hop_acc = np.mean([
            HotpotQAMetrics.exact_match(p, g) for p, g in zip(single_hop_preds, single_hop_golds)
        ]) if single_hop_preds else 0.0
        
        mhc = multi_hop_acc - single_hop_acc
        return mhc
    
    def compute_URS(
        self,
        original_graph,
        perturbed_graphs: List,
        evaluation_function
    ) -> float:
        """
        Metric 4: Update Robustness Score (URS)
        
        URS = 1 - (|Δ_accuracy| / |Δ_graph|)
        """
        base_perf = evaluation_function(original_graph)
        robustness_scores = []
        
        for perturbed_graph in perturbed_graphs:
            # Compute graph edit distance (simplified: node/edge difference)
            graph_change = self._compute_graph_edit_distance(original_graph, perturbed_graph)
            new_perf = evaluation_function(perturbed_graph)
            perf_drop = abs(base_perf - new_perf)
            
            if graph_change > 0:
                urs = 1 - (perf_drop / graph_change)
                robustness_scores.append(max(urs, 0))  # Clip at 0
        
        return np.mean(robustness_scores) if robustness_scores else 0.0
    
    def _compute_graph_edit_distance(self, graph1, graph2) -> float:
        """Simplified graph edit distance"""
        # Count node and edge differences
        nodes1 = set(graph1.nodes()) if hasattr(graph1, 'nodes') else set()
        nodes2 = set(graph2.nodes()) if hasattr(graph2, 'nodes') else set()
        
        edges1 = set(graph1.edges()) if hasattr(graph1, 'edges') else set()
        edges2 = set(graph2.edges()) if hasattr(graph2, 'edges') else set()
        
        node_diff = len(nodes1.symmetric_difference(nodes2))
        edge_diff = len(edges1.symmetric_difference(edges2))
        
        # Normalize
        total_nodes = len(nodes1 | nodes2)
        total_edges = len(edges1 | edges2)
        
        if total_nodes == 0 and total_edges == 0:
            return 0.0
        
        normalized_diff = (node_diff / max(total_nodes, 1)) + (edge_diff / max(total_edges, 1))
        return normalized_diff


class StatisticalTesting:
    """Statistical significance testing"""
    
    @staticmethod
    def paired_t_test(scores1: List[float], scores2: List[float]) -> Dict:
        """
        Paired t-test for comparing two methods
        
        Returns:
            Dictionary with t-statistic, p-value, and effect size (Cohen's d)
        """
        if len(scores1) != len(scores2):
            raise ValueError("Scores must have same length for paired test")
        
        differences = [s1 - s2 for s1, s2 in zip(scores1, scores2)]
        t_stat, p_value = stats.ttest_rel(scores1, scores2)
        
        # Cohen's d (effect size)
        mean_diff = np.mean(differences)
        std_diff = np.std(differences, ddof=1)
        cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'cohens_d': cohens_d,
            'mean_difference': mean_diff,
            'significant': p_value < 0.05
        }
    
    @staticmethod
    def confidence_interval(scores: List[float], confidence: float = 0.95) -> Tuple[float, float]:
        """Compute confidence interval"""
        mean = np.mean(scores)
        std = np.std(scores, ddof=1)
        n = len(scores)
        
        # t-distribution critical value
        from scipy.stats import t
        t_critical = t.ppf((1 + confidence) / 2, df=n - 1)
        
        margin = t_critical * (std / np.sqrt(n))
        
        return (mean - margin, mean + margin)


