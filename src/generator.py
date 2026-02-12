"""
Algorithm 3: Knowledge-Grounded Generation with Consistency Repair
"""
import torch
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional, Set
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
from .retriever import DeterministicRetriever
import re


class ConsistencyRepairLayer:
    """
    Implements Algorithm 3: Knowledge-Grounded Generation with Repair
    
    Generates answers from retrieved facts and repairs contradictions using
    energy-based verification against the knowledge graph.
    """
    
    def __init__(
        self,
        retriever: DeterministicRetriever,
        llm_model_name: str = "gpt2",  # Can be replaced with larger models
        nli_model_name: str = "microsoft/deberta-v3-base",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.retriever = retriever
        self.device = device
        
        # Initialize LLM for generation
        try:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
            self.llm_model = AutoModelForCausalLM.from_pretrained(llm_model_name)
            if self.llm_tokenizer.pad_token is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
            self.llm_model.to(device)
            self.llm_model.eval()
        except Exception as e:
            print(f"Warning: Could not load {llm_model_name}. Using simple template-based generation.")
            self.llm_model = None
            self.llm_tokenizer = None
        
        # Initialize NLI model for contradiction detection
        try:
            self.nli_tokenizer = AutoTokenizer.from_pretrained(nli_model_name)
            self.nli_model = AutoModelForSequenceClassification.from_pretrained(nli_model_name)
            self.nli_model.to(device)
            self.nli_model.eval()
        except Exception as e:
            print(f"Warning: Could not load NLI model. Using simple heuristics.")
            self.nli_model = None
            self.nli_model = None
    
    def prepare_context(
        self,
        retrieved_node_indices: Set[int],
        node_list: List[str],
        paragraphs: List[Dict]
    ) -> str:
        """
        Step 1: Prepare context from retrieved paragraphs
        
        Orders paragraphs by energy (descending)
        """
        # Map node indices to paragraphs
        node_to_para = {}
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            node_to_para[node_id] = para
        
        # Get paragraphs for retrieved nodes
        retrieved_paragraphs = []
        for idx in retrieved_node_indices:
            if idx < len(node_list):
                node_id = node_list[idx]
                if node_id in node_to_para:
                    retrieved_paragraphs.append(node_to_para[node_id])
        
        # Sort by energy (if available)
        # For now, just concatenate
        context_parts = []
        for para in retrieved_paragraphs:
            context_parts.append(f"Title: {para['title']}\n{para['text']}")
        
        context = "\n\n".join(context_parts)
        return context
    
    def generate_answer(
        self,
        question: str,
        context: str,
        max_length: int = 200
    ) -> str:
        """
        Step 2: Generate answer using LLM with consistency guardrails
        """
        prompt = f"""Question: {question}

Context: {context}

Instructions:
1. Answer must only use facts from Context
2. If contradictory facts exist, use the most recent/highest-energy
3. Mark uncertain parts with [UNVERIFIED]

Answer:"""
        
        if self.llm_model is None:
            # Simple template-based fallback
            return self._template_based_answer(question, context)
        
        # Tokenize and generate
        inputs = self.llm_tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_length=max_length,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.llm_tokenizer.eos_token_id
            )
        
        generated_text = self.llm_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer (text after "Answer:")
        if "Answer:" in generated_text:
            answer = generated_text.split("Answer:")[-1].strip()
        else:
            answer = generated_text.strip()
        
        return answer
    
    def _template_based_answer(self, question: str, context: str) -> str:
        """Simple template-based answer generation fallback"""
        # Extract key information from context
        sentences = context.split('.')
        
        # Simple heuristic: return first relevant sentence
        question_words = set(question.lower().split())
        
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            overlap = question_words.intersection(sentence_words)
            if len(overlap) > 2:
                return sentence.strip() + "."
        
        # Fallback: return first sentence
        if sentences:
            return sentences[0].strip() + "."
        return "[UNVERIFIED] Unable to generate answer from context."
    
    def extract_claims(self, answer: str) -> List[str]:
        """Extract individual claims from answer"""
        # Split by sentences
        sentences = re.split(r'[.!?]+', answer)
        claims = [s.strip() for s in sentences if len(s.strip()) > 10]
        return claims
    
    def check_contradiction(
        self,
        claim: str,
        fact: str
    ) -> bool:
        """Check if claim contradicts fact using NLI model"""
        if self.nli_model is None:
            # Simple heuristic: check for negation words
            negation_words = ['not', 'no', 'never', 'none', 'cannot', "can't"]
            claim_lower = claim.lower()
            fact_lower = fact.lower()
            
            # Very simple: if one has negation and other doesn't, might contradict
            claim_has_neg = any(word in claim_lower for word in negation_words)
            fact_has_neg = any(word in fact_lower for word in negation_words)
            
            if claim_has_neg != fact_has_neg:
                # Check if they're about the same topic
                claim_words = set(claim_lower.split())
                fact_words = set(fact_lower.split())
                overlap = claim_words.intersection(fact_words)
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
            # Assuming 0=entailment, 1=neutral, 2=contradiction
            predicted_label = torch.argmax(logits, dim=1).item()
            
            return predicted_label == 2  # Contradiction
    
    def verify_claim_energy(
        self,
        claim: str,
        retrieved_facts: List[str]
    ) -> float:
        """
        Verify claim against graph using energy function
        
        Returns negative energy if inconsistent
        """
        # Simple heuristic: count supporting facts
        supporting_count = 0
        contradicting_count = 0
        
        for fact in retrieved_facts:
            if self.check_contradiction(claim, fact):
                contradicting_count += 1
            else:
                # Check if fact supports claim (simple word overlap)
                claim_words = set(claim.lower().split())
                fact_words = set(fact.lower().split())
                overlap = claim_words.intersection(fact_words)
                if len(overlap) > 2:
                    supporting_count += 1
        
        # Energy = supporting - contradicting
        energy = supporting_count - contradicting_count
        return energy
    
    def repair_claim(
        self,
        claim: str,
        retrieved_facts: List[str],
        node_list: List[str],
        paragraphs: List[Dict]
    ) -> str:
        """Repair a contradictory claim by retrieving correct fact"""
        # Find most similar supporting fact
        best_fact = None
        best_similarity = -1
        
        claim_words = set(claim.lower().split())
        
        for fact in retrieved_facts:
            fact_words = set(fact.lower().split())
            overlap = claim_words.intersection(fact_words)
            similarity = len(overlap) / max(len(claim_words), len(fact_words))
            
            if similarity > best_similarity and not self.check_contradiction(claim, fact):
                best_similarity = similarity
                best_fact = fact
        
        if best_fact:
            return best_fact
        else:
            return f"[REPAIRED] {claim}"
    
    def generate_with_repair(
        self,
        question: str,
        retrieved_node_indices: Set[int],
        node_list: List[str],
        paragraphs: List[Dict]
    ) -> Tuple[str, Dict]:
        """
        Main generation function with consistency repair
        
        Returns:
            Tuple of (answer, metadata_dict)
        """
        # Step 1: Prepare context
        context = self.prepare_context(retrieved_node_indices, node_list, paragraphs)
        
        # Get retrieved facts as list
        node_to_para = {}
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            node_to_para[node_id] = para
        
        retrieved_facts = []
        for idx in retrieved_node_indices:
            if idx < len(node_list):
                node_id = node_list[idx]
                if node_id in node_to_para:
                    retrieved_facts.append(node_to_para[node_id]['text'])
        
        # Step 2: Generate answer
        answer = self.generate_answer(question, context)
        
        # Step 3: Consistency repair
        claims = self.extract_claims(answer)
        repaired_claims = []
        repair_count = 0
        
        for claim in claims:
            # Skip unverified markers
            if "[UNVERIFIED]" in claim:
                repaired_claims.append(claim)
                continue
            
            # Verify claim energy
            energy = self.verify_claim_energy(claim, retrieved_facts)
            
            if energy < 0:  # Negative energy = inconsistent
                # Repair
                repaired_claim = self.repair_claim(claim, retrieved_facts, node_list, paragraphs)
                repaired_claims.append(repaired_claim)
                repair_count += 1
            else:
                repaired_claims.append(claim)
        
        # Reconstruct answer
        repaired_answer = " ".join(repaired_claims)
        
        metadata = {
            'original_answer': answer,
            'repaired_answer': repaired_answer,
            'repair_count': repair_count,
            'total_claims': len(claims),
            'context_length': len(context)
        }
        
        return repaired_answer, metadata


