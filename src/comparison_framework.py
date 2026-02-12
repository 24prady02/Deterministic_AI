"""
Unified Comparison Framework
Compares Hopfield-based model with multiple RAG models
"""
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import json
import time

from .graph_encoder import GraphHopfieldEncoder
from .retriever import DeterministicRetriever
from .rag_models import (
    BaseRAG, DenseRAG, RAGToken, RAGSequence, 
    FiDRAG, SimpleDenseRAG
)
from .api_generator import APIGenerator
from .metrics import HotpotQAMetrics, DeterminismMetrics
from .wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph


class ModelComparison:
    """Compare multiple models on same dataset"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_type: str = "openai",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.api_key = api_key
        self.api_type = api_type
        
        # Initialize models
        self.models = {}
        self.results = {}
    
    def initialize_hopfield_model(self, alpha: float = 0.9):
        """Initialize Hopfield-based model"""
        encoder = GraphHopfieldEncoder(device=self.device)
        retriever = DeterministicRetriever(
            encoder=encoder,
            alpha=alpha,
            device=self.device
        )
        api_generator = APIGenerator(
            api_key=self.api_key,
            api_type=self.api_type,
            device=self.device
        )
        
        self.models['hopfield'] = {
            'encoder': encoder,
            'retriever': retriever,
            'generator': api_generator,
            'type': 'hopfield'
        }
    
    def initialize_rag_models(self):
        """Initialize all RAG models"""
        # Simple Dense RAG (fastest, good baseline)
        self.models['simple_dense_rag'] = {
            'model': SimpleDenseRAG(device=self.device),
            'type': 'rag'
        }
        
        # DPR-based RAG
        try:
            self.models['dpr_rag'] = {
                'model': DenseRAG(device=self.device),
                'type': 'rag'
            }
        except Exception as e:
            print(f"Could not initialize DPR RAG: {e}")
        
        # FiD RAG
        try:
            self.models['fid_rag'] = {
                'model': FiDRAG(device=self.device),
                'type': 'rag'
            }
        except Exception as e:
            print(f"Could not initialize FiD RAG: {e}")
        
        # RAG-Token (if available)
        try:
            self.models['rag_token'] = {
                'model': RAGToken(device=self.device),
                'type': 'rag'
            }
        except Exception as e:
            print(f"Could not initialize RAG-Token: {e}")
    
    def evaluate_hopfield_model(
        self,
        query: str,
        paragraphs: List[Dict],
        supporting_facts: Optional[List[Tuple[str, int]]] = None,
        graph_data: Optional[Dict] = None
    ) -> Dict:
        """Evaluate Hopfield model on a query"""
        model = self.models['hopfield']
        encoder = model['encoder']
        retriever = model['retriever']
        generator = model['generator']
        
        # Encode graph if not already done
        if graph_data is None:
            graph_data = encoder.encode_graph(
                paragraphs=paragraphs,
                supporting_facts=supporting_facts
            )
        
        # Retrieve
        retrieved_nodes, retrieval_metadata = retriever.retrieve(query)
        
        # Generate
        answer = generator.generate_with_hopfield_context(
            query=query,
            retrieved_nodes=retrieved_nodes,
            node_list=graph_data['node_list'],
            paragraphs=paragraphs,
            graph_data=graph_data
        )
        
        return {
            'answer': answer,
            'retrieved_nodes': list(retrieved_nodes),
            'retrieval_metadata': retrieval_metadata
        }
    
    def evaluate_rag_model(
        self,
        model_name: str,
        query: str,
        documents: List[str]
    ) -> Dict:
        """Evaluate a RAG model on a query"""
        if model_name not in self.models:
            return {'answer': '', 'error': 'Model not found'}
        
        model = self.models[model_name]['model']
        
        try:
            answer, retrieved_docs = model.answer(query, top_k=10)
            return {
                'answer': answer,
                'retrieved_docs': retrieved_docs[:5]  # Top 5
            }
        except Exception as e:
            return {
                'answer': '',
                'error': str(e)
            }
    
    def compare_on_dataset(
        self,
        dataset: List[Dict],
        documents: List[str],
        paragraphs: List[Dict],
        max_examples: Optional[int] = None
    ) -> Dict:
        """
        Compare all models on a dataset
        
        Args:
            dataset: List of QA pairs with 'question', 'answer', 'context'
            documents: List of document strings for RAG models
            paragraphs: List of paragraph dicts for Hopfield model
            max_examples: Maximum examples to evaluate
        
        Returns:
            Comparison results dictionary
        """
        if max_examples:
            dataset = dataset[:max_examples]
        
        # Build indices for RAG models
        print("Building RAG indices...")
        for model_name, model_info in self.models.items():
            if model_info['type'] == 'rag':
                try:
                    model_info['model'].build_index(documents)
                    print(f"  ✓ {model_name} index built")
                except Exception as e:
                    print(f"  ✗ {model_name} index failed: {e}")
        
        # Pre-encode graph for Hopfield (once for all queries)
        graph_data = None
        if 'hopfield' in self.models:
            print("Encoding knowledge graph for Hopfield model...")
            hopfield_model = self.models['hopfield']
            try:
                graph_data = hopfield_model['encoder'].encode_graph(
                    paragraphs=paragraphs,
                    supporting_facts=None
                )
                print("  ✓ Graph encoded")
            except Exception as e:
                print(f"  ⚠ Graph encoding error: {e}")
                graph_data = None
        
        # Evaluate all models
        all_results = {}
        
        for model_name in self.models.keys():
            all_results[model_name] = {
                'answers': [],
                'em_scores': [],
                'f1_scores': [],
                'errors': []
            }
        
        print(f"\nEvaluating {len(dataset)} examples...")
        
        for i, example in enumerate(tqdm(dataset, desc="Evaluating")):
            query = example['question']
            gold_answer = example['answer']
            
            # Evaluate Hopfield model
            if 'hopfield' in self.models and graph_data is not None:
                try:
                    hopfield_result = self.evaluate_hopfield_model(
                        query=query,
                        paragraphs=paragraphs,
                        graph_data=graph_data
                    )
                    answer = hopfield_result['answer']
                    
                    em = HotpotQAMetrics.exact_match(answer, gold_answer)
                    f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
                    
                    all_results['hopfield']['answers'].append(answer)
                    all_results['hopfield']['em_scores'].append(em)
                    all_results['hopfield']['f1_scores'].append(f1)
                except Exception as e:
                    all_results['hopfield']['errors'].append(str(e))
                    all_results['hopfield']['answers'].append('')
                    all_results['hopfield']['em_scores'].append(False)
                    all_results['hopfield']['f1_scores'].append(0.0)
            
            # Evaluate RAG models
            for model_name, model_info in self.models.items():
                if model_info['type'] == 'rag':
                    try:
                        rag_result = self.evaluate_rag_model(
                            model_name=model_name,
                            query=query,
                            documents=documents
                        )
                        answer = rag_result.get('answer', '')
                        
                        em = HotpotQAMetrics.exact_match(answer, gold_answer)
                        f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
                        
                        all_results[model_name]['answers'].append(answer)
                        all_results[model_name]['em_scores'].append(em)
                        all_results[model_name]['f1_scores'].append(f1)
                    except Exception as e:
                        all_results[model_name]['errors'].append(str(e))
                        all_results[model_name]['answers'].append('')
                        all_results[model_name]['em_scores'].append(False)
                        all_results[model_name]['f1_scores'].append(0.0)
            
            # Small delay to avoid API rate limits
            if self.api_key and i % 10 == 0:
                time.sleep(0.5)
        
        # Compute aggregate metrics
        comparison_results = {}
        
        for model_name, results in all_results.items():
            if len(results['em_scores']) > 0:
                comparison_results[model_name] = {
                    'exact_match': np.mean(results['em_scores']),
                    'f1_score': np.mean(results['f1_scores']),
                    'exact_match_std': np.std(results['em_scores']),
                    'f1_std': np.std(results['f1_scores']),
                    'total_examples': len(results['em_scores']),
                    'errors': len(results['errors']),
                    'error_rate': len(results['errors']) / len(results['em_scores']) if results['em_scores'] else 0
                }
        
        return {
            'per_example': all_results,
            'aggregate': comparison_results,
            'dataset_size': len(dataset)
        }
    
    def generate_comparison_table(self, results: Dict) -> str:
        """Generate comparison table in markdown format"""
        aggregate = results['aggregate']
        
        table = "## Model Comparison Results\n\n"
        table += "| Model | Exact Match | F1 Score | Error Rate |\n"
        table += "|-------|-------------|----------|------------|\n"
        
        # Sort by F1 score
        sorted_models = sorted(
            aggregate.items(),
            key=lambda x: x[1]['f1_score'],
            reverse=True
        )
        
        for model_name, metrics in sorted_models:
            em = metrics['exact_match']
            f1 = metrics['f1_score']
            err_rate = metrics['error_rate']
            
            table += f"| {model_name} | {em:.3f} | {f1:.3f} | {err_rate:.3f} |\n"
        
        return table
    
    def save_results(self, results: Dict, filepath: str):
        """Save comparison results to JSON"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

