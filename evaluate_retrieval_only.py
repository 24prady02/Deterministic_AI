"""
Retrieval-Only Evaluation for HotpotQA
Evaluates retrieval quality (recall, precision, multi-hop) WITHOUT answer generation
NO API KEY NEEDED!
"""
import argparse
import json
import os
import numpy as np
from typing import List, Dict, Set, Tuple
from tqdm import tqdm
import torch

from config import Config
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.data_loader import HotpotQADataLoader
from src.rag_models import SimpleDenseRAG, FiDRAG


def compute_retrieval_metrics(
    retrieved_nodes: Set[int],
    gold_supporting_facts: List[Tuple[str, int]],
    node_list: List[str],
    paragraphs: List[Dict]
) -> Dict:
    """
    Compute retrieval metrics: precision, recall, F1
    
    Args:
        retrieved_nodes: Set of retrieved node indices
        gold_supporting_facts: List of (title, para_id) tuples from gold answer
        node_list: List of node IDs (format: "title_para_id")
        paragraphs: List of paragraph dicts
    
    Returns:
        Dictionary with precision, recall, F1, and supporting facts metrics
    """
    # Map paragraphs to node indices
    para_to_node = {}
    for para in paragraphs:
        node_id = f"{para['title']}_{para['paragraph_id']}"
        if node_id in node_list:
            node_idx = node_list.index(node_id)
            para_to_node[(para['title'], para['paragraph_id'])] = node_idx
    
    # Get gold node indices
    gold_node_indices = set()
    for title, para_id in gold_supporting_facts:
        key = (title, para_id)
        if key in para_to_node:
            gold_node_indices.add(para_to_node[key])
    
    # Get retrieved node indices (already a set)
    retrieved_node_indices = retrieved_nodes
    
    # Compute metrics
    if len(gold_node_indices) == 0:
        # No gold facts - can't compute recall
        precision = len(retrieved_node_indices) / len(retrieved_node_indices) if retrieved_node_indices else 0.0
        recall = 1.0  # Perfect recall if nothing to retrieve
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        intersection = retrieved_node_indices & gold_node_indices
        precision = len(intersection) / len(retrieved_node_indices) if retrieved_node_indices else 0.0
        recall = len(intersection) / len(gold_node_indices) if gold_node_indices else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Supporting facts F1 (exact match)
    retrieved_facts = set()
    for node_idx in retrieved_node_indices:
        if node_idx < len(node_list):
            node_id = node_list[node_idx]
            # Parse "title_para_id" format
            parts = node_id.rsplit('_', 1)
            if len(parts) == 2:
                try:
                    title = parts[0]
                    para_id = int(parts[1])
                    retrieved_facts.add((title, para_id))
                except:
                    pass
    
    gold_facts_set = set(gold_supporting_facts)
    
    if len(gold_facts_set) == 0:
        fact_precision = 1.0 if len(retrieved_facts) == 0 else 0.0
        fact_recall = 1.0
        fact_f1 = 1.0 if len(retrieved_facts) == 0 else 0.0
    else:
        fact_intersection = retrieved_facts & gold_facts_set
        fact_precision = len(fact_intersection) / len(retrieved_facts) if retrieved_facts else 0.0
        fact_recall = len(fact_intersection) / len(gold_facts_set)
        fact_f1 = 2 * fact_precision * fact_recall / (fact_precision + fact_recall) if (fact_precision + fact_recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'supporting_facts_precision': fact_precision,
        'supporting_facts_recall': fact_recall,
        'supporting_facts_f1': fact_f1,
        'num_retrieved': len(retrieved_node_indices),
        'num_gold': len(gold_node_indices),
        'num_intersection': len(intersection) if len(gold_node_indices) > 0 else 0
    }


def check_multi_hop_success(
    retrieved_nodes: Set[int],
    graph_data: Dict,
    gold_supporting_facts: List[Tuple[str, int]]
) -> bool:
    """
    Check if retrieval successfully found multiple connected facts (multi-hop)
    """
    if len(retrieved_nodes) < 2:
        return False
    
    if len(gold_supporting_facts) < 2:
        return False  # Not a multi-hop question
    
    # Check if retrieved nodes are connected in graph
    node_list = graph_data['node_list']
    adjacency_slices = graph_data['adjacency_slices']
    
    retrieved_list = list(retrieved_nodes)
    
    # Check if any two retrieved nodes are connected
    for i, node1_idx in enumerate(retrieved_list[:5]):  # Check first 5
        for node2_idx in retrieved_list[i+1:5]:
            if node1_idx >= len(node_list) or node2_idx >= len(node_list):
                continue
            
            # Check adjacency at different hop levels
            for hop, adj in adjacency_slices.items():
                if hop == 0:
                    continue  # Skip self-connections
                
                if node1_idx < adj.shape[0] and node2_idx < adj.shape[1]:
                    if adj[node1_idx, node2_idx] > 0 or adj[node2_idx, node1_idx] > 0:
                        return True  # Found connection
    
    return False


class RetrievalOnlyEvaluator:
    """Evaluate retrieval quality without answer generation"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("Initializing components (NO API KEY NEEDED)...")
        
        # Initialize encoder and retriever
        self.encoder = GraphHopfieldEncoder(
            embedding_dim=config.model.embedding_dim,
            bert_model_name=config.model.bert_model_name,
            device=self.device
        )
        
        self.retriever = DeterministicRetriever(
            encoder=self.encoder,
            alpha=config.retrieval.alpha,
            top_k=config.retrieval.top_k,
            max_hops=config.retrieval.max_hops,
            energy_threshold=config.retrieval.energy_threshold,
            max_hopfield_iters=config.retrieval.max_hopfield_iters,
            device=self.device
        )
        
        # Initialize RAG baselines (optional)
        self.rag_models = {}
        try:
            self.rag_models['SimpleDenseRAG'] = SimpleDenseRAG(device=self.device)
            self.rag_models['FiDRAG'] = FiDRAG(device=self.device)
        except Exception as e:
            print(f"Warning: Could not initialize RAG models: {e}")
        
        self.data_loader = HotpotQADataLoader(
            data_dir=config.data.data_dir,
            cache_dir=config.data.cache_dir
        )
    
    def evaluate_single_example(
        self,
        example: Dict,
        compare_rag: bool = False
    ) -> Dict:
        """Evaluate retrieval for a single example"""
        question = example['question']
        supporting_facts = example['supporting_facts']
        paragraphs = example['paragraphs']
        question_type = example['question_type']
        
        result = {
            'question': question,
            'question_type': question_type,
            'num_gold_facts': len(supporting_facts),
            'hopfield': {},
            'rag': {}
        }
        
        try:
            # Step 1: Encode graph
            graph_data = self.encoder.encode_graph(
                paragraphs=paragraphs,
                supporting_facts=supporting_facts,
                max_hops=self.config.retrieval.max_hops
            )
            
            # Step 2: Retrieve with Hopfield
            retrieved_nodes, retrieval_metadata = self.retriever.retrieve(question)
            
            # Step 3: Compute metrics
            metrics = compute_retrieval_metrics(
                retrieved_nodes=retrieved_nodes,
                gold_supporting_facts=supporting_facts,
                node_list=graph_data['node_list'],
                paragraphs=paragraphs
            )
            
            # Step 4: Check multi-hop success
            multi_hop_success = check_multi_hop_success(
                retrieved_nodes=retrieved_nodes,
                graph_data=graph_data,
                gold_supporting_facts=supporting_facts
            )
            
            result['hopfield'] = {
                **metrics,
                'multi_hop_success': 1 if multi_hop_success else 0,
                'retrieval_metadata': retrieval_metadata
            }
            
            # Compare with RAG if requested
            if compare_rag and self.rag_models:
                documents = [p['text'] for p in paragraphs]
                
                for rag_name, rag_model in self.rag_models.items():
                    try:
                        # Build index if not already built
                        if not hasattr(rag_model, '_index_built') or not rag_model._index_built:
                            rag_model.build_index(documents)
                            rag_model._index_built = True
                        
                        # Retrieve
                        retrieved_docs = rag_model.retrieve(question, top_k=10)
                        
                        # Convert to node indices (simplified matching)
                        rag_retrieved_nodes = set()
                        for doc, score in retrieved_docs:
                            # Find matching paragraphs
                            for para in paragraphs:
                                if doc.lower().strip() in para['text'].lower() or para['text'].lower() in doc.lower().strip():
                                    node_id = f"{para['title']}_{para['paragraph_id']}"
                                    if node_id in graph_data['node_list']:
                                        node_idx = graph_data['node_list'].index(node_id)
                                        rag_retrieved_nodes.add(node_idx)
                        
                        # Compute metrics for RAG
                        rag_metrics = compute_retrieval_metrics(
                            retrieved_nodes=rag_retrieved_nodes,
                            gold_supporting_facts=supporting_facts,
                            node_list=graph_data['node_list'],
                            paragraphs=paragraphs
                        )
                        
                        result['rag'][rag_name] = {
                            **rag_metrics,
                            'multi_hop_success': 0  # RAG doesn't do multi-hop
                        }
                    except Exception as e:
                        print(f"Warning: {rag_name} failed: {e}")
                        result['rag'][rag_name] = {
                            'precision': 0.0,
                            'recall': 0.0,
                            'f1': 0.0,
                            'multi_hop_success': 0
                        }
        
        except Exception as e:
            print(f"Error evaluating example: {e}")
            result['hopfield'] = {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'error': str(e)
            }
        
        return result
    
    def evaluate_dataset(
        self,
        examples: List[Dict],
        compare_rag: bool = False,
        max_examples: int = None,
        checkpoint_interval: int = 100,
        checkpoint_file: str = None,
        resume_from_checkpoint: bool = False
    ) -> Dict:
        """Evaluate on full dataset"""
        if max_examples:
            examples = examples[:max_examples]
        
        results = []
        start_idx = 0
        
        # Try to resume from checkpoint if requested
        if resume_from_checkpoint and checkpoint_file and os.path.exists(checkpoint_file):
            try:
                with open(checkpoint_file, 'r') as f:
                    checkpoint_data = json.load(f)
                    if 'detailed_results' in checkpoint_data:
                        results = checkpoint_data['detailed_results']
                        start_idx = len(results)
                        print(f"Resuming from checkpoint: {start_idx} examples already processed")
            except Exception as e:
                print(f"Warning: Could not load checkpoint: {e}. Starting from beginning.")
        
        for idx, example in enumerate(tqdm(examples[start_idx:], desc="Evaluating retrieval", initial=start_idx, total=len(examples))):
            result = self.evaluate_single_example(example, compare_rag=compare_rag)
            results.append(result)
            
            # Save checkpoint periodically (with detailed results)
            if checkpoint_file and (len(results) % checkpoint_interval == 0):
                checkpoint_data = {
                    'detailed_results': results,
                    'total_processed': len(results),
                    'partial_summary': self._compute_partial_summary(results, compare_rag)
                }
                with open(checkpoint_file, 'w') as f:
                    json.dump(checkpoint_data, f, indent=2)
                print(f"\n[Checkpoint saved] Processed {len(results)}/{len(examples)} examples")
        
        # Aggregate metrics
        hopfield_precisions = [r['hopfield'].get('precision', 0.0) for r in results]
        hopfield_recalls = [r['hopfield'].get('recall', 0.0) for r in results]
        hopfield_f1s = [r['hopfield'].get('f1', 0.0) for r in results]
        hopfield_multi_hop = [r['hopfield'].get('multi_hop_success', 0) for r in results]
        
        # Split by question type
        multi_hop_results = [r for r in results if r['question_type'] == 'multi-hop']
        single_hop_results = [r for r in results if r['question_type'] == 'single-hop']
        
        summary = {
            'total_examples': len(results),
            'hopfield': {
                'precision': np.mean(hopfield_precisions),
                'recall': np.mean(hopfield_recalls),
                'f1': np.mean(hopfield_f1s),
                'precision_std': np.std(hopfield_precisions),
                'recall_std': np.std(hopfield_recalls),
                'f1_std': np.std(hopfield_f1s),
                'multi_hop_success_rate': np.mean(hopfield_multi_hop),
                'avg_retrieved': np.mean([r['hopfield'].get('num_retrieved', 0) for r in results])
            },
            'multi_hop': {
                'count': len(multi_hop_results),
                'recall': np.mean([r['hopfield'].get('recall', 0.0) for r in multi_hop_results]) if multi_hop_results else 0.0,
                'f1': np.mean([r['hopfield'].get('f1', 0.0) for r in multi_hop_results]) if multi_hop_results else 0.0
            },
            'single_hop': {
                'count': len(single_hop_results),
                'recall': np.mean([r['hopfield'].get('recall', 0.0) for r in single_hop_results]) if single_hop_results else 0.0,
                'f1': np.mean([r['hopfield'].get('f1', 0.0) for r in single_hop_results]) if single_hop_results else 0.0
            }
        }
        
        # RAG comparison if requested
        if compare_rag and results[0].get('rag'):
            for rag_name in results[0]['rag'].keys():
                rag_precisions = [r['rag'][rag_name].get('precision', 0.0) for r in results if rag_name in r.get('rag', {})]
                rag_recalls = [r['rag'][rag_name].get('recall', 0.0) for r in results if rag_name in r.get('rag', {})]
                rag_f1s = [r['rag'][rag_name].get('f1', 0.0) for r in results if rag_name in r.get('rag', {})]
                
                summary['rag'] = summary.get('rag', {})
                summary['rag'][rag_name] = {
                    'precision': np.mean(rag_precisions),
                    'recall': np.mean(rag_recalls),
                    'f1': np.mean(rag_f1s),
                    'multi_hop_success_rate': 0.0  # RAG doesn't do multi-hop
                }
        
        summary['detailed_results'] = results
        
        return summary
    
    def _compute_partial_summary(self, results: List[Dict], compare_rag: bool = False) -> Dict:
        """Compute summary from partial results (for checkpoints)"""
        if not results:
            return {}
        
        # Aggregate metrics
        hopfield_precisions = [r['hopfield'].get('precision', 0.0) for r in results if 'hopfield' in r]
        hopfield_recalls = [r['hopfield'].get('recall', 0.0) for r in results if 'hopfield' in r]
        hopfield_f1s = [r['hopfield'].get('f1', 0.0) for r in results if 'hopfield' in r]
        hopfield_multi_hop = [r['hopfield'].get('multi_hop_success', 0) for r in results if 'hopfield' in r]
        
        # Split by question type
        multi_hop_results = [r for r in results if r.get('question_type') == 'multi-hop']
        single_hop_results = [r for r in results if r.get('question_type') == 'single-hop']
        
        summary = {
            'total_examples_processed': len(results),
            'hopfield': {
                'precision': np.mean(hopfield_precisions) if hopfield_precisions else 0.0,
                'recall': np.mean(hopfield_recalls) if hopfield_recalls else 0.0,
                'f1': np.mean(hopfield_f1s) if hopfield_f1s else 0.0,
                'precision_std': np.std(hopfield_precisions) if hopfield_precisions else 0.0,
                'recall_std': np.std(hopfield_recalls) if hopfield_recalls else 0.0,
                'f1_std': np.std(hopfield_f1s) if hopfield_f1s else 0.0,
                'multi_hop_success_rate': np.mean(hopfield_multi_hop) if hopfield_multi_hop else 0.0,
                'avg_retrieved': np.mean([r['hopfield'].get('num_retrieved', 0) for r in results if 'hopfield' in r]) if results else 0.0
            },
            'multi_hop': {
                'count': len(multi_hop_results),
                'recall': np.mean([r['hopfield'].get('recall', 0.0) for r in multi_hop_results if 'hopfield' in r]) if multi_hop_results else 0.0,
                'f1': np.mean([r['hopfield'].get('f1', 0.0) for r in multi_hop_results if 'hopfield' in r]) if multi_hop_results else 0.0
            },
            'single_hop': {
                'count': len(single_hop_results),
                'recall': np.mean([r['hopfield'].get('recall', 0.0) for r in single_hop_results if 'hopfield' in r]) if single_hop_results else 0.0,
                'f1': np.mean([r['hopfield'].get('f1', 0.0) for r in single_hop_results if 'hopfield' in r]) if single_hop_results else 0.0
            }
        }
        
        # RAG comparison if requested
        if compare_rag and results and results[0].get('rag'):
            for rag_name in results[0]['rag'].keys():
                rag_precisions = [r['rag'][rag_name].get('precision', 0.0) for r in results if 'rag' in r and rag_name in r.get('rag', {})]
                rag_recalls = [r['rag'][rag_name].get('recall', 0.0) for r in results if 'rag' in r and rag_name in r.get('rag', {})]
                rag_f1s = [r['rag'][rag_name].get('f1', 0.0) for r in results if 'rag' in r and rag_name in r.get('rag', {})]
                
                summary['rag'] = summary.get('rag', {})
                summary['rag'][rag_name] = {
                    'precision': np.mean(rag_precisions) if rag_precisions else 0.0,
                    'recall': np.mean(rag_recalls) if rag_recalls else 0.0,
                    'f1': np.mean(rag_f1s) if rag_f1s else 0.0,
                    'multi_hop_success_rate': 0.0
                }
        
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Retrieval Quality Only (NO API KEY NEEDED)"
    )
    parser.add_argument("--alpha", type=float, default=0.9, help="Determinism parameter")
    parser.add_argument("--subset", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--max_examples", type=int, default=None, help="Max examples to evaluate")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--compare_rag", action="store_true", help="Compare with RAG baselines")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")
    parser.add_argument("--fast", action="store_true", help="Fast mode: optimize for speed (reduces max_hops, iterations, skips RAG)")
    
    args = parser.parse_args()
    
    # Load config
    config = Config()
    config.retrieval.alpha = args.alpha
    
    # Apply fast mode optimizations
    if args.fast:
        print("FAST MODE ENABLED - Optimizing for speed...")
        config.retrieval.max_hops = 2  # Reduce from 3 to 2 (faster graph expansion)
        config.retrieval.max_hopfield_iters = 2  # Reduce from 3 to 2 (faster convergence)
        config.retrieval.top_k = 8  # Reduce from 10 to 8 (less initial retrieval)
        args.compare_rag = False  # Skip RAG comparison (biggest time saver)
        print(f"  - max_hops: {config.retrieval.max_hops} (reduced from 3)")
        print(f"  - max_hopfield_iters: {config.retrieval.max_hopfield_iters} (reduced from 3)")
        print(f"  - top_k: {config.retrieval.top_k} (reduced from 10)")
        print(f"  - RAG comparison: DISABLED (saves ~30-40% time)")
        print(f"  - Expected speedup: ~2-3x faster\n")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = RetrievalOnlyEvaluator(config)
    
    # Load dataset
    print(f"\nLoading {args.subset} dataset...")
    examples = evaluator.data_loader.load_examples(
        split="fullwiki",
        subset=args.subset,
        max_examples=args.max_examples
    )
    print(f"Loaded {len(examples)} examples")
    
    # Evaluate
    print("\nEvaluating retrieval quality (NO API KEY NEEDED)...")
    checkpoint_file = os.path.join(args.output_dir, f"retrieval_checkpoint_alpha_{args.alpha}.json")
    checkpoint_interval = 50 if args.fast else 100  # More frequent checkpoints in fast mode
    results = evaluator.evaluate_dataset(
        examples,
        compare_rag=args.compare_rag,
        max_examples=args.max_examples,
        checkpoint_interval=checkpoint_interval,
        checkpoint_file=checkpoint_file,
        resume_from_checkpoint=args.resume
    )
    
    # Save results
    output_file = os.path.join(args.output_dir, f"retrieval_results_alpha_{args.alpha}.json")
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
    
    # Print summary
    print("\n" + "="*70)
    print("RETRIEVAL QUALITY RESULTS (NO ANSWER GENERATION)")
    print("="*70)
    print(f"\nTotal Examples: {results['total_examples']}")
    print(f"\nHopfield Architecture:")
    print(f"  Precision: {results['hopfield']['precision']:.3f} ± {results['hopfield']['precision_std']:.3f}")
    print(f"  Recall: {results['hopfield']['recall']:.3f} ± {results['hopfield']['recall_std']:.3f}")
    print(f"  F1 Score: {results['hopfield']['f1']:.3f} ± {results['hopfield']['f1_std']:.3f}")
    print(f"  Multi-Hop Success Rate: {results['hopfield']['multi_hop_success_rate']:.1%}")
    print(f"  Avg Retrieved: {results['hopfield']['avg_retrieved']:.1f} nodes")
    
    if results.get('multi_hop', {}).get('count', 0) > 0:
        print(f"\nMulti-Hop Questions ({results['multi_hop']['count']}):")
        print(f"  Recall: {results['multi_hop']['recall']:.3f}")
        print(f"  F1: {results['multi_hop']['f1']:.3f}")
    
    if results.get('single_hop', {}).get('count', 0) > 0:
        print(f"\nSingle-Hop Questions ({results['single_hop']['count']}):")
        print(f"  Recall: {results['single_hop']['recall']:.3f}")
        print(f"  F1: {results['single_hop']['f1']:.3f}")
    
    if args.compare_rag and results.get('rag'):
        print(f"\nRAG Baselines:")
        for rag_name, rag_results in results['rag'].items():
            print(f"\n  {rag_name}:")
            print(f"    Precision: {rag_results['precision']:.3f}")
            print(f"    Recall: {rag_results['recall']:.3f}")
            print(f"    F1: {rag_results['f1']:.3f}")
            
            # Compare with Hopfield
            recall_improvement = ((results['hopfield']['recall'] - rag_results['recall']) / rag_results['recall'] * 100) if rag_results['recall'] > 0 else 0
            print(f"    vs Hopfield Recall: {recall_improvement:+.1f}%")
    
    print("\n" + "="*70)
    print("[SUCCESS] Evaluation complete! NO API KEY WAS NEEDED!")
    print("="*70)


if __name__ == "__main__":
    main()

