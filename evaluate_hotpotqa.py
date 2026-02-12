"""
Main Evaluation Script for Deterministic AI Architecture on HotpotQA
"""
import argparse
import json
import os
import numpy as np
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import torch

from config import Config
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.generator import ConsistencyRepairLayer
from src.metrics import HotpotQAMetrics, DeterminismMetrics, StatisticalTesting
from src.data_loader import HotpotQADataLoader


class HotpotQAEvaluator:
    """Main evaluation class"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize components
        print("Initializing components...")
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
        
        self.generator = ConsistencyRepairLayer(
            retriever=self.retriever,
            device=self.device
        )
        
        self.metrics = DeterminismMetrics(device=self.device)
        self.data_loader = HotpotQADataLoader(
            data_dir=config.data.data_dir,
            cache_dir=config.data.cache_dir
        )
    
    def evaluate_single_example(
        self,
        example: Dict,
        alpha: Optional[float] = None
    ) -> Dict:
        """Evaluate a single example"""
        if alpha is not None:
            self.retriever.alpha = alpha
        
        question = example['question']
        gold_answer = example['answer']
        paragraphs = example['paragraphs']
        supporting_facts = example['supporting_facts']
        question_type = example['question_type']
        
        try:
            # Step 1: Encode graph
            graph_data = self.encoder.encode_graph(
                paragraphs=paragraphs,
                supporting_facts=supporting_facts,
                max_hops=self.config.retrieval.max_hops
            )
            
            # Step 2: Retrieve
            retrieved_nodes, retrieval_metadata = self.retriever.retrieve(question)
            
            # Step 3: Generate answer
            answer, generation_metadata = self.generator.generate_with_repair(
                question=question,
                retrieved_node_indices=retrieved_nodes,
                node_list=graph_data['node_list'],
                paragraphs=paragraphs
            )
            
            # Step 4: Compute metrics
            em = HotpotQAMetrics.exact_match(answer, gold_answer)
            f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
            
            # Get retrieved facts for CI computation
            retrieved_facts = []
            node_to_para = {f"{p['title']}_{p['paragraph_id']}": p for p in paragraphs}
            for node_idx in retrieved_nodes:
                if node_idx < len(graph_data['node_list']):
                    node_id = graph_data['node_list'][node_idx]
                    if node_id in node_to_para:
                        retrieved_facts.append(node_to_para[node_id]['text'])
            
            return {
                'question': question,
                'predicted_answer': answer,
                'gold_answer': gold_answer,
                'exact_match': em,
                'f1': f1,
                'question_type': question_type,
                'retrieved_nodes': list(retrieved_nodes),
                'retrieved_facts': retrieved_facts,
                'retrieval_metadata': retrieval_metadata,
                'generation_metadata': generation_metadata,
                'supporting_facts': supporting_facts
            }
        
        except Exception as e:
            print(f"Error evaluating example: {e}")
            return {
                'question': question,
                'predicted_answer': '',
                'gold_answer': gold_answer,
                'exact_match': False,
                'f1': 0.0,
                'question_type': question_type,
                'error': str(e)
            }
    
    def evaluate_dataset(
        self,
        examples: List[Dict],
        alpha: Optional[float] = None,
        max_examples: Optional[int] = None
    ) -> Dict:
        """Evaluate on a dataset"""
        if max_examples:
            examples = examples[:max_examples]
        
        results = []
        for example in tqdm(examples, desc="Evaluating"):
            result = self.evaluate_single_example(example, alpha=alpha)
            results.append(result)
        
        # Aggregate metrics
        em_scores = [r['exact_match'] for r in results]
        f1_scores = [r['f1'] for r in results]
        
        # Split by question type
        multi_hop_results = [r for r in results if r['question_type'] == 'multi-hop']
        single_hop_results = [r for r in results if r['question_type'] == 'single-hop']
        
        multi_hop_em = np.mean([r['exact_match'] for r in multi_hop_results]) if multi_hop_results else 0.0
        single_hop_em = np.mean([r['exact_match'] for r in single_hop_results]) if single_hop_results else 0.0
        
        # Compute CI
        generated_answers = [r['predicted_answer'] for r in results]
        retrieved_facts_list = [r.get('retrieved_facts', []) for r in results]
        ci = self.metrics.compute_CI(generated_answers, retrieved_facts_list)
        
        # Compute MHC
        predictions = [r['predicted_answer'] for r in results]
        gold_answers = [r['gold_answer'] for r in results]
        question_types = [r['question_type'] for r in results]
        mhc = self.metrics.compute_MHC(predictions, gold_answers, question_types)
        
        return {
            'exact_match': np.mean(em_scores),
            'f1': np.mean(f1_scores),
            'exact_match_std': np.std(em_scores),
            'f1_std': np.std(f1_scores),
            'multi_hop_em': multi_hop_em,
            'single_hop_em': single_hop_em,
            'mhc': mhc,
            'ci': ci,
            'total_examples': len(results),
            'multi_hop_count': len(multi_hop_results),
            'single_hop_count': len(single_hop_results),
            'detailed_results': results
        }
    
    def compute_DAS(self, examples: List[Dict], alpha_values: List[float]) -> Dict:
        """Compute Determinism Adherence Score"""
        # Use first example to encode graph (for consistency)
        if len(examples) == 0:
            return {}
        
        first_example = examples[0]
        graph_data = self.encoder.encode_graph(
            paragraphs=first_example['paragraphs'],
            supporting_facts=first_example['supporting_facts'],
            max_hops=self.config.retrieval.max_hops
        )
        
        def retrieval_fn(query, alpha):
            # Create a temporary retriever with specified alpha
            temp_retriever = DeterministicRetriever(
                encoder=self.encoder,
                alpha=alpha,
                top_k=self.config.retrieval.top_k,
                max_hops=self.config.retrieval.max_hops,
                device=self.device
            )
            retrieved_nodes, _ = temp_retriever.retrieve(query)
            return retrieved_nodes
        
        queries = [ex['question'] for ex in examples[:10]]  # Limit for efficiency
        das_scores = self.metrics.compute_DAS(
            queries=queries,
            retrieval_function=retrieval_fn,
            alpha_values=alpha_values,
            num_runs=self.config.evaluation.num_runs
        )
        
        return das_scores
    
    def compare_with_baselines(self, results: Dict) -> Dict:
        """Compare results with published baselines"""
        baseline_config = self.config.baseline.baselines
        
        comparisons = {}
        for model_name, baseline_scores in baseline_config.items():
            if model_name == "Human":
                continue
            
            em_improvement = ((results['exact_match'] - baseline_scores['em']) / baseline_scores['em']) * 100
            f1_improvement = ((results['f1'] - baseline_scores['f1']) / baseline_scores['f1']) * 100
            
            comparisons[model_name] = {
                'baseline_em': baseline_scores['em'],
                'baseline_f1': baseline_scores['f1'],
                'your_em': results['exact_match'],
                'your_f1': results['f1'],
                'em_improvement_pct': em_improvement,
                'f1_improvement_pct': f1_improvement,
                'source': baseline_scores.get('source', '')
            }
        
        return comparisons
    
    def generate_results_table(self, results: Dict, comparisons: Dict) -> str:
        """Generate LaTeX table for paper"""
        table = "\\begin{table}[h]\n\\centering\n\\begin{tabular}{|l|c|c|c|c|}\n"
        table += "\\hline\n"
        table += "Model & EM & F1 & DAS & CI \\\\\n\\hline\n"
        
        # Add baselines
        for model_name, comp in comparisons.items():
            if model_name in ["HGN", "SAE", "FiD"]:  # Top competitors
                table += f"{model_name} & {comp['baseline_em']:.1f} & {comp['baseline_f1']:.1f} & - & - \\\\\n"
        
        # Add our results
        das = results.get('das', 0.0)
        ci = results.get('ci', 0.0)
        table += f"\\hline\n"
        table += f"Ours & {results['exact_match']:.1f} & {results['f1']:.1f} & {das:.2f} & {ci:.1f} \\\\\n"
        table += "\\hline\n\\end{tabular}\n\\caption{HotpotQA Results}\n\\end{table}"
        
        return table


def main():
    parser = argparse.ArgumentParser(description="Evaluate Deterministic AI Architecture on HotpotQA")
    parser.add_argument("--alpha", type=float, default=0.9, help="Determinism parameter")
    parser.add_argument("--subset", type=str, default="dev", choices=["train", "dev", "test"], help="Dataset subset")
    parser.add_argument("--max_examples", type=int, default=None, help="Maximum examples to evaluate")
    parser.add_argument("--output_dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--compute_das", action="store_true", help="Compute DAS metric")
    parser.add_argument("--compare_baselines", action="store_true", help="Compare with baselines")
    parser.add_argument("--output_format", type=str, default="json", choices=["json", "latex"], help="Output format")
    
    args = parser.parse_args()
    
    # Load config
    config = Config()
    config.retrieval.alpha = args.alpha
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = HotpotQAEvaluator(config)
    
    # Load dataset
    print(f"Loading {args.subset} dataset...")
    examples = evaluator.data_loader.load_examples(
        split="fullwiki",
        subset=args.subset,
        max_examples=args.max_examples
    )
    print(f"Loaded {len(examples)} examples")
    
    # Evaluate
    print("Evaluating...")
    results = evaluator.evaluate_dataset(examples, alpha=args.alpha, max_examples=args.max_examples)
    
    # Compute DAS if requested
    if args.compute_das:
        print("Computing DAS...")
        das_scores = evaluator.compute_DAS(examples, config.evaluation.alpha_values)
        results['das'] = das_scores.get(args.alpha, 0.0)
        results['das_by_alpha'] = das_scores
    
    # Compare with baselines
    comparisons = {}
    if args.compare_baselines:
        print("Comparing with baselines...")
        comparisons = evaluator.compare_with_baselines(results)
    
    # Prepare output
    output = {
        "model": "Deterministic-Graph-Hopfield",
        "dataset": "HotpotQA",
        "alpha": args.alpha,
        "metrics": {
            "exact_match": results['exact_match'],
            "f1": results['f1'],
            "exact_match_std": results['exact_match_std'],
            "f1_std": results['f1_std'],
            "mhc": results['mhc'],
            "ci": results['ci'],
            "das": results.get('das', 0.0)
        },
        "comparison": comparisons,
        "statistics": {
            "total_examples": results['total_examples'],
            "multi_hop_count": results['multi_hop_count'],
            "single_hop_count": results['single_hop_count'],
            "multi_hop_em": results['multi_hop_em'],
            "single_hop_em": results['single_hop_em']
        }
    }
    
    # Save results
    output_file = os.path.join(args.output_dir, f"results_alpha_{args.alpha}.json")
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {output_file}")
    
    # Print summary
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    print(f"Exact Match: {results['exact_match']:.2%} ± {results['exact_match_std']:.2%}")
    print(f"F1 Score: {results['f1']:.2%} ± {results['f1_std']:.2%}")
    print(f"Multi-Hop Capability (MHC): {results['mhc']:.3f}")
    print(f"Contradiction Index (CI): {results['ci']:.2f}%")
    if 'das' in results:
        print(f"Determinism Adherence Score (DAS): {results['das']:.3f}")
    print("="*50)
    
    # Generate LaTeX table if requested
    if args.output_format == "latex":
        table = evaluator.generate_results_table(results, comparisons)
        table_file = os.path.join(args.output_dir, f"results_table_alpha_{args.alpha}.tex")
        with open(table_file, 'w') as f:
            f.write(table)
        print(f"LaTeX table saved to {table_file}")


if __name__ == "__main__":
    main()

