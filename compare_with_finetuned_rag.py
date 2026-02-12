"""
Compare Hopfield with Fine-Tuned RAG Models
Fair comparison using models trained on WikiQuote
"""
import argparse
import os
import json
import numpy as np
from typing import List, Dict
from tqdm import tqdm
import torch

from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.api_generator import APIGenerator
from src.rag_models import SimpleDenseRAG, FiDRAG
from src.metrics import HotpotQAMetrics
from sentence_transformers import SentenceTransformer


def load_finetuned_model(model_path: str, base_model_name: str, device: str):
    """Load fine-tuned sentence transformer"""
    if os.path.exists(model_path):
        print(f"  Loading fine-tuned model from {model_path}")
        return SentenceTransformer(model_path, device=device)
    else:
        print(f"  Fine-tuned model not found, using base model: {base_model_name}")
        return SentenceTransformer(base_model_name, device=device)


class FineTunedSimpleDenseRAG(SimpleDenseRAG):
    """SimpleDenseRAG with fine-tuned embeddings"""
    
    def __init__(self, model_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.retriever_model = load_finetuned_model(
            model_path, "all-MiniLM-L6-v2", device
        )
        self.index = None
        self.documents = []
        # Generator (template-based for now)
        self.generator = None


class FineTunedFiDRAG(FiDRAG):
    """FiDRAG with fine-tuned embeddings"""
    
    def __init__(self, model_path: str, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        # Initialize parent but override retriever
        super().__init__(device=device)
        self.device = device
        self.retriever_model = load_finetuned_model(
            model_path, "all-MiniLM-L6-v2", device
        )
        self.index = None
        self.documents = []
        # Generator (template-based for now)
        self.generator = None
        self.model = None  # FiDRAG uses 'model' attribute


def compare_hopfield_vs_finetuned_rag(
    questions: List[str],
    gold_answers: List[str],
    paragraphs: List[Dict],
    documents: List[str],
    finetuned_model_dir: str,
    alpha: float = 0.9,
    api_key: str = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    """Compare Hopfield with fine-tuned RAG models"""
    
    print("="*70)
    print("COMPARISON: HOPFIELD vs FINE-TUNED RAG")
    print("="*70)
    
    # Initialize Hopfield
    print("\n[1] Initializing Hopfield Architecture...")
    encoder = GraphHopfieldEncoder(device=device)
    graph_data = encoder.encode_graph(paragraphs=paragraphs, supporting_facts=None, max_hops=3)
    retriever = DeterministicRetriever(encoder=encoder, alpha=alpha, device=device)
    generator = APIGenerator(api_key=api_key, api_type="openai", device=device)
    print(f"  [OK] Graph: {len(graph_data['node_list'])} nodes")
    
    # Initialize fine-tuned RAG models
    print("\n[2] Initializing Fine-Tuned RAG Models...")
    
    simple_rag_path = os.path.join(finetuned_model_dir, "simple_dense_rag")
    fid_rag_path = os.path.join(finetuned_model_dir, "fid_rag")
    
    models = {}
    
    try:
        models['FineTuned_SimpleDenseRAG'] = FineTunedSimpleDenseRAG(
            model_path=simple_rag_path,
            device=device
        )
        models['FineTuned_SimpleDenseRAG'].build_index(documents)
        print(f"  [OK] Fine-tuned SimpleDenseRAG initialized")
    except Exception as e:
        print(f"  [ERROR] Failed to initialize fine-tuned SimpleDenseRAG: {e}")
    
    try:
        models['FineTuned_FiDRAG'] = FineTunedFiDRAG(
            model_path=fid_rag_path,
            device=device
        )
        models['FineTuned_FiDRAG'].build_index(documents)
        print(f"  [OK] Fine-tuned FiDRAG initialized")
    except Exception as e:
        print(f"  [ERROR] Failed to initialize fine-tuned FiDRAG: {e}")
    
    # Also include non-fine-tuned for comparison
    try:
        models['Original_SimpleDenseRAG'] = SimpleDenseRAG(device=device)
        models['Original_SimpleDenseRAG'].build_index(documents)
        print(f"  [OK] Original SimpleDenseRAG (baseline) initialized")
    except Exception as e:
        print(f"  [ERROR] Failed to initialize original SimpleDenseRAG: {e}")
    
    # Evaluate all models
    print(f"\n[3] Evaluating on {len(questions)} questions...")
    
    results = {
        'hopfield': {
            'answers': [],
            'em_scores': [],
            'f1_scores': [],
            'retrieved_counts': []
        }
    }
    
    for model_name in models:
        results[model_name] = {
            'answers': [],
            'em_scores': [],
            'f1_scores': [],
            'retrieved_counts': []
        }
    
    for i, (question, gold_answer) in enumerate(tqdm(
        zip(questions, gold_answers),
        total=len(questions),
        desc="Evaluating"
    )):
        # Evaluate Hopfield
        try:
            retrieved_nodes, retrieval_meta = retriever.retrieve(question)
            answer = generator.generate_with_hopfield_context(
                query=question,
                retrieved_nodes=retrieved_nodes,
                node_list=graph_data['node_list'],
                paragraphs=paragraphs,
                graph_data=graph_data
            )
            
            em = HotpotQAMetrics.exact_match(answer, gold_answer)
            f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
            
            results['hopfield']['answers'].append(answer)
            results['hopfield']['em_scores'].append(em)
            results['hopfield']['f1_scores'].append(f1)
            results['hopfield']['retrieved_counts'].append(len(retrieved_nodes))
        except Exception as e:
            print(f"\n  [ERROR] Hopfield failed on question {i+1}: {e}")
            results['hopfield']['answers'].append('')
            results['hopfield']['em_scores'].append(False)
            results['hopfield']['f1_scores'].append(0.0)
            results['hopfield']['retrieved_counts'].append(0)
        
        # Evaluate RAG models
        for model_name, model in models.items():
            try:
                answer, retrieved_docs = model.answer(question, top_k=10)
                
                em = HotpotQAMetrics.exact_match(answer, gold_answer)
                f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
                
                results[model_name]['answers'].append(answer)
                results[model_name]['em_scores'].append(em)
                results[model_name]['f1_scores'].append(f1)
                results[model_name]['retrieved_counts'].append(len(retrieved_docs))
            except Exception as e:
                print(f"\n  [ERROR] {model_name} failed on question {i+1}: {e}")
                results[model_name]['answers'].append('')
                results[model_name]['em_scores'].append(False)
                results[model_name]['f1_scores'].append(0.0)
                results[model_name]['retrieved_counts'].append(0)
    
    # Aggregate results
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    aggregate = {}
    for model_name, model_results in results.items():
        if model_results['em_scores']:
            aggregate[model_name] = {
                'exact_match': np.mean(model_results['em_scores']),
                'f1_score': np.mean(model_results['f1_scores']),
                'em_std': np.std(model_results['em_scores']),
                'f1_std': np.std(model_results['f1_scores']),
                'avg_retrieved': np.mean(model_results['retrieved_counts']),
                'total_examples': len(model_results['em_scores'])
            }
    
    # Print comparison table
    print("\n| Model | Exact Match | F1 Score | Avg Retrieved |")
    print("|-------|-------------|----------|---------------|")
    
    sorted_models = sorted(
        aggregate.items(),
        key=lambda x: x[1]['f1_score'],
        reverse=True
    )
    
    for model_name, metrics in sorted_models:
        em = metrics['exact_match']
        f1 = metrics['f1_score']
        avg_ret = metrics['avg_retrieved']
        print(f"| {model_name} | {em:.3f} | {f1:.3f} | {avg_ret:.1f} |")
    
    # Calculate improvements
    if 'FineTuned_SimpleDenseRAG' in aggregate and 'Original_SimpleDenseRAG' in aggregate:
        original_f1 = aggregate['Original_SimpleDenseRAG']['f1_score']
        finetuned_f1 = aggregate['FineTuned_SimpleDenseRAG']['f1_score']
        improvement = ((finetuned_f1 - original_f1) / original_f1 * 100) if original_f1 > 0 else 0
        
        print("\n" + "="*70)
        print("FINE-TUNING IMPROVEMENT")
        print("="*70)
        print(f"\nFine-Tuned vs Original SimpleDenseRAG:")
        print(f"  F1 Score: {finetuned_f1:.3f} vs {original_f1:.3f}")
        print(f"  Improvement: {improvement:+.1f}%")
    
    # Compare with Hopfield
    if 'hopfield' in aggregate:
        hopfield_f1 = aggregate['hopfield']['f1_score']
        print("\n" + "="*70)
        print("HOPFIELD vs FINE-TUNED RAG")
        print("="*70)
        
        for model_name, metrics in sorted_models:
            if model_name != 'hopfield':
                rag_f1 = metrics['f1_score']
                diff = hopfield_f1 - rag_f1
                diff_pct = (diff / rag_f1 * 100) if rag_f1 > 0 else 0
                print(f"\n{model_name}:")
                print(f"  F1: {rag_f1:.3f} vs Hopfield: {hopfield_f1:.3f}")
                print(f"  Difference: {diff:+.3f} ({diff_pct:+.1f}%)")
    
    return results, aggregate


def main():
    parser = argparse.ArgumentParser(
        description="Compare Hopfield with Fine-Tuned RAG Models"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help="Directory containing fine-tuned models"
    )
    parser.add_argument(
        "--people",
        type=str,
        nargs="+",
        default=["Steve Jobs", "Albert Einstein"],
        help="People to scrape from WikiQuote"
    )
    parser.add_argument(
        "--num_questions",
        type=int,
        default=10,
        help="Number of questions to evaluate"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.9,
        help="Determinism parameter for Hopfield"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="./results/finetuned_comparison.json",
        help="Output file for results"
    )
    
    args = parser.parse_args()
    
    # Build dataset
    print("="*70)
    print("BUILDING WIKIQUOTE DATASET")
    print("="*70)
    
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    print(f"\nScraping {len(args.people)} people...")
    kg_data = kg_wrapper.build_from_scraped_data(args.people)
    paragraphs = kg_data['paragraphs']
    documents = [p['text'] for p in paragraphs if p.get('text')]
    
    qa_pairs = kg_wrapper.create_qa_pairs()
    questions = [qa['question'] for qa in qa_pairs[:args.num_questions]]
    gold_answers = [qa['answer'] for qa in qa_pairs[:args.num_questions]]
    
    print(f"  [OK] {len(paragraphs)} paragraphs, {len(documents)} documents")
    print(f"  [OK] {len(questions)} questions")
    
    # Run comparison
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results, aggregate = compare_hopfield_vs_finetuned_rag(
        questions=questions,
        gold_answers=gold_answers,
        paragraphs=paragraphs,
        documents=documents,
        finetuned_model_dir=args.model_dir,
        alpha=args.alpha,
        api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
        device=device
    )
    
    # Save results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    output_data = {
        'per_example': results,
        'aggregate': aggregate,
        'config': {
            'people': args.people,
            'num_questions': len(questions),
            'alpha': args.alpha,
            'model_dir': args.model_dir
        }
    }
    
    with open(args.output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n  [OK] Results saved to {args.output_file}")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()

