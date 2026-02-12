"""
Execute Hopfield Network Architecture on WikiQuote Knowledge Graph
This script first executes your Hopfield-based model and generates outputs,
then compares with RAG models

OPTIMIZED FOR 500 EXAMPLES:
- Checkpointing every 20 evaluations
- Batch processing and caching enabled
- Target: Complete in 1 hour
"""
import argparse
import os
import json
import time
from typing import List, Dict, Tuple
from tqdm import tqdm
from datetime import datetime

from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.api_generator import APIGenerator
from src.metrics import HotpotQAMetrics


def execute_hopfield_architecture(
    paragraphs: List[Dict],
    questions: List[str],
    api_key: str,
    alpha: float = 0.9,
    device: str = "cuda",
    output_dir: str = "./results"
) -> List[Dict]:
    """
    Execute the complete Hopfield network architecture:
    Algorithm 1: Graph-Hopfield Encoding
    Algorithm 2: α-Controlled Multi-Hop Retrieval
    Algorithm 3: Consistency-Preserving Answer Generation (via API)
    """
    print("\n" + "="*60)
    print("EXECUTING HOPFIELD NETWORK ARCHITECTURE")
    print("="*60)
    
    # Step 1: Graph-Hopfield Encoding (Algorithm 1)
    print("\n[Algorithm 1] Graph-Hopfield Encoding...")
    encoder = GraphHopfieldEncoder(device=device)
    
    graph_data = encoder.encode_graph(
        paragraphs=paragraphs,
        supporting_facts=None,
        max_hops=3
    )
    
    print(f"  [OK] Encoded {len(graph_data['node_list'])} nodes")
    print(f"  [OK] Created adjacency slices for {len(graph_data['adjacency_slices'])} hops")
    print(f"  [OK] Computed PageRank scores")
    print(f"  [OK] Weight matrix W shape: {encoder.W.shape if encoder.W is not None else 'N/A'}")
    
    # Step 2: α-Controlled Multi-Hop Retrieval (Algorithm 2)
    print(f"\n[Algorithm 2] α-Controlled Multi-Hop Retrieval (α={alpha})...")
    retriever = DeterministicRetriever(
        encoder=encoder,
        alpha=alpha,
        top_k=10,
        max_hops=3,
        device=device
    )
    
    # Step 3: API-based Generation (Algorithm 3)
    print("\n[Algorithm 3] Consistency-Preserving Answer Generation...")
    generator = APIGenerator(
        api_key=api_key,
        api_type="openai",
        device=device
    )
    
    # Execute on all questions with checkpointing
    print(f"\n[Execution] Processing {len(questions)} questions...")
    print(f"[Target] Complete in 1 hour (max {3600/len(questions):.1f} seconds per question)")
    print(f"[Checkpoint] Saving every 20 evaluations")
    
    results = []
    start_time = time.time()
    target_time = 3600  # 1 hour in seconds
    checkpoint_interval = 20
    
    for i, question in enumerate(tqdm(questions, desc="Processing")):
        try:
            question_start = time.time()
            
            # Retrieve using Hopfield network (optimized with caching)
            retrieved_nodes, retrieval_metadata = retriever.retrieve(question)
            
            # Generate answer using API with Hopfield context
            answer = generator.generate_with_hopfield_context(
                query=question,
                retrieved_nodes=retrieved_nodes,
                node_list=graph_data['node_list'],
                paragraphs=paragraphs,
                graph_data=graph_data
            )
            
            # Get retrieved context
            retrieved_context = []
            node_to_para = {f"{p['title']}_{p['paragraph_id']}": p for p in paragraphs}
            for node_idx in list(retrieved_nodes)[:5]:  # Top 5
                if node_idx < len(graph_data['node_list']):
                    node_id = graph_data['node_list'][node_idx]
                    if node_id in node_to_para:
                        retrieved_context.append(node_to_para[node_id]['text'])
            
            question_time = time.time() - question_start
            
            results.append({
                'question': question,
                'answer': answer,
                'retrieved_nodes': list(retrieved_nodes),
                'retrieved_context': retrieved_context,
                'retrieval_metadata': retrieval_metadata,
                'num_retrieved': len(retrieved_nodes),
                'processing_time': question_time
            })
            
            # Checkpoint every N evaluations
            if (i + 1) % checkpoint_interval == 0:
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                remaining = (len(questions) - i - 1) * avg_time
                progress_pct = ((i + 1) / len(questions)) * 100
                
                checkpoint_data = {
                    'checkpoint': i + 1,
                    'total_processed': i + 1,
                    'results_so_far': results,
                    'progress_pct': progress_pct,
                    'elapsed_seconds': elapsed,
                    'elapsed_minutes': elapsed / 60,
                    'avg_time_per_question': avg_time,
                    'estimated_remaining_seconds': remaining,
                    'estimated_remaining_minutes': remaining / 60,
                    'on_track_for_1hr': elapsed + remaining <= target_time,
                    'timestamp': datetime.now().isoformat()
                }
                
                checkpoint_file = os.path.join(output_dir, f"wikiquote_checkpoint_{i+1}.json")
                with open(checkpoint_file, 'w', encoding='utf-8') as f:
                    json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
                
                tqdm.write(f"\n  [CHECKPOINT] Saved checkpoint at {i+1}/{len(questions)} ({progress_pct:.1f}%)")
                tqdm.write(f"  [TIMING] Elapsed: {elapsed/60:.1f}min | Avg: {avg_time:.2f}s/q | ETA: {remaining/60:.1f}min")
                if elapsed + remaining <= target_time:
                    tqdm.write(f"  [OK] On track for 1-hour target")
                else:
                    tqdm.write(f"  [WARNING] May exceed 1-hour target by {(elapsed + remaining - target_time)/60:.1f}min")
            
        except Exception as e:
            print(f"\n  ⚠ Error processing question {i+1}: {e}")
            results.append({
                'question': question,
                'answer': f"[Error: {str(e)}]",
                'retrieved_nodes': [],
                'retrieved_context': [],
                'error': str(e),
                'processing_time': 0.0
            })
    
    total_time = time.time() - start_time
    print(f"\n[COMPLETE] Processed {len(results)} questions in {total_time/60:.1f} minutes")
    if total_time <= target_time:
        print(f"[OK] Target achieved: Completed within 1 hour!")
    else:
        print(f"[WARNING] Exceeded 1-hour target by {(total_time - target_time)/60:.1f} minutes")
    
    return results, graph_data


def display_results(results: List[Dict], graph_data: Dict):
    """Display execution results"""
    print("\n" + "="*60)
    print("HOPFIELD ARCHITECTURE EXECUTION RESULTS")
    print("="*60)
    
    for i, result in enumerate(results, 1):
        print(f"\n[Example {i}]")
        print(f"Question: {result['question']}")
        print(f"Answer: {result['answer']}")
        print(f"Retrieved Nodes: {result['num_retrieved']}")
        
        if result.get('retrieved_context'):
            print(f"Top Retrieved Context:")
            for j, ctx in enumerate(result['retrieved_context'][:2], 1):
                print(f"  {j}. {ctx[:150]}...")
        
        if 'retrieval_metadata' in result:
            meta = result['retrieval_metadata']
            print(f"Retrieval: Initial={meta.get('initial_count', 0)}, "
                  f"Expanded={meta.get('expanded_count', 0)}, "
                  f"Filtered={meta.get('filtered_count', 0)}")
    
    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Total Questions: {len(results)}")
    print(f"Average Retrieved Nodes: {sum(r['num_retrieved'] for r in results) / len(results):.2f}")
    print(f"Graph Nodes: {len(graph_data['node_list'])}")
    print(f"Graph Edges: {sum(len(adj) for adj in graph_data['adjacency_slices'].values())}")


def main():
    parser = argparse.ArgumentParser(
        description="Execute Hopfield Network Architecture on WikiQuote Knowledge Graph"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--people",
        type=str,
        nargs="+",
        default=[
            "Steve Jobs", "Albert Einstein", "Mahatma Gandhi", "Marie Curie",
            "Leonardo da Vinci", "Isaac Newton", "Charles Darwin", "Galileo Galilei",
            "Nelson Mandela", "Martin Luther King", "Winston Churchill", "Abraham Lincoln",
            "Thomas Edison", "Nikola Tesla", "Pablo Picasso", "William Shakespeare",
            "Plato", "Aristotle", "Confucius", "Buddha"
        ],
        help="People to scrape from WikiQuote (more people = more QA pairs)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.9,
        help="Determinism parameter α [0,1]"
    )
    parser.add_argument(
        "--num_questions",
        type=int,
        default=500,
        help="Number of questions to generate and answer (default: 500)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="Output directory"
    )
    parser.add_argument(
        "--cache_graph",
        type=str,
        default=None,
        help="Path to cached graph (skip scraping)"
    )
    parser.add_argument(
        "--compare_rag",
        action="store_true",
        help="After execution, compare with RAG models"
    )
    
    args = parser.parse_args()
    
    # Get API key
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Warning: No API key provided. Set OPENAI_API_KEY or use --api_key")
        print("Generation will use fallback template-based answers.")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Step 1: Build WikiQuote Knowledge Graph
    print("="*60)
    print("BUILDING WIKIQUOTE KNOWLEDGE GRAPH")
    print("="*60)
    
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    if args.cache_graph and os.path.exists(args.cache_graph):
        print(f"\nLoading cached graph from {args.cache_graph}...")
        scraper.load_graph(args.cache_graph)
        paragraphs = scraper.get_paragraphs_for_hopfield()
    else:
        print(f"\nScraping {len(args.people)} people from WikiQuote...")
        kg_data = kg_wrapper.build_from_scraped_data(args.people)
        paragraphs = kg_data['paragraphs']
        
        # Save graph
        graph_file = os.path.join(args.output_dir, "wikiquote_graph.json")
        scraper.save_graph(graph_file)
        print(f"  [OK] Graph saved to {graph_file}")
    
    print(f"  [OK] Knowledge graph: {len(paragraphs)} paragraphs")
    
    # Step 2: Create questions from WikiQuote data
    print("\n" + "="*60)
    print("CREATING QUESTION-ANSWER PAIRS")
    print("="*60)
    
    qa_pairs = kg_wrapper.create_qa_pairs()
    questions = [qa['question'] for qa in qa_pairs[:args.num_questions]]
    gold_answers = [qa['answer'] for qa in qa_pairs[:args.num_questions]]
    
    print(f"  [OK] Created {len(questions)} questions")
    
    # Step 3: Execute Hopfield Architecture
    device = "cuda" if __import__('torch').cuda.is_available() else "cpu"
    print(f"\n[Device] Using {device.upper()}")
    if device == "cuda":
        print(f"[OK] GPU acceleration enabled for faster processing")
    else:
        print(f"[WARNING] CPU mode - consider using GPU for faster processing")
    
    results, graph_data = execute_hopfield_architecture(
        paragraphs=paragraphs,
        questions=questions,
        api_key=api_key,
        alpha=args.alpha,
        device=device,
        output_dir=args.output_dir
    )
    
    # Step 4: Evaluate against gold answers
    print("\n" + "="*60)
    print("EVALUATION AGAINST GOLD ANSWERS")
    print("="*60)
    
    em_scores = []
    f1_scores = []
    
    for result, gold in zip(results, gold_answers):
        answer = result['answer']
        em = HotpotQAMetrics.exact_match(answer, gold)
        f1 = HotpotQAMetrics.token_f1(answer, gold)
        em_scores.append(em)
        f1_scores.append(f1)
    
    avg_em = sum(em_scores) / len(em_scores) if em_scores else 0.0
    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    
    print(f"\nExact Match: {avg_em:.3f} ({sum(em_scores)}/{len(em_scores)})")
    print(f"F1 Score: {avg_f1:.3f}")
    
    # Step 5: Display results
    display_results(results, graph_data)
    
    # Step 6: Save results
    output_file = os.path.join(args.output_dir, "hopfield_execution_results.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'results': results,
            'gold_answers': gold_answers,
            'metrics': {
                'exact_match': avg_em,
                'f1_score': avg_f1,
                'num_questions': len(questions)
            },
            'graph_stats': {
                'num_nodes': len(graph_data['node_list']),
                'num_paragraphs': len(paragraphs)
            }
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n  [OK] Results saved to {output_file}")
    
    # Step 7: Compare with RAG if requested
    if args.compare_rag:
        print("\n" + "="*60)
        print("COMPARING WITH RAG MODELS")
        print("="*60)
        
        from src.comparison_framework import ModelComparison
        
        # Prepare documents for RAG
        documents = [p['text'] for p in paragraphs if p.get('text')]
        qa_pairs_for_rag = [
            {'question': q, 'answer': g} 
            for q, g in zip(questions, gold_answers)
        ]
        
        # Initialize comparison
        comparison = ModelComparison(
            api_key=api_key,
            api_type="openai",
            device=device
        )
        comparison.initialize_hopfield_model(alpha=args.alpha)
        comparison.initialize_rag_models()
        
        # Compare
        comparison_results = comparison.compare_on_dataset(
            dataset=qa_pairs_for_rag,
            documents=documents,
            paragraphs=paragraphs,
            max_examples=args.num_questions
        )
        
        # Display comparison
        table = comparison.generate_comparison_table(comparison_results)
        print("\n" + table)
        
        # Save comparison
        comparison_file = os.path.join(args.output_dir, "hopfield_vs_rag_comparison.json")
        comparison.save_results(comparison_results, comparison_file)
        print(f"\n  [OK] Comparison saved to {comparison_file}")
    
    print("\n" + "="*60)
    print("EXECUTION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()

