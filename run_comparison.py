"""
Main Execution Script
Scrapes WikiQuote, builds knowledge graph, integrates with Hopfield model,
and compares with RAG models
"""
import argparse
import os
import json
from typing import List, Dict

from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph
from src.comparison_framework import ModelComparison
from src.data_loader import HotpotQADataLoader


def main():
    parser = argparse.ArgumentParser(
        description="Compare Hopfield model with RAG models on WikiQuote and HotpotQA"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key for OpenAI/Anthropic (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--api_type",
        type=str,
        default="openai",
        choices=["openai", "anthropic"],
        help="API type to use"
    )
    parser.add_argument(
        "--people",
        type=str,
        nargs="+",
        default=["Steve Jobs", "Albert Einstein", "Mahatma Gandhi", "Marie Curie", "Nelson Mandela"],
        help="People to scrape from WikiQuote"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.9,
        help="Determinism parameter for Hopfield model"
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=50,
        help="Maximum examples to evaluate"
    )
    parser.add_argument(
        "--use_hotpotqa",
        action="store_true",
        help="Also evaluate on HotpotQA dataset"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--cache_graph",
        type=str,
        default=None,
        help="Path to cached graph file (skip scraping if provided)"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("WikiQuote Knowledge Graph + Hopfield vs RAG Comparison")
    print("="*60)
    
    # Step 1: Scrape WikiQuote and build knowledge graph
    print("\n[Step 1] Building WikiQuote Knowledge Graph...")
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    if args.cache_graph and os.path.exists(args.cache_graph):
        print(f"  Loading cached graph from {args.cache_graph}...")
        scraper.load_graph(args.cache_graph)
        paragraphs = scraper.get_paragraphs_for_hopfield()
        people_data = []
    else:
        print(f"  Scraping {len(args.people)} people from WikiQuote...")
        kg_data = kg_wrapper.build_from_scraped_data(args.people)
        paragraphs = kg_data['paragraphs']
        people_data = kg_data['people_data']
        
        # Save graph
        graph_file = os.path.join(args.output_dir, "wikiquote_graph.json")
        scraper.save_graph(graph_file)
        print(f"  ✓ Graph saved to {graph_file}")
    
    print(f"  ✓ Knowledge graph built: {len(paragraphs)} paragraphs")
    
    # Step 2: Create QA pairs from WikiQuote
    print("\n[Step 2] Creating QA pairs from WikiQuote...")
    qa_pairs = kg_wrapper.create_qa_pairs()
    print(f"  ✓ Created {len(qa_pairs)} QA pairs")
    
    # Prepare documents for RAG models
    documents = [p['text'] for p in paragraphs if p.get('text')]
    print(f"  ✓ Prepared {len(documents)} documents for RAG models")
    
    # Step 3: Initialize models
    print("\n[Step 3] Initializing models...")
    comparison = ModelComparison(
        api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
        api_type=args.api_type,
        device="cuda" if __import__('torch').cuda.is_available() else "cpu"
    )
    
    print("  Initializing Hopfield model...")
    comparison.initialize_hopfield_model(alpha=args.alpha)
    print("  ✓ Hopfield model initialized")
    
    print("  Initializing RAG models...")
    comparison.initialize_rag_models()
    print(f"  ✓ Initialized {len([m for m in comparison.models.values() if m['type'] == 'rag'])} RAG models")
    
    # Step 4: Execute comparison on WikiQuote
    print("\n[Step 4] Executing comparison on WikiQuote dataset...")
    print(f"  Evaluating on {min(args.max_examples, len(qa_pairs))} examples...")
    
    wikiquote_results = comparison.compare_on_dataset(
        dataset=qa_pairs[:args.max_examples],
        documents=documents,
        paragraphs=paragraphs,
        max_examples=args.max_examples
    )
    
    # Save WikiQuote results
    wikiquote_file = os.path.join(args.output_dir, "wikiquote_comparison.json")
    comparison.save_results(wikiquote_results, wikiquote_file)
    print(f"  ✓ Results saved to {wikiquote_file}")
    
    # Generate comparison table
    table = comparison.generate_comparison_table(wikiquote_results)
    print("\n" + table)
    
    # Save table
    table_file = os.path.join(args.output_dir, "wikiquote_comparison_table.md")
    with open(table_file, 'w', encoding='utf-8') as f:
        f.write(table)
    print(f"  ✓ Comparison table saved to {table_file}")
    
    # Step 5: Evaluate on HotpotQA if requested
    if args.use_hotpotqa:
        print("\n[Step 5] Evaluating on HotpotQA dataset...")
        
        data_loader = HotpotQADataLoader()
        hotpotqa_examples = data_loader.load_examples(
            split="fullwiki",
            subset="dev",
            max_examples=args.max_examples
        )
        
        if hotpotqa_examples:
            # Prepare HotpotQA data
            hotpotqa_paragraphs = []
            hotpotqa_documents = []
            hotpotqa_qa_pairs = []
            
            for example in hotpotqa_examples:
                hotpotqa_paragraphs.extend(example['paragraphs'])
                hotpotqa_documents.extend([p['text'] for p in example['paragraphs']])
                hotpotqa_qa_pairs.append({
                    'question': example['question'],
                    'answer': example['answer'],
                    'context': [p['text'] for p in example['paragraphs']]
                })
            
            print(f"  Loaded {len(hotpotqa_examples)} HotpotQA examples")
            print(f"  Total paragraphs: {len(hotpotqa_paragraphs)}")
            
            # Evaluate on HotpotQA
            hotpotqa_results = comparison.compare_on_dataset(
                dataset=hotpotqa_qa_pairs[:args.max_examples],
                documents=hotpotqa_documents,
                paragraphs=hotpotqa_paragraphs,
                max_examples=args.max_examples
            )
            
            # Save HotpotQA results
            hotpotqa_file = os.path.join(args.output_dir, "hotpotqa_comparison.json")
            comparison.save_results(hotpotqa_results, hotpotqa_file)
            print(f"  ✓ Results saved to {hotpotqa_file}")
            
            # Generate comparison table
            hotpotqa_table = comparison.generate_comparison_table(hotpotqa_results)
            print("\n" + hotpotqa_table)
            
            hotpotqa_table_file = os.path.join(args.output_dir, "hotpotqa_comparison_table.md")
            with open(hotpotqa_table_file, 'w', encoding='utf-8') as f:
                f.write(hotpotqa_table)
            print(f"  ✓ Comparison table saved to {hotpotqa_table_file}")
        else:
            print("  ⚠ Could not load HotpotQA dataset")
    
    # Summary
    print("\n" + "="*60)
    print("COMPARISON COMPLETE")
    print("="*60)
    print(f"\nResults saved to: {args.output_dir}")
    print("\nModel Performance Summary (WikiQuote):")
    
    aggregate = wikiquote_results['aggregate']
    sorted_models = sorted(
        aggregate.items(),
        key=lambda x: x[1]['f1_score'],
        reverse=True
    )
    
    for i, (model_name, metrics) in enumerate(sorted_models, 1):
        print(f"\n{i}. {model_name}:")
        print(f"   Exact Match: {metrics['exact_match']:.3f}")
        print(f"   F1 Score: {metrics['f1_score']:.3f}")
        print(f"   Error Rate: {metrics['error_rate']:.3f}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()













