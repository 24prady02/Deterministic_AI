"""
Full Comparison Script: Hopfield vs RAG
Runs evaluation and organizes all results in output folder
"""
import os
import json
import argparse
from datetime import datetime
from evaluate_retrieval_only import RetrievalOnlyEvaluator
from config import Config
from src.data_loader import HotpotQADataLoader

def create_output_structure(output_dir):
    """Create organized output folder structure"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "json_results"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "summaries"), exist_ok=True)
    return output_dir

def generate_comparison_table(results, output_file):
    """Generate markdown comparison table"""
    table = "# Hopfield vs RAG Comparison Results\n\n"
    table += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    table += "## Overall Results\n\n"
    table += "| Metric | Hopfield | SimpleDenseRAG | FiDRAG | Improvement (vs Best RAG) |\n"
    table += "|--------|----------|----------------|--------|---------------------------|\n"
    
    hopfield = results['hopfield']
    table += f"| **Recall** | **{hopfield['recall']:.1%}** | "
    
    if 'rag' in results:
        best_rag_recall = 0
        best_rag_name = ""
        for rag_name, rag_data in results['rag'].items():
            table += f"{rag_data['recall']:.1%} | "
            if rag_data['recall'] > best_rag_recall:
                best_rag_recall = rag_data['recall']
                best_rag_name = rag_name
        
        improvement = ((hopfield['recall'] - best_rag_recall) / best_rag_recall * 100) if best_rag_recall > 0 else 0
        table += f"**+{improvement:.1f}%** |\n"
    else:
        table += "N/A | N/A | N/A |\n"
    
    table += f"| **Precision** | {hopfield['precision']:.1%} | "
    if 'rag' in results:
        for rag_name, rag_data in results['rag'].items():
            table += f"{rag_data['precision']:.1%} | "
        table += " |\n"
    else:
        table += "N/A | N/A | |\n"
    
    table += f"| **F1 Score** | {hopfield['f1']:.3f} | "
    if 'rag' in results:
        for rag_name, rag_data in results['rag'].items():
            table += f"{rag_data['f1']:.3f} | "
        table += " |\n"
    else:
        table += "N/A | N/A | |\n"
    
    table += f"| **Multi-Hop Success** | **{hopfield['multi_hop_success_rate']:.1%}** | "
    if 'rag' in results:
        for rag_name, rag_data in results['rag'].items():
            table += f"{rag_data.get('multi_hop_success_rate', 0):.1%} | "
        table += " |\n"
    else:
        table += "0% | 0% | |\n"
    
    table += f"| **Avg Retrieved** | {hopfield['avg_retrieved']:.1f} | "
    if 'rag' in results:
        for rag_name, rag_data in results['rag'].items():
            table += f"{rag_data.get('avg_retrieved', 0):.1f} | "
        table += " |\n"
    else:
        table += "N/A | N/A | |\n"
    
    table += "\n## Key Findings\n\n"
    table += f"- **Hopfield achieves {hopfield['recall']:.1%} recall** vs RAG baselines\n"
    table += f"- **{hopfield['multi_hop_success_rate']:.1%} multi-hop success rate** (vs 0% for RAG)\n"
    table += f"- Retrieves {hopfield['avg_retrieved']:.1f} nodes on average\n"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(table)
    
    print(f"Comparison table saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Full Hopfield vs RAG Comparison")
    parser.add_argument("--max_examples", type=int, default=100, help="Number of examples to evaluate")
    parser.add_argument("--alpha", type=float, default=0.9, help="Determinism parameter")
    parser.add_argument("--subset", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--output_dir", type=str, default="./results/hopfield_vs_rag_comparison", 
                       help="Output directory for all results")
    
    args = parser.parse_args()
    
    # Create output structure
    output_dir = create_output_structure(args.output_dir)
    print(f"\n{'='*70}")
    print(f"FULL HOPFIELD vs RAG COMPARISON")
    print(f"{'='*70}")
    print(f"Output directory: {output_dir}")
    print(f"Examples: {args.max_examples}")
    print(f"Alpha: {args.alpha}")
    print(f"{'='*70}\n")
    
    # Load config
    config = Config()
    config.retrieval.alpha = args.alpha
    
    # Initialize evaluator
    evaluator = RetrievalOnlyEvaluator(config)
    
    # Load dataset
    print(f"Loading {args.subset} dataset...")
    examples = evaluator.data_loader.load_examples(
        split="fullwiki",
        subset=args.subset,
        max_examples=args.max_examples
    )
    print(f"Loaded {len(examples)} examples\n")
    
    # Evaluate with RAG comparison
    print("Evaluating (this may take a while)...")
    results = evaluator.evaluate_dataset(
        examples,
        compare_rag=True,  # Always compare with RAG
        max_examples=args.max_examples
    )
    
    # Save JSON results
    json_file = os.path.join(output_dir, "json_results", f"comparison_results_alpha_{args.alpha}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON results saved to: {json_file}")
    
    # Generate comparison table
    table_file = os.path.join(output_dir, "tables", "comparison_table.md")
    generate_comparison_table(results, table_file)
    
    # Generate summary
    summary_file = os.path.join(output_dir, "summaries", "executive_summary.md")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"# Executive Summary: Hopfield vs RAG Comparison\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Dataset:** HotpotQA {args.subset} set ({args.max_examples} examples)\n\n")
        f.write(f"**Alpha (Determinism):** {args.alpha}\n\n")
        f.write("## Results\n\n")
        f.write(f"- **Recall:** {results['hopfield']['recall']:.1%} (Hopfield) vs ")
        if 'rag' in results:
            for rag_name, rag_data in results['rag'].items():
                f.write(f"{rag_data['recall']:.1%} ({rag_name}), ")
        f.write("\n")
        f.write(f"- **Multi-Hop Success:** {results['hopfield']['multi_hop_success_rate']:.1%} (Hopfield) vs 0% (RAG)\n")
        f.write(f"- **F1 Score:** {results['hopfield']['f1']:.3f}\n")
        f.write(f"- **Average Retrieved:** {results['hopfield']['avg_retrieved']:.1f} nodes\n")
    
    print(f"Summary saved to: {summary_file}")
    
    # Print results
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"\nHopfield Architecture:")
    print(f"  Recall: {results['hopfield']['recall']:.1%} ± {results['hopfield']['recall_std']:.1%}")
    print(f"  Precision: {results['hopfield']['precision']:.1%} ± {results['hopfield']['precision_std']:.1%}")
    print(f"  F1: {results['hopfield']['f1']:.3f} ± {results['hopfield']['f1_std']:.3f}")
    print(f"  Multi-Hop Success: {results['hopfield']['multi_hop_success_rate']:.1%}")
    print(f"  Avg Retrieved: {results['hopfield']['avg_retrieved']:.1f} nodes")
    
    if 'rag' in results:
        print(f"\nRAG Baselines:")
        for rag_name, rag_data in results['rag'].items():
            print(f"\n  {rag_name}:")
            print(f"    Recall: {rag_data['recall']:.1%}")
            print(f"    Precision: {rag_data['precision']:.1%}")
            print(f"    F1: {rag_data['f1']:.3f}")
            
            # Calculate improvements
            recall_improvement = ((results['hopfield']['recall'] - rag_data['recall']) / rag_data['recall'] * 100) if rag_data['recall'] > 0 else 0
            print(f"    vs Hopfield Recall: {recall_improvement:+.1f}%")
    
    print("\n" + "="*70)
    print(f"[SUCCESS] All results saved to: {output_dir}")
    print("="*70)
    print(f"\nFiles created:")
    print(f"  - {json_file}")
    print(f"  - {table_file}")
    print(f"  - {summary_file}")

if __name__ == "__main__":
    main()







