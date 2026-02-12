"""
Calculate Recall, Precision, F1, and Multi-Hop Success from WikiQuote Checkpoint Files
======================================================================================
This script loads all wikiquote_checkpoint_*.json files and computes comprehensive metrics.
"""

import json
import os
import glob
import numpy as np
from typing import List, Dict, Set, Tuple
from collections import defaultdict
from datetime import datetime

def extract_gold_answer_from_question(question: str, graph_data: Dict = None) -> str:
    """Extract gold answer from question (for WikiQuote 'Who said' questions)"""
    # For "Who said..." questions, extract the person name
    if 'Who said' in question:
        # Try to extract from the quote in the question
        # Format: "Who said \"Quote text...\"?"
        import re
        # Look for quote text and try to find person name
        quote_match = re.search(r'Who said "([^"]+)"', question)
        if quote_match:
            quote_start = quote_match.group(1)
            # Check if quote starts with "PersonName:"
            if ':' in quote_start:
                person_name = quote_start.split(':')[0].strip()
                # Clean up person name (remove common prefixes)
                person_name = person_name.replace('Jobs', 'Steve Jobs').replace('Einstein', 'Albert Einstein')
                return person_name
            # Try to match quote with graph data
            if graph_data and 'nodes' in graph_data:
                quote_lower = quote_start.lower()[:50]  # First 50 chars
                for node in graph_data['nodes']:
                    quotes = node.get('quotes', [])
                    for quote in quotes:
                        if quote.lower().startswith(quote_lower):
                            return node.get('name', '')
    
    # For "What did X say about..." or "Complete the quote by X..."
    if 'Complete the quote' in question or 'What did' in question:
        import re
        # Try to extract person name
        name_match = re.search(r'(?:by|from|about)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', question)
        if name_match:
            return name_match.group(1)
    
    return ""

def compute_wikiquote_metrics_from_result(result: Dict, paragraphs: List[Dict], node_list: List[str], graph_data: Dict = None) -> Dict:
    """Compute recall, precision, F1, and multi-hop success for a single result"""
    # Get retrieved node IDs
    retrieved_node_ids = set()
    retrieved_nodes = result.get('retrieved_nodes', [])
    
    for node_idx in retrieved_nodes:
        if isinstance(node_idx, int) and node_idx < len(node_list):
            retrieved_node_ids.add(node_list[node_idx])
        elif isinstance(node_idx, str):
            retrieved_node_ids.add(node_idx)
    
    # Get gold answer - check multiple possible fields
    gold_answer = result.get('gold_answer', '')
    if not gold_answer:
        gold_answer = result.get('answer', '')
    if not gold_answer:
        # Try to extract from question
        question = result.get('question', '')
        gold_answer = extract_gold_answer_from_question(question, graph_data)
    
    # Find gold nodes: nodes that contain quotes from the person (answer)
    gold_node_ids = set()
    answer_lower = gold_answer.lower() if gold_answer else ""
    
    if answer_lower and graph_data:
        # Use graph data to find nodes from this person
        if 'nodes' in graph_data:
            for node in graph_data['nodes']:
                node_id = node.get('id', '')
                node_name = node.get('name', '').lower()
                
                # If this node is the person we're looking for
                if answer_lower in node_name or node_name in answer_lower or node_id.lower() == answer_lower:
                    # All quotes from this person are gold nodes
                    # Find all paragraphs from this person
                    person_name = node.get('name', node_id)
                    for para in paragraphs:
                        para_title = para.get('title', '').lower()
                        if para_title == answer_lower or person_name.lower() in para_title or para_title in person_name.lower():
                            para_node_id = f"{para['title']}_{para['paragraph_id']}"
                            gold_node_ids.add(para_node_id)
                    
                    # Also add direct node matches if node_list uses person names
                    for idx, node_id_in_list in enumerate(node_list):
                        if isinstance(node_id_in_list, str):
                            if answer_lower in node_id_in_list.lower() or person_name.lower() in node_id_in_list.lower():
                                gold_node_ids.add(node_id_in_list)
                        elif node_id_in_list == idx and person_name.lower() == answer_lower:
                            # If node_list is just indices, we need paragraphs
                            pass
    
    # Fallback: if no graph_data, use paragraph matching
    if len(gold_node_ids) == 0 and answer_lower:
        for para in paragraphs:
            para_text_lower = para.get('text', '').lower()
            para_title_lower = para.get('title', '').lower()
            node_id = f"{para['title']}_{para['paragraph_id']}"
            
            # If answer is a person name, check if paragraph is from that person
            if answer_lower in para_title_lower or para_title_lower in answer_lower:
                gold_node_ids.add(node_id)
            
            # If answer text appears in paragraph
            if len(answer_lower) > 10 and answer_lower in para_text_lower:
                gold_node_ids.add(node_id)
            
            # If answer is short (likely a name), check if it's in the paragraph
            if len(answer_lower.split()) <= 3 and answer_lower in para_text_lower:
                gold_node_ids.add(node_id)
    
    # Compute recall, precision, F1
    if len(gold_node_ids) > 0:
        true_positives = len(retrieved_node_ids & gold_node_ids)
        recall = true_positives / len(gold_node_ids) if len(gold_node_ids) > 0 else 0.0
        precision = true_positives / len(retrieved_node_ids) if len(retrieved_node_ids) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    else:
        # Fallback: check if answer words appear in retrieved nodes
        answer_words = set(answer_lower.split()) if answer_lower else set()
        if len(answer_words) > 0:
            relevant_retrieved = 0
            for node_id in retrieved_node_ids:
                for para in paragraphs:
                    if f"{para['title']}_{para['paragraph_id']}" == node_id:
                        para_text_lower = para.get('text', '').lower()
                        if any(word in para_text_lower for word in answer_words if len(word) > 3):
                            relevant_retrieved += 1
                            break
            
            precision = relevant_retrieved / len(retrieved_node_ids) if len(retrieved_node_ids) > 0 else 0.0
            recall = 0.0  # Can't compute recall without gold nodes
            f1 = 0.0
        else:
            recall = 0.0
            precision = 0.0
            f1 = 0.0
    
    # Multi-hop success: Check if retrieved nodes span multiple people
    retrieved_people = set()
    for node_id in retrieved_node_ids:
        if '_' in node_id:
            parts = node_id.split('_')
            if len(parts) >= 2:
                person_name = '_'.join(parts[:-1])  # Everything except last part
                retrieved_people.add(person_name)
    
    multi_hop_success = 1.0 if len(retrieved_people) >= 2 else 0.0
    
    return {
        'recall': recall,
        'precision': precision,
        'f1': f1,
        'multi_hop_success': multi_hop_success,
        'num_retrieved': len(retrieved_node_ids),
        'num_gold': len(gold_node_ids),
        'true_positives': len(retrieved_node_ids & gold_node_ids) if len(gold_node_ids) > 0 else 0
    }

def load_graph_data(graph_file: str = "./results/wikiquote_graph.json") -> Tuple[List[Dict], List[str]]:
    """Load graph data to get paragraphs and node_list"""
    paragraphs = []
    node_list = []
    
    if os.path.exists(graph_file):
        print(f"[INFO] Loading graph data from {graph_file}...")
        try:
            with open(graph_file, 'r', encoding='utf-8') as f:
                graph_data = json.load(f)
            
            # Extract nodes - graph has nodes with type "quote" that have person and text
            if 'nodes' in graph_data:
                for node in graph_data['nodes']:
                    node_id = node.get('id', '')
                    if node_id:
                        node_list.append(node_id)
                        # Extract paragraph info from quote nodes
                        if node.get('type') == 'quote':
                            person = node.get('person', '')
                            text = node.get('text', '')
                            if person and text:
                                # Extract quote index from node_id (e.g., "Steve Jobs_quote_0" -> 0)
                                quote_idx = 0
                                if '_quote_' in node_id:
                                    try:
                                        quote_idx = int(node_id.split('_quote_')[-1])
                                    except:
                                        pass
                                paragraphs.append({
                                    'title': person,
                                    'paragraph_id': quote_idx,
                                    'text': text
                                })
            
            print(f"[OK] Loaded {len(node_list)} nodes from graph")
        except Exception as e:
            print(f"[WARNING] Could not load graph data: {e}")
    
    return paragraphs, node_list

def load_all_checkpoints(checkpoint_dir: str = ".") -> Tuple[List[Dict], Dict]:
    """Load all checkpoint files and extract results"""
    checkpoint_files = sorted(glob.glob(os.path.join(checkpoint_dir, "wikiquote_checkpoint_*.json")))
    
    if not checkpoint_files:
        print(f"[ERROR] No checkpoint files found in {checkpoint_dir}")
        return [], {}
    
    print(f"[OK] Found {len(checkpoint_files)} checkpoint files")
    
    all_results = []
    latest_checkpoint = None
    paragraphs = []
    node_list = []
    
    # Load the latest checkpoint to get full results
    # Sort by checkpoint number (extract number from filename)
    def get_checkpoint_num(filename):
        import re
        match = re.search(r'checkpoint_(\d+)', filename)
        return int(match.group(1)) if match else 0
    
    checkpoint_files_sorted = sorted(checkpoint_files, key=get_checkpoint_num)
    latest_file = checkpoint_files_sorted[-1]
    print(f"[INFO] Loading latest checkpoint: {latest_file}")
    
    with open(latest_file, 'r', encoding='utf-8') as f:
        latest_checkpoint = json.load(f)
    
    # Extract results from latest checkpoint (it should have all results)
    if 'results_so_far' in latest_checkpoint:
        all_results = latest_checkpoint['results_so_far']
        print(f"[OK] Loaded {len(all_results)} results from latest checkpoint")
    else:
        # Try to load from all checkpoints
        print("[INFO] Latest checkpoint doesn't have 'results_so_far', loading from all checkpoints...")
        for checkpoint_file in checkpoint_files:
            try:
                with open(checkpoint_file, 'r', encoding='utf-8') as f:
                    checkpoint_data = json.load(f)
                    if 'results_so_far' in checkpoint_data:
                        # Merge results, avoiding duplicates
                        for result in checkpoint_data['results_so_far']:
                            # Check if we already have this result
                            question = result.get('question', '')
                            if not any(r.get('question', '') == question for r in all_results):
                                all_results.append(result)
            except Exception as e:
                print(f"[WARNING] Error loading {checkpoint_file}: {e}")
                continue
    
    # Try to get paragraphs and node_list from checkpoint or need to reconstruct
    # For now, we'll try to extract from results
    if all_results:
        # Try to get paragraphs from first result if available
        first_result = all_results[0]
        if 'retrieved_context' in first_result:
            # We'll need to reconstruct paragraphs from the graph
            pass
    
    return all_results, {
        'total_checkpoints': len(checkpoint_files),
        'latest_checkpoint': latest_file,
        'checkpoint_info': latest_checkpoint.get('checkpoint', 0) if latest_checkpoint else 0
    }

def compute_metrics_from_results(results: List[Dict], paragraphs: List[Dict] = None, node_list: List[str] = None, graph_data: Dict = None) -> Dict:
    """Compute comprehensive metrics from results"""
    if not results:
        return {}
    
    # If node_list not provided, try to reconstruct from results
    if node_list is None or len(node_list) == 0:
        # Get max node index from all results
        max_node_idx = 0
        for result in results:
            retrieved_nodes = result.get('retrieved_nodes', [])
            for node_idx in retrieved_nodes:
                if isinstance(node_idx, int) and node_idx > max_node_idx:
                    max_node_idx = node_idx
        
        # Create node_list with placeholder IDs
        node_list = [f"node_{i}" for i in range(max_node_idx + 1)]
        print(f"[INFO] Reconstructed node_list with {len(node_list)} nodes")
    
    # If paragraphs not provided, try to reconstruct
    if paragraphs is None or len(paragraphs) == 0:
        # Try to extract from node_list
        paragraphs = []
        for node_id in node_list:
            if '_' in node_id and not node_id.startswith('node_'):
                parts = node_id.split('_')
                if len(parts) >= 2:
                    title = '_'.join(parts[:-1])
                    para_id = int(parts[-1]) if parts[-1].isdigit() else 0
                    paragraphs.append({
                        'title': title,
                        'paragraph_id': para_id,
                        'text': ''  # Text not available
                    })
            else:
                # Placeholder paragraph
                paragraphs.append({
                    'title': 'unknown',
                    'paragraph_id': 0,
                    'text': ''
                })
    
    # Compute metrics for each result
    all_metrics = []
    for result in results:
        metrics = compute_wikiquote_metrics_from_result(result, paragraphs, node_list, graph_data)
        all_metrics.append(metrics)
    
    # Aggregate metrics
    recall_list = [m['recall'] for m in all_metrics]
    precision_list = [m['precision'] for m in all_metrics]
    f1_list = [m['f1'] for m in all_metrics]
    multi_hop_success_list = [m['multi_hop_success'] for m in all_metrics]
    
    avg_recall = np.mean(recall_list) if recall_list else 0.0
    avg_precision = np.mean(precision_list) if precision_list else 0.0
    avg_f1 = np.mean(f1_list) if f1_list else 0.0
    avg_multi_hop_success = np.mean(multi_hop_success_list) if multi_hop_success_list else 0.0
    
    std_recall = np.std(recall_list) if recall_list else 0.0
    std_precision = np.std(precision_list) if precision_list else 0.0
    std_f1 = np.std(f1_list) if f1_list else 0.0
    
    return {
        'recall': float(avg_recall),
        'precision': float(avg_precision),
        'f1': float(avg_f1),
        'multi_hop_success': float(avg_multi_hop_success),
        'std_recall': float(std_recall),
        'std_precision': float(std_precision),
        'std_f1': float(std_f1),
        'num_examples': len(results),
        'individual_metrics': all_metrics
    }

def main():
    """Main function to calculate metrics from checkpoints"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Calculate metrics from WikiQuote checkpoint files')
    parser.add_argument('--checkpoint_dir', type=str, default='.',
                       help='Directory containing checkpoint files')
    parser.add_argument('--output_file', type=str, default='wikiquote_metrics_from_checkpoints.json',
                       help='Output file for computed metrics')
    
    args = parser.parse_args()
    
    print("="*80)
    print("WIKIQUOTE METRICS CALCULATOR FROM CHECKPOINTS")
    print("="*80)
    
    # Load graph data
    print("\n[Step 1] Loading graph data...")
    paragraphs, node_list = load_graph_data()
    
    # Load graph JSON if available
    graph_data = None
    graph_file = "./results/wikiquote_graph.json"
    if os.path.exists(graph_file):
        try:
            with open(graph_file, 'r', encoding='utf-8') as f:
                graph_data = json.load(f)
            print(f"[OK] Loaded graph data from {graph_file}")
        except Exception as e:
            print(f"[WARNING] Could not load graph JSON: {e}")
    
    # Load all checkpoints
    print("\n[Step 2] Loading checkpoint files...")
    results, checkpoint_info = load_all_checkpoints(args.checkpoint_dir)
    
    if not results:
        print("\n[ERROR] No results found in checkpoint files!")
        return
    
    print(f"\n[OK] Loaded {len(results)} results from {checkpoint_info['total_checkpoints']} checkpoint files")
    print(f"[INFO] Latest checkpoint: {checkpoint_info['latest_checkpoint']}")
    print(f"[INFO] Total processed: {checkpoint_info['checkpoint_info']}")
    
    # Reconstruct node_list from results if needed
    if not node_list or len(node_list) == 0:
        max_node_idx = 0
        for result in results:
            retrieved_nodes = result.get('retrieved_nodes', [])
            for node_idx in retrieved_nodes:
                if isinstance(node_idx, int) and node_idx > max_node_idx:
                    max_node_idx = node_idx
        node_list = [f"node_{i}" for i in range(max_node_idx + 1)]
        print(f"[INFO] Reconstructed node_list with {len(node_list)} nodes")
    
    # Compute metrics
    print("\n[Step 3] Computing metrics (Recall, Precision, F1, Multi-Hop Success)...")
    metrics = compute_metrics_from_results(results, paragraphs, node_list, graph_data)
    
    if not metrics:
        print("\n[ERROR] Failed to compute metrics!")
        return
    
    # Display results
    print("\n" + "="*80)
    print("COMPUTED METRICS")
    print("="*80)
    print(f"\nTotal Examples: {metrics['num_examples']}")
    print(f"\nOverall Metrics:")
    print(f"  Recall: {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%) ± {metrics['std_recall']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%) ± {metrics['std_precision']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%) ± {metrics['std_f1']:.4f}")
    print(f"  Multi-Hop Success Rate: {metrics['multi_hop_success']:.4f} ({metrics['multi_hop_success']*100:.2f}%)")
    
    # Save results
    print(f"\n[Step 4] Saving metrics to {args.output_file}...")
    output_data = {
        'computed_at': datetime.now().isoformat(),
        'source_checkpoints': checkpoint_info,
        'metrics': {
            'recall': metrics['recall'],
            'precision': metrics['precision'],
            'f1': metrics['f1'],
            'multi_hop_success': metrics['multi_hop_success'],
            'std_recall': metrics['std_recall'],
            'std_precision': metrics['std_precision'],
            'std_f1': metrics['std_f1'],
            'num_examples': metrics['num_examples']
        },
        'individual_results': [
            {
                'question': r.get('question', ''),
                'recall': m['recall'],
                'precision': m['precision'],
                'f1': m['f1'],
                'multi_hop_success': m['multi_hop_success'],
                'num_retrieved': m['num_retrieved'],
                'num_gold': m['num_gold'],
                'true_positives': m['true_positives']
            }
            for r, m in zip(results, metrics['individual_metrics'])
        ]
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Metrics saved to {args.output_file}")
    
    # Create summary report
    summary_file = args.output_file.replace('.json', '_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("WIKIQUOTE METRICS SUMMARY (FROM CHECKPOINTS)\n")
        f.write("="*80 + "\n\n")
        f.write(f"Computed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Source: {checkpoint_info['total_checkpoints']} checkpoint files\n")
        f.write(f"Total Examples: {metrics['num_examples']}\n\n")
        f.write("METRICS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Recall: {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%) ± {metrics['std_recall']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%) ± {metrics['std_precision']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1']:.4f} ({metrics['f1']*100:.2f}%) ± {metrics['std_f1']:.4f}\n")
        f.write(f"Multi-Hop Success Rate: {metrics['multi_hop_success']:.4f} ({metrics['multi_hop_success']*100:.2f}%)\n")
    
    print(f"[OK] Summary report saved to {summary_file}")
    
    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()
