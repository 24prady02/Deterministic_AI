"""
Comprehensive Multi-Hop Strategy Comparison
Compares Hopfield Architecture with multiple multi-hop QA strategies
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
from src.api_generator import APIGenerator
from src.rag_models import SimpleDenseRAG, FiDRAG, DenseRAG
from src.metrics import HotpotQAMetrics
from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph


class MultiHopStrategyComparison:
    """Compare multiple multi-hop retrieval strategies"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_type: str = "openai",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.api_key = api_key
        self.api_type = api_type
        self.results = {}
        
    def initialize_strategies(self, alpha: float = 0.9):
        """Initialize all multi-hop strategies"""
        strategies = {}
        
        # 1. Hopfield Architecture (Our method)
        print("  [1/7] Initializing Hopfield Architecture...")
        encoder = GraphHopfieldEncoder(device=self.device)
        retriever = DeterministicRetriever(
            encoder=encoder,
            alpha=alpha,
            device=self.device
        )
        generator = APIGenerator(
            api_key=self.api_key,
            api_type=self.api_type,
            device=self.device
        )
        strategies['Hopfield'] = {
            'type': 'hopfield',
            'encoder': encoder,
            'retriever': retriever,
            'generator': generator
        }
        
        # 2. Simple Dense RAG (Baseline - Single-hop)
        print("  [2/7] Initializing SimpleDenseRAG (Single-hop baseline)...")
        strategies['SimpleDenseRAG'] = {
            'type': 'rag',
            'model': SimpleDenseRAG(device=self.device)
        }
        
        # 3. FiD RAG (Multi-document fusion)
        print("  [3/7] Initializing FiDRAG (Multi-document fusion)...")
        try:
            strategies['FiDRAG'] = {
                'type': 'rag',
                'model': FiDRAG(device=self.device)
            }
        except Exception as e:
            print(f"    Warning: FiDRAG failed: {e}")
        
        # 4. DPR-based RAG
        print("  [4/7] Initializing DPR RAG...")
        try:
            strategies['DPR_RAG'] = {
                'type': 'rag',
                'model': DenseRAG(device=self.device)
            }
        except Exception as e:
            print(f"    Warning: DPR RAG failed: {e}")
        
        # 5. Iterative Retrieval (Simulated - multiple rounds)
        print("  [5/7] Initializing Iterative Retrieval...")
        strategies['IterativeRetrieval'] = {
            'type': 'iterative',
            'base_rag': SimpleDenseRAG(device=self.device)
        }
        
        # 6. Graph-based Retrieval (Simple - without Hopfield)
        print("  [6/7] Initializing Graph-based Retrieval (Simple)...")
        strategies['GraphBased'] = {
            'type': 'graph_simple',
            'encoder': GraphHopfieldEncoder(device=self.device)
        }
        
        # 7. Hybrid Retrieval (RAG + Graph)
        print("  [7/7] Initializing Hybrid Retrieval (RAG + Graph)...")
        strategies['Hybrid'] = {
            'type': 'hybrid',
            'rag': SimpleDenseRAG(device=self.device),
            'encoder': GraphHopfieldEncoder(device=self.device)
        }
        
        return strategies
    
    def evaluate_hopfield(
        self,
        strategy: Dict,
        query: str,
        paragraphs: List[Dict],
        graph_data: Optional[Dict] = None
    ) -> Dict:
        """Evaluate Hopfield strategy"""
        encoder = strategy['encoder']
        retriever = strategy['retriever']
        generator = strategy['generator']
        
        if graph_data is None:
            graph_data = encoder.encode_graph(paragraphs=paragraphs)
        
        retrieved_nodes, retrieval_meta = retriever.retrieve(query)
        
        answer = generator.generate_with_hopfield_context(
            query=query,
            retrieved_nodes=retrieved_nodes,
            node_list=graph_data['node_list'],
            paragraphs=paragraphs,
            graph_data=graph_data
        )
        
        return {
            'answer': answer,
            'retrieved_count': len(retrieved_nodes),
            'metadata': retrieval_meta
        }
    
    def evaluate_rag(
        self,
        strategy: Dict,
        query: str,
        documents: List[str]
    ) -> Dict:
        """Evaluate RAG strategy"""
        model = strategy['model']
        answer, retrieved_docs = model.answer(query, top_k=10)
        
        return {
            'answer': answer,
            'retrieved_count': len(retrieved_docs),
            'retrieved_docs': retrieved_docs[:5]
        }
    
    def evaluate_iterative_retrieval(
        self,
        strategy: Dict,
        query: str,
        documents: List[str],
        max_iterations: int = 3
    ) -> Dict:
        """Iterative retrieval: retrieve, expand query, retrieve again"""
        model = strategy['base_rag']
        model.build_index(documents)
        
        all_retrieved = []
        current_query = query
        
        for iteration in range(max_iterations):
            retrieved_docs_scores = model.retrieve(current_query, top_k=5)
            retrieved_docs = [doc for doc, score in retrieved_docs_scores]
            all_retrieved.extend(retrieved_docs)
            
            # Expand query with retrieved context (simplified)
            if iteration < max_iterations - 1 and retrieved_docs:
                # Add key terms from retrieved docs to query
                context_snippet = " ".join(retrieved_docs[0].split()[:20])
                current_query = f"{query} {context_snippet}"
        
        # Remove duplicates while preserving order
        seen = set()
        unique_retrieved = []
        for doc in all_retrieved:
            if doc not in seen:
                seen.add(doc)
                unique_retrieved.append(doc)
        
        # Generate answer
        answer = model.generate(query, unique_retrieved[:10])
        
        return {
            'answer': answer,
            'retrieved_count': len(unique_retrieved),
            'iterations': max_iterations
        }
    
    def evaluate_graph_simple(
        self,
        strategy: Dict,
        query: str,
        paragraphs: List[Dict],
        graph_data: Optional[Dict] = None
    ) -> Dict:
        """Simple graph-based retrieval (no Hopfield energy)"""
        encoder = strategy['encoder']
        
        if graph_data is None:
            graph_data = encoder.encode_graph(paragraphs=paragraphs)
        
        # Simple graph traversal: start with query similarity, then follow edges
        query_embedding = encoder.encode_text(query)
        node_embeddings = encoder.get_node_embeddings().to(self.device)
        
        # Initial retrieval
        query_norm = torch.nn.functional.normalize(query_embedding.unsqueeze(0), p=2, dim=1)
        node_norm = torch.nn.functional.normalize(node_embeddings, p=2, dim=1)
        similarities = torch.mm(query_norm, node_norm.t()).squeeze(0)
        _, top_indices = torch.topk(similarities, k=min(10, len(similarities)))
        initial_nodes = set(top_indices.cpu().tolist())
        
        # Expand via graph edges (1-hop)
        retrieved_nodes = set(initial_nodes)
        if graph_data.get('adjacency_slices') and 1 in graph_data['adjacency_slices']:
            adj = graph_data['adjacency_slices'][1]
            for node_idx in initial_nodes:
                if node_idx < adj.shape[0]:
                    neighbors = np.where(adj[node_idx] > 0)[0]
                    retrieved_nodes.update(neighbors.tolist()[:5])  # Limit expansion
        
        # Generate answer (simplified)
        node_to_para = {f"{p['title']}_{p['paragraph_id']}": p for p in paragraphs}
        context_docs = []
        for node_idx in list(retrieved_nodes)[:10]:
            if node_idx < len(graph_data['node_list']):
                node_id = graph_data['node_list'][node_idx]
                if node_id in node_to_para:
                    context_docs.append(node_to_para[node_id]['text'])
        
        # Simple generation (template-based)
        context = " ".join(context_docs[:3])
        answer = f"Based on the context: {context[:200]}..."
        
        return {
            'answer': answer,
            'retrieved_count': len(retrieved_nodes)
        }
    
    def evaluate_hybrid(
        self,
        strategy: Dict,
        query: str,
        documents: List[str],
        paragraphs: List[Dict],
        graph_data: Optional[Dict] = None
    ) -> Dict:
        """Hybrid: RAG + Graph-based expansion"""
        rag_model = strategy['rag']
        encoder = strategy['encoder']
        
        # Step 1: RAG retrieval
        rag_model.build_index(documents)
        rag_docs_scores = rag_model.retrieve(query, top_k=5)
        rag_docs = [doc for doc, score in rag_docs_scores]
        
        # Step 2: Graph expansion
        if graph_data is None:
            graph_data = encoder.encode_graph(paragraphs=paragraphs)
        
        # Find graph nodes corresponding to RAG docs
        node_to_para = {f"{p['title']}_{p['paragraph_id']}": i 
                       for i, p in enumerate(paragraphs)}
        retrieved_nodes = set()
        
        for doc in rag_docs:
            # Find matching paragraph
            for para_idx, para in enumerate(paragraphs):
                if doc[:100] in para.get('text', '')[:100]:
                    node_id = f"{para['title']}_{para['paragraph_id']}"
                    if node_id in graph_data['node_list']:
                        node_idx = graph_data['node_list'].index(node_id)
                        retrieved_nodes.add(node_idx)
        
        # Expand via graph (1-hop)
        if graph_data.get('adjacency_slices') and 1 in graph_data['adjacency_slices']:
            adj = graph_data['adjacency_slices'][1]
            initial_nodes = list(retrieved_nodes)
            for node_idx in initial_nodes:
                if node_idx < adj.shape[0]:
                    neighbors = np.where(adj[node_idx] > 0)[0]
                    retrieved_nodes.update(neighbors.tolist()[:3])
        
        # Generate answer
        all_context = rag_docs + [
            paragraphs[i].get('text', '') 
            for i in range(len(paragraphs)) 
            if i in [graph_data['node_list'].index(n) for n in retrieved_nodes 
                    if n in graph_data['node_list']]
        ]
        answer = rag_model.generate(query, list(set(all_context))[:10])
        
        return {
            'answer': answer,
            'retrieved_count': len(retrieved_nodes) + len(rag_docs)
        }
    
    def compare_strategies(
        self,
        questions: List[str],
        gold_answers: List[str],
        paragraphs: List[Dict],
        documents: List[str],
        strategies: Dict,
        max_examples: Optional[int] = None
    ) -> Dict:
        """Compare all strategies on dataset"""
        if max_examples:
            questions = questions[:max_examples]
            gold_answers = gold_answers[:max_examples]
        
        # Pre-encode graph once
        graph_data = None
        if any(s['type'] in ['hopfield', 'graph_simple', 'hybrid'] 
               for s in strategies.values()):
            print("\nPre-encoding graph...")
            first_strategy = next(s for s in strategies.values() 
                                if s['type'] in ['hopfield', 'graph_simple', 'hybrid'])
            encoder = first_strategy.get('encoder') or first_strategy.get('encoder')
            if encoder:
                graph_data = encoder.encode_graph(paragraphs=paragraphs)
                print(f"  Graph encoded: {len(graph_data['node_list'])} nodes")
        
        # Build RAG indices
        print("\nBuilding RAG indices...")
        for name, strategy in strategies.items():
            if strategy['type'] == 'rag':
                try:
                    strategy['model'].build_index(documents)
                    print(f"  [OK] {name} index built")
                except Exception as e:
                    print(f"  ✗ {name} index failed: {e}")
        
        # Evaluate all strategies
        print(f"\nEvaluating {len(questions)} questions across {len(strategies)} strategies...")
        
        all_results = {name: {
            'answers': [],
            'em_scores': [],
            'f1_scores': [],
            'retrieved_counts': [],
            'multi_hop_success': []
        } for name in strategies.keys()}
        
        for i, (question, gold_answer) in enumerate(tqdm(
            zip(questions, gold_answers), 
            total=len(questions),
            desc="Evaluating"
        )):
            for strategy_name, strategy in strategies.items():
                try:
                    if strategy['type'] == 'hopfield':
                        result = self.evaluate_hopfield(
                            strategy, question, paragraphs, graph_data
                        )
                    elif strategy['type'] == 'rag':
                        result = self.evaluate_rag(
                            strategy, question, documents
                        )
                    elif strategy['type'] == 'iterative':
                        result = self.evaluate_iterative_retrieval(
                            strategy, question, documents
                        )
                    elif strategy['type'] == 'graph_simple':
                        result = self.evaluate_graph_simple(
                            strategy, question, paragraphs, graph_data
                        )
                    elif strategy['type'] == 'hybrid':
                        result = self.evaluate_hybrid(
                            strategy, question, documents, paragraphs, graph_data
                        )
                    else:
                        continue
                    
                    answer = result.get('answer', '')
                    em = HotpotQAMetrics.exact_match(answer, gold_answer)
                    f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
                    
                    all_results[strategy_name]['answers'].append(answer)
                    all_results[strategy_name]['em_scores'].append(em)
                    all_results[strategy_name]['f1_scores'].append(f1)
                    all_results[strategy_name]['retrieved_counts'].append(
                        result.get('retrieved_count', 0)
                    )
                    
                    # Multi-hop success (simplified: if retrieved > 1 node/doc)
                    all_results[strategy_name]['multi_hop_success'].append(
                        1 if result.get('retrieved_count', 0) > 1 else 0
                    )
                    
                except Exception as e:
                    print(f"\n  Error in {strategy_name} on question {i+1}: {e}")
                    all_results[strategy_name]['answers'].append('')
                    all_results[strategy_name]['em_scores'].append(False)
                    all_results[strategy_name]['f1_scores'].append(0.0)
                    all_results[strategy_name]['retrieved_counts'].append(0)
                    all_results[strategy_name]['multi_hop_success'].append(0)
        
        # Aggregate results
        aggregate = {}
        for name, results in all_results.items():
            if results['em_scores']:
                aggregate[name] = {
                    'exact_match': np.mean(results['em_scores']),
                    'f1_score': np.mean(results['f1_scores']),
                    'em_std': np.std(results['em_scores']),
                    'f1_std': np.std(results['f1_scores']),
                    'avg_retrieved': np.mean(results['retrieved_counts']),
                    'multi_hop_rate': np.mean(results['multi_hop_success']),
                    'total_examples': len(results['em_scores'])
                }
        
        return {
            'per_example': all_results,
            'aggregate': aggregate,
            'baselines': self._get_published_baselines()
        }
    
    def _get_published_baselines(self) -> Dict:
        """Get published baseline results from config"""
        from config import Config
        config = Config()
        return config.baseline.baselines
    
    def generate_comparison_table(self, results: Dict) -> str:
        """Generate comprehensive comparison table"""
        aggregate = results['aggregate']
        baselines = results.get('baselines', {})
        
        table = "# Multi-Hop Strategy Comparison Results\n\n"
        table += "## Experimental Results\n\n"
        table += "| Strategy | Exact Match | F1 Score | Avg Retrieved | Multi-Hop Rate |\n"
        table += "|----------|-------------|----------|---------------|----------------|\n"
        
        # Sort by F1 score
        sorted_strategies = sorted(
            aggregate.items(),
            key=lambda x: x[1]['f1_score'],
            reverse=True
        )
        
        for name, metrics in sorted_strategies:
            em = metrics['exact_match']
            f1 = metrics['f1_score']
            avg_ret = metrics['avg_retrieved']
            mh_rate = metrics['multi_hop_rate']
            
            table += f"| **{name}** | {em:.3f} | {f1:.3f} | {avg_ret:.1f} | {mh_rate:.1%} |\n"
        
        # Add published baselines
        if baselines:
            table += "\n## Published Baseline Results (from literature)\n\n"
            table += "| Model | Exact Match | F1 Score | Source |\n"
            table += "|-------|-------------|----------|--------|\n"
            
            # Multi-hop specialized models
            multi_hop_models = [
                'HGN', 'SAE', 'CogQA', 'QGG', 'MHQA-GRN', 
                'GraphReasoner', 'DFGN', '2HGN'
            ]
            
            for model_name in multi_hop_models:
                if model_name in baselines:
                    baseline = baselines[model_name]
                    table += f"| {model_name} | {baseline['em']:.1f} | {baseline['f1']:.1f} | {baseline.get('source', 'N/A')} |\n"
        
        return table
    
    def save_results(self, results: Dict, filepath: str):
        """Save results to JSON"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Compare Hopfield with multiple multi-hop strategies"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key for OpenAI/Anthropic (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--people",
        type=str,
        nargs="+",
        default=["Steve Jobs", "Albert Einstein", "Mahatma Gandhi"],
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
        "--output_dir",
        type=str,
        default="./results",
        help="Output directory"
    )
    
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*70)
    print("MULTI-HOP STRATEGY COMPARISON")
    print("="*70)
    
    # Build dataset
    print("\n[Step 1] Building WikiQuote dataset...")
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    kg_data = kg_wrapper.build_from_scraped_data(args.people)
    paragraphs = kg_data['paragraphs']
    documents = [p['text'] for p in paragraphs if p.get('text')]
    
    qa_pairs = kg_wrapper.create_qa_pairs()
    questions = [qa['question'] for qa in qa_pairs[:args.num_questions]]
    gold_answers = [qa['answer'] for qa in qa_pairs[:args.num_questions]]
    
    print(f"  [OK] {len(paragraphs)} paragraphs, {len(documents)} documents")
    print(f"  [OK] {len(questions)} questions")
    
    # Initialize comparison
    print("\n[Step 2] Initializing strategies...")
    comparison = MultiHopStrategyComparison(
        api_key=args.api_key or os.getenv("OPENAI_API_KEY"),
        api_type="openai",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    strategies = comparison.initialize_strategies(alpha=args.alpha)
    print(f"  [OK] Initialized {len(strategies)} strategies")
    
    # Run comparison
    print("\n[Step 3] Running comparison...")
    results = comparison.compare_strategies(
        questions=questions,
        gold_answers=gold_answers,
        paragraphs=paragraphs,
        documents=documents,
        strategies=strategies,
        max_examples=args.num_questions
    )
    
    # Save results
    results_file = os.path.join(args.output_dir, "multi_hop_comparison.json")
    comparison.save_results(results, results_file)
    print(f"\n  [OK] Results saved to {results_file}")
    
    # Generate table
    table = comparison.generate_comparison_table(results)
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    print("\n" + table)
    
    # Save table
    table_file = os.path.join(args.output_dir, "multi_hop_comparison_table.md")
    with open(table_file, 'w', encoding='utf-8') as f:
        f.write(table)
    print(f"\n  [OK] Table saved to {table_file}")
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    aggregate = results['aggregate']
    sorted_by_f1 = sorted(
        aggregate.items(),
        key=lambda x: x[1]['f1_score'],
        reverse=True
    )
    
    print("\nTop 3 Strategies by F1 Score:")
    for i, (name, metrics) in enumerate(sorted_by_f1[:3], 1):
        print(f"\n{i}. {name}:")
        print(f"   F1: {metrics['f1_score']:.3f}")
        print(f"   EM: {metrics['exact_match']:.3f}")
        print(f"   Multi-Hop Rate: {metrics['multi_hop_rate']:.1%}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()

