"""
Test RAG Model Retrieval on WikiQuote
Shows how RAG models retrieve information (without Hopfield)
"""
import os
import numpy as np
from typing import List, Dict
from tqdm import tqdm

from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph
from src.rag_models import SimpleDenseRAG, FiDRAG


def test_rag_retrieval(
    questions: List[str],
    gold_answers: List[str],
    documents: List[str],
    device: str = "cuda"
) -> Dict:
    """
    Test RAG model retrieval on WikiQuote
    """
    print("\n" + "="*70)
    print("RAG MODEL RETRIEVAL TEST ON WIKIQUOTE")
    print("="*70)
    
    # Initialize RAG models
    print("\n[1] Initializing RAG Models...")
    
    rag_models = {}
    
    # Simple Dense RAG
    try:
        simple_rag = SimpleDenseRAG(device=device)
        simple_rag.build_index(documents)
        rag_models['SimpleDenseRAG'] = simple_rag
        print(f"  [OK] SimpleDenseRAG initialized with {len(documents)} documents")
    except Exception as e:
        print(f"  [ERROR] SimpleDenseRAG failed: {e}")
    
    # FiD RAG
    try:
        fid_rag = FiDRAG(device=device)
        fid_rag.build_index(documents)
        rag_models['FiDRAG'] = fid_rag
        print(f"  [OK] FiDRAG initialized with {len(documents)} documents")
    except Exception as e:
        print(f"  [ERROR] FiDRAG failed: {e}")
    
    if len(rag_models) == 0:
        print("\n[ERROR] No RAG models initialized!")
        return {}
    
    # Test retrieval
    print(f"\n[2] Testing RAG Retrieval on {len(questions)} questions...")
    
    results = {}
    for rag_name in rag_models:
        results[rag_name] = {
            'questions': [],
            'retrieved_docs': [],
            'retrieval_scores': [],
            'num_retrieved': [],
            'top_doc_preview': []
        }
    
    for i, (question, gold_answer) in enumerate(tqdm(zip(questions, gold_answers), total=len(questions), desc="Testing RAG")):
        
        for rag_name, rag_model in rag_models.items():
            try:
                # RAG retrieval
                retrieved_docs_scores = rag_model.retrieve(question, top_k=10)
                
                # Extract documents and scores
                retrieved_docs = [doc for doc, score in retrieved_docs_scores]
                scores = [score for doc, score in retrieved_docs_scores]
                
                results[rag_name]['questions'].append(question)
                results[rag_name]['retrieved_docs'].append(retrieved_docs)
                results[rag_name]['retrieval_scores'].append(scores)
                results[rag_name]['num_retrieved'].append(len(retrieved_docs))
                
                # Preview of top document
                if retrieved_docs:
                    top_doc = retrieved_docs[0][:200] + "..." if len(retrieved_docs[0]) > 200 else retrieved_docs[0]
                    results[rag_name]['top_doc_preview'].append(top_doc)
                else:
                    results[rag_name]['top_doc_preview'].append("[No documents retrieved]")
                
            except Exception as e:
                print(f"\n  [ERROR] {rag_name} failed on question {i+1}: {e}")
                results[rag_name]['questions'].append(question)
                results[rag_name]['retrieved_docs'].append([])
                results[rag_name]['retrieval_scores'].append([])
                results[rag_name]['num_retrieved'].append(0)
                results[rag_name]['top_doc_preview'].append(f"[Error: {str(e)}]")
    
    # Display results
    print("\n" + "="*70)
    print("RAG RETRIEVAL RESULTS")
    print("="*70)
    
    for rag_name, rag_results in results.items():
        print(f"\n{rag_name}:")
        print(f"  Average documents retrieved: {np.mean(rag_results['num_retrieved']):.1f}")
        print(f"  Total questions processed: {len(rag_results['questions'])}")
        
        # Show example retrievals
        print(f"\n  Example Retrievals:")
        for i in range(min(3, len(rag_results['questions']))):
            print(f"\n    [Question {i+1}]")
            print(f"      Q: {rag_results['questions'][i]}")
            print(f"      Retrieved: {rag_results['num_retrieved'][i]} documents")
            
            if rag_results['retrieved_docs'][i]:
                print(f"      Top document (score: {rag_results['retrieval_scores'][i][0]:.3f}):")
                print(f"        {rag_results['top_doc_preview'][i]}")
                
                # Show top 3 documents
                if len(rag_results['retrieved_docs'][i]) > 1:
                    print(f"      Other retrieved documents:")
                    for j, (doc, score) in enumerate(zip(rag_results['retrieved_docs'][i][1:4], 
                                                          rag_results['retrieval_scores'][i][1:4]), 2):
                        doc_preview = doc[:100] + "..." if len(doc) > 100 else doc
                        print(f"        {j}. (score: {score:.3f}) {doc_preview}")
            else:
                print(f"      [No documents retrieved]")
    
    # Analyze retrieval patterns
    print("\n" + "="*70)
    print("RAG RETRIEVAL ANALYSIS")
    print("="*70)
    
    for rag_name, rag_results in results.items():
        avg_score = np.mean([np.mean(scores) if scores else 0.0 
                            for scores in rag_results['retrieval_scores']])
        max_score = np.max([np.max(scores) if scores else 0.0 
                           for scores in rag_results['retrieval_scores']])
        min_score = np.min([np.min(scores) if scores else 0.0 
                           for scores in rag_results['retrieval_scores']])
        
        print(f"\n{rag_name} Statistics:")
        print(f"  Average similarity score: {avg_score:.3f}")
        print(f"  Max similarity score: {max_score:.3f}")
        print(f"  Min similarity score: {min_score:.3f}")
        print(f"  Retrieval success rate: {sum(1 for n in rag_results['num_retrieved'] if n > 0) / len(rag_results['num_retrieved']) * 100:.1f}%")
    
    print("\n" + "="*70)
    print("HOW RAG RETRIEVAL WORKS")
    print("="*70)
    print("""
1. Query Encoding: RAG models encode the question into an embedding vector
   using a sentence transformer (e.g., all-MiniLM-L6-v2)

2. Document Encoding: All WikiQuote documents are pre-encoded into embeddings
   and stored in a FAISS index for fast similarity search

3. Similarity Search: The query embedding is compared with all document embeddings
   using cosine similarity (inner product after L2 normalization)

4. Top-K Retrieval: The K documents with highest similarity scores are retrieved

5. Limitations:
   - Only uses semantic similarity (no graph structure)
   - No multi-hop reasoning
   - No relationship understanding
   - Non-deterministic (can return different results)
   - No contradiction detection
    """)
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test RAG Retrieval on WikiQuote")
    parser.add_argument("--people", type=str, nargs="+", 
                       default=["Steve Jobs", "Albert Einstein"],
                       help="People to scrape")
    parser.add_argument("--num_questions", type=int, default=10,
                       help="Number of questions")
    
    args = parser.parse_args()
    
    # Build WikiQuote dataset
    print("="*70)
    print("BUILDING WIKIQUOTE DATASET FOR RAG")
    print("="*70)
    
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    print(f"\nScraping {len(args.people)} people from WikiQuote...")
    kg_data = kg_wrapper.build_from_scraped_data(args.people)
    paragraphs = kg_data['paragraphs']
    documents = [p['text'] for p in paragraphs if p.get('text')]
    
    print(f"  [OK] Scraped {len(documents)} documents from WikiQuote")
    
    # Create questions
    qa_pairs = kg_wrapper.create_qa_pairs()
    questions = [qa['question'] for qa in qa_pairs[:args.num_questions]]
    gold_answers = [qa['answer'] for qa in qa_pairs[:args.num_questions]]
    
    print(f"  [OK] Created {len(questions)} questions")
    
    # Test RAG retrieval
    device = "cuda" if __import__('torch').cuda.is_available() else "cpu"
    results = test_rag_retrieval(
        questions=questions,
        gold_answers=gold_answers,
        documents=documents,
        device=device
    )
    
    print("\n" + "="*70)
    print("RAG RETRIEVAL TEST COMPLETE")
    print("="*70)
    print("\nKey Observations:")
    print("- RAG uses semantic similarity only")
    print("- Retrieves top-K most similar documents")
    print("- No graph structure or relationships")
    print("- No multi-hop reasoning capability")
    print("="*70)


if __name__ == "__main__":
    main()













