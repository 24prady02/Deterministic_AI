"""
Realistic timing analysis for 1000 HotpotQA + 500 WikiQuote examples
"""
import time
import torch
import numpy as np

def analyze_timing():
    """Calculate realistic timing based on code bottlenecks"""
    
    print("="*70)
    print("TIMING ANALYSIS: Can we finish in 2 hours?")
    print("="*70)
    
    # Constants
    HOTPOTQA_EXAMPLES = 1000
    WIKIQUOTE_QUESTIONS = 500
    AVG_PARAGRAPHS_PER_EXAMPLE = 10
    AVG_PARAGRAPHS_PER_WIKIQUOTE = 8
    
    # Timing estimates (in seconds) - based on actual bottlenecks
    print("\n[CRITICAL ISSUE FOUND]")
    print("The parent class create_graph() still calls encode_text() sequentially")
    print("for semantic edges, even when embeddings are pre-computed!")
    print("\nThis means:")
    print("  - Each paragraph is encoded TWICE (once in batch, once in create_graph)")
    print("  - Semantic edge computation is O(n^2) sequential encoding")
    print("  - This negates most of the batch processing benefits")
    
    # Realistic timings per operation
    print("\n" + "-"*70)
    print("PER-OPERATION TIMING ESTIMATES")
    print("-"*70)
    
    # BERT encoding (per paragraph)
    BERT_ENCODE_TIME = 0.15  # seconds per paragraph (with GPU)
    BERT_BATCH_TIME = 0.05   # seconds per paragraph (in batch of 32)
    
    # Graph creation (per example)
    # Entity extraction: ~0.01s per paragraph
    # Semantic edges: n^2 comparisons, but each needs encoding if not cached
    # Current: create_graph re-encodes everything = 10 * 0.15 = 1.5s
    # Optimized: use pre-computed = 0.1s
    
    # Retrieval
    RETRIEVAL_TIME = 0.3  # Hopfield update (2 iterations)
    
    # Generation
    GENERATION_TIME = 1.0  # LLM generation
    
    print(f"BERT encoding (sequential): {BERT_ENCODE_TIME:.2f}s per paragraph")
    print(f"BERT encoding (batched): {BERT_BATCH_TIME:.2f}s per paragraph")
    print(f"Graph creation (current - re-encodes): ~1.5s per example")
    print(f"Graph creation (optimized - uses cache): ~0.1s per example")
    print(f"Retrieval: {RETRIEVAL_TIME:.2f}s per example")
    print(f"Generation: {GENERATION_TIME:.2f}s per example")
    
    # Calculate for HotpotQA
    print("\n" + "-"*70)
    print("HOTPOTQA (1000 examples)")
    print("-"*70)
    
    # Current implementation (with bottleneck)
    hotpotqa_current = HOTPOTQA_EXAMPLES * (
        AVG_PARAGRAPHS_PER_EXAMPLE * BERT_ENCODE_TIME +  # Re-encoding in create_graph
        RETRIEVAL_TIME +
        GENERATION_TIME
    )
    
    # With fix (use pre-computed embeddings)
    hotpotqa_optimized = HOTPOTQA_EXAMPLES * (
        AVG_PARAGRAPHS_PER_EXAMPLE * BERT_BATCH_TIME +  # Batch encoding
        0.1 +  # Graph creation (uses cached embeddings)
        RETRIEVAL_TIME +
        GENERATION_TIME
    )
    
    print(f"Current (with bottleneck): {hotpotqa_current/60:.1f} min ({hotpotqa_current/3600:.2f} hours)")
    print(f"Optimized (fixed): {hotpotqa_optimized/60:.1f} min ({hotpotqa_optimized/3600:.2f} hours)")
    print(f"Speedup: {hotpotqa_current/hotpotqa_optimized:.1f}x")
    
    # Calculate for WikiQuote
    print("\n" + "-"*70)
    print("WIKIQUOTE (500 questions)")
    print("-"*70)
    
    # WikiQuote: same graph for all questions (cached after first)
    wikiquote_first = (
        AVG_PARAGRAPHS_PER_WIKIQUOTE * BERT_BATCH_TIME +
        0.1 +
        RETRIEVAL_TIME +
        GENERATION_TIME
    )
    
    wikiquote_rest = (WIKIQUOTE_QUESTIONS - 1) * (
        0.05 +  # Load cached graph
        RETRIEVAL_TIME +
        GENERATION_TIME
    )
    
    wikiquote_optimized = wikiquote_first + wikiquote_rest
    
    print(f"First question (build graph): {wikiquote_first:.1f}s")
    print(f"Remaining 499 (cached): {wikiquote_rest/60:.1f} min")
    print(f"Total optimized: {wikiquote_optimized/60:.1f} min ({wikiquote_optimized/3600:.2f} hours)")
    
    # Total
    print("\n" + "="*70)
    print("TOTAL TIME ESTIMATE")
    print("="*70)
    
    total_current = hotpotqa_current + wikiquote_optimized  # WikiQuote already optimized
    total_optimized = hotpotqa_optimized + wikiquote_optimized
    
    print(f"\nCurrent implementation: {total_current/60:.1f} min ({total_current/3600:.2f} hours)")
    print(f"With fix: {total_optimized/60:.1f} min ({total_optimized/3600:.2f} hours)")
    print(f"Target: 120 minutes (2.0 hours)")
    
    if total_optimized <= 7200:
        print(f"\n[YES] ACHIEVABLE: {total_optimized/60:.1f} min < 120 min")
        print(f"  Margin: {7200 - total_optimized:.0f} seconds ({((7200 - total_optimized)/60):.1f} minutes)")
    else:
        print(f"\n[NO] NOT ACHIEVABLE: {total_optimized/60:.1f} min > 120 min")
        print(f"  Over by: {total_optimized - 7200:.0f} seconds ({((total_optimized - 7200)/60):.1f} minutes)")
        print(f"  Need to reduce by: {((total_optimized - 7200)/total_optimized)*100:.1f}%")
    
    print("\n" + "="*70)
    print("REQUIRED FIXES")
    print("="*70)
    print("1. Override create_graph() in FastGraphEncoder to use pre-computed embeddings")
    print("2. Skip semantic edge re-encoding if embeddings already computed")
    print("3. Ensure graph caching works properly")
    print("4. Verify batch processing is actually used")
    
    return total_optimized <= 7200

if __name__ == "__main__":
    analyze_timing()
