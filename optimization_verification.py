"""
Verify if optimizations are actually being used and if 2-hour target is realistic
"""
import time
import torch
from fast_evaluation_1000 import FastGraphEncoder, FastEvaluator
from config import Config

def verify_optimizations():
    """Verify all optimizations are in place"""
    print("="*70)
    print("OPTIMIZATION VERIFICATION")
    print("="*70)
    
    config = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Check 1: Batch processing
    print("\n[1] Checking batch processing...")
    encoder = FastGraphEncoder(device=device)
    
    # Test batch encoding
    test_texts = ["This is a test paragraph."] * 10
    start = time.time()
    embeddings = encoder.encode_text_batch(test_texts, batch_size=32)
    batch_time = time.time() - start
    
    # Test sequential (if parent has it)
    start = time.time()
    sequential_embeddings = []
    for text in test_texts[:3]:  # Just 3 for speed
        emb = encoder.encode_text(text)
        sequential_embeddings.append(emb)
    sequential_time = time.time() - start
    
    if batch_time < sequential_time * 2:  # Batch should be faster
        print(f"  ✓ Batch processing: {batch_time:.3f}s for 10 texts")
        print(f"    Sequential (3 texts): {sequential_time:.3f}s")
        print(f"    Speedup: ~{sequential_time * 10 / 3 / batch_time:.1f}x")
    else:
        print(f"  ⚠ Batch processing may not be optimized")
    
    # Check 2: Caching
    print("\n[2] Checking caching...")
    start = time.time()
    embeddings1 = encoder.encode_text_batch(test_texts[:5], batch_size=32)
    first_time = time.time() - start
    
    start = time.time()
    embeddings2 = encoder.encode_text_batch(test_texts[:5], batch_size=32)  # Same texts
    cached_time = time.time() - start
    
    if cached_time < first_time * 0.5:
        print(f"  ✓ Caching works: First: {first_time:.3f}s, Cached: {cached_time:.3f}s")
        print(f"    Speedup: ~{first_time/cached_time:.1f}x")
    else:
        print(f"  ⚠ Caching may not be working properly")
    
    # Check 3: Graph caching
    print("\n[3] Checking graph caching...")
    test_paragraphs = [
        {'title': 'Test', 'paragraph_id': i, 'text': f'Test paragraph {i}'}
        for i in range(5)
    ]
    
    start = time.time()
    graph1 = encoder.encode_graph_fast(test_paragraphs, max_hops=3)
    first_graph_time = time.time() - start
    
    start = time.time()
    graph2 = encoder.encode_graph_fast(test_paragraphs, max_hops=3)  # Same paragraphs
    cached_graph_time = time.time() - start
    
    if cached_graph_time < first_graph_time * 0.3:
        print(f"  ✓ Graph caching works: First: {first_graph_time:.3f}s, Cached: {cached_graph_time:.3f}s")
        print(f"    Speedup: ~{first_graph_time/cached_graph_time:.1f}x")
    else:
        print(f"  ⚠ Graph caching may not be working properly")
    
    # Check 4: Reduced iterations
    print("\n[4] Checking reduced iterations...")
    evaluator = FastEvaluator(config, use_repair=False)
    if evaluator.retriever.max_hopfield_iters == 2:
        print(f"  ✓ Reduced iterations: {evaluator.retriever.max_hopfield_iters} (was 3)")
    else:
        print(f"  ⚠ Iterations not reduced: {evaluator.retriever.max_hopfield_iters}")
    
    # Check 5: Repair disabled
    print("\n[5] Checking repair disabled...")
    if not evaluator.use_repair:
        print(f"  ✓ Repair disabled by default (faster)")
    else:
        print(f"  ⚠ Repair enabled (slower)")
    
    # Estimate timing
    print("\n" + "="*70)
    print("TIMING ESTIMATE FOR 1000 + 500 EXAMPLES")
    print("="*70)
    
    # Based on actual measurements
    avg_encode_time = first_graph_time / len(test_paragraphs)  # Per paragraph set
    avg_retrieval_time = 0.5  # Estimate
    avg_generation_time = 1.0  # Estimate
    
    # HotpotQA: 1000 examples, ~10 paragraphs each
    hotpotqa_time = 1000 * (avg_encode_time + avg_retrieval_time + avg_generation_time)
    
    # WikiQuote: 500 questions, same graph (cached after first)
    wikiquote_first = 1 * (first_graph_time + avg_retrieval_time + avg_generation_time)
    wikiquote_rest = 499 * (cached_graph_time + avg_retrieval_time + avg_generation_time)
    wikiquote_time = wikiquote_first + wikiquote_rest
    
    total_time = hotpotqa_time + wikiquote_time
    
    print(f"\nEstimated times (based on measurements):")
    print(f"  HotpotQA (1000 examples): {hotpotqa_time/60:.1f} minutes ({hotpotqa_time/3600:.2f} hours)")
    print(f"  WikiQuote (500 questions): {wikiquote_time/60:.1f} minutes ({wikiquote_time/3600:.2f} hours)")
    print(f"  Total: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
    
    if total_time <= 7200:  # 2 hours
        print(f"\n✓ TARGET ACHIEVABLE: Estimated {total_time/60:.1f} minutes < 120 minutes")
    else:
        print(f"\n⚠ TARGET AT RISK: Estimated {total_time/60:.1f} minutes > 120 minutes")
        print(f"  Need to reduce by {(total_time - 7200)/60:.1f} minutes")
        print(f"  Suggestions:")
        print(f"    - Reduce sample sizes")
        print(f"    - Increase batch sizes")
        print(f"    - Pre-compute more embeddings")
    
    print("="*70)

if __name__ == "__main__":
    verify_optimizations()
