"""
Check if optimizations are working for WikiQuote retrieval
"""
import torch
import time
from src.graph_encoder import GraphHopfieldEncoder

def test_optimizations():
    """Test if batch encoding and caching are working"""
    print("="*70)
    print("CHECKING WIKIQUOTE RETRIEVAL OPTIMIZATIONS")
    print("="*70)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = GraphHopfieldEncoder(device=device)
    
    # Test texts
    test_texts = [
        "Steve Jobs was the co-founder of Apple Inc.",
        "Albert Einstein developed the theory of relativity.",
        "Mahatma Gandhi led India to independence.",
        "Marie Curie was a pioneering scientist.",
        "Leonardo da Vinci was a Renaissance artist."
    ] * 10  # 50 texts total
    
    print(f"\n[1] Testing Sequential Encoding (old method)...")
    start = time.time()
    sequential_results = []
    for text in test_texts:
        emb = encoder.encode_text(text, use_cache=False)
        sequential_results.append(emb)
    sequential_time = time.time() - start
    print(f"  Time: {sequential_time:.2f} seconds")
    print(f"  Speed: {len(test_texts)/sequential_time:.2f} texts/second")
    
    # Clear cache
    encoder.embedding_cache = {}
    
    print(f"\n[2] Testing Batch Encoding (optimized method)...")
    start = time.time()
    batch_results = encoder.encode_text_batch(test_texts, batch_size=32)
    batch_time = time.time() - start
    print(f"  Time: {batch_time:.2f} seconds")
    print(f"  Speed: {len(test_texts)/batch_time:.2f} texts/second")
    print(f"  Speedup: {sequential_time/batch_time:.2f}x faster")
    
    print(f"\n[3] Testing Caching...")
    start = time.time()
    cached_results = encoder.encode_text_batch(test_texts, batch_size=32)
    cached_time = time.time() - start
    print(f"  Time: {cached_time:.2f} seconds (should be near 0)")
    print(f"  Speedup: {batch_time/cached_time:.2f}x faster with cache")
    
    print(f"\n[4] Checking Cache Size...")
    print(f"  Cached embeddings: {len(encoder.embedding_cache)}")
    
    print("\n" + "="*70)
    print("OPTIMIZATION STATUS")
    print("="*70)
    if batch_time < sequential_time * 0.5:
        print("[OK] Batch encoding is working (significant speedup)")
    else:
        print("[WARNING] Batch encoding may not be optimized")
    
    if cached_time < batch_time * 0.1:
        print("[OK] Caching is working (near-instant retrieval)")
    else:
        print("[WARNING] Caching may not be working properly")
    
    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)
    print("1. Use encode_text_batch() for encoding multiple texts")
    print("2. Enable caching (use_cache=True) for repeated texts")
    print("3. Cache persists across multiple encode_graph() calls")
    print("="*70)

if __name__ == "__main__":
    test_optimizations()
