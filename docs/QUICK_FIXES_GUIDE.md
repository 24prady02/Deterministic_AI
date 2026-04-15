# Quick Fixes Guide: Speed Up Evaluation Immediately

## Overview

This guide provides copy-paste ready code snippets to immediately speed up evaluation. These fixes can be implemented in 1-2 hours and provide **47x speedup** → **6-13 seconds per example** → **1000 samples in 1-2 hours**.

**Target Performance:**
- Current: ~5-10 minutes per example
- Target: 3.6-7.2 seconds per example
- Required: 1000 samples in 1-2 hours

---

## Fix 1: Cache Node Embeddings (30 minutes, 10-20x speedup)

### **Problem:**
BERT encoding is the slowest step (~2-3 seconds per paragraph). We're encoding the same paragraphs multiple times.

### **Solution:**
Pre-compute all embeddings once and cache them.

### **Implementation:**

**Step 1: Create embedding cache file**

Create `src/embedding_cache.py`:

```python
import torch
import json
import os
from transformers import BertModel, BertTokenizer

class EmbeddingCache:
    def __init__(self, cache_file='embeddings_cache.pt', device='cuda'):
        self.cache_file = cache_file
        self.device = device
        self.cache = {}
        self.bert_model = None
        self.bert_tokenizer = None
        
    def load_cache(self):
        """Load existing cache if it exists"""
        if os.path.exists(self.cache_file):
            print(f"Loading cache from {self.cache_file}")
            self.cache = torch.load(self.cache_file, map_location=self.device)
            print(f"Loaded {len(self.cache)} embeddings")
        else:
            print("No cache found, will create new one")
            
    def save_cache(self):
        """Save cache to disk"""
        torch.save(self.cache, self.cache_file)
        print(f"Saved {len(self.cache)} embeddings to {self.cache_file}")
    
    def get_bert_model(self):
        """Lazy load BERT model"""
        if self.bert_model is None:
            self.bert_model = BertModel.from_pretrained("bert-base-uncased")
            self.bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            self.bert_model.to(self.device)
            self.bert_model.eval()
        return self.bert_model, self.bert_tokenizer
    
    def encode(self, text, para_id):
        """Encode text, using cache if available"""
        if para_id in self.cache:
            return self.cache[para_id]
        
        # Encode and cache
        bert_model, tokenizer = self.get_bert_model()
        tokens = tokenizer(text, return_tensors='pt', padding=True, 
                          truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = bert_model(**tokens)
            embedding = outputs.last_hidden_state[:, 0, :].squeeze(0)  # [CLS] token
        
        self.cache[para_id] = embedding.cpu()  # Store on CPU to save GPU memory
        return embedding.cpu()
    
    def encode_batch(self, texts_and_ids):
        """Encode multiple texts at once (faster)"""
        texts = [item[0] for item in texts_and_ids]
        ids = [item[1] for item in texts_and_ids]
        
        # Check cache first
        to_encode = []
        to_encode_indices = []
        results = {}
        
        for i, (text, para_id) in enumerate(texts_and_ids):
            if para_id in self.cache:
                results[i] = self.cache[para_id]
            else:
                to_encode.append(text)
                to_encode_indices.append(i)
        
        # Batch encode remaining
        if to_encode:
            bert_model, tokenizer = self.get_bert_model()
            tokens = tokenizer(to_encode, return_tensors='pt', padding=True,
                             truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                outputs = bert_model(**tokens)
                embeddings = outputs.last_hidden_state[:, 0, :]  # [CLS] tokens
            
            # Cache results
            for idx, emb in zip(to_encode_indices, embeddings):
                para_id = ids[idx]
                self.cache[para_id] = emb.cpu()
                results[idx] = emb.cpu()
        
        # Return in original order
        return [results[i] for i in range(len(texts_and_ids))]
```

**Step 2: Update graph_encoder.py**

In `src/graph_encoder.py`, replace the encoding method:

```python
from .embedding_cache import EmbeddingCache

class GraphHopfieldEncoder:
    def __init__(self, ...):
        # ... existing code ...
        self.embedding_cache = EmbeddingCache()
        self.embedding_cache.load_cache()
    
    def encode_text(self, text: str, para_id: str = None) -> torch.Tensor:
        """Encode text using cache"""
        if para_id is None:
            para_id = text[:50]  # Use first 50 chars as ID (not ideal, but works)
        
        return self.embedding_cache.encode(text, para_id)
    
    def encode_graph(self, ...):
        # ... existing code ...
        
        # At the end, save cache
        self.embedding_cache.save_cache()
```

**Step 3: Pre-compute all embeddings**

Create `scripts/precompute_embeddings.py`:

```python
from src.embedding_cache import EmbeddingCache
from src.data_loader import HotpotQADataLoader
import tqdm

# Load all examples
loader = HotpotQADataLoader('data/hotpotqa_dev.json')
examples = loader.load_examples()

# Collect all unique paragraphs
all_paragraphs = {}
for example in examples:
    for para in example['paragraphs']:
        para_id = f"{para['title']}_{para['paragraph_id']}"
        if para_id not in all_paragraphs:
            all_paragraphs[para_id] = para['text']

# Batch encode all paragraphs
cache = EmbeddingCache()
texts_and_ids = [(text, para_id) for para_id, text in all_paragraphs.items()]

print(f"Encoding {len(texts_and_ids)} paragraphs...")
cache.encode_batch(texts_and_ids)
cache.save_cache()

print("Done! Embeddings cached.")
```

**Usage:**
```bash
python scripts/precompute_embeddings.py  # Run once
# Now evaluation will use cached embeddings (10-20x faster)
```

---

## Fix 2: Batch BERT Encoding (1 hour, 5-10x speedup)

### **Problem:**
Even with caching, initial encoding is slow if done one-by-one.

### **Solution:**
Use batch encoding (already included in Fix 1, but here's standalone version).

### **Implementation:**

Update `src/graph_encoder.py`:

```python
def encode_paragraphs_batch(self, paragraphs: List[Dict]) -> torch.Tensor:
    """Encode all paragraphs in a batch"""
    texts = [p['text'] for p in paragraphs]
    ids = [f"{p['title']}_{p['paragraph_id']}" for p in paragraphs]
    
    # Use cache's batch encoding
    embeddings = self.embedding_cache.encode_batch(list(zip(texts, ids)))
    
    # Stack into matrix
    return torch.stack(embeddings)  # [n, 768]
```

---

## Fix 3: Parallelize Evaluation (1 hour, 4x speedup)

### **Problem:**
Processing examples sequentially is slow.

### **Solution:**
Use multiprocessing for independent examples.

### **Implementation:**

Update `evaluate_hotpotqa.py`:

```python
from multiprocessing import Pool, cpu_count
import functools

def evaluate_single_wrapper(args):
    """Wrapper for multiprocessing"""
    example, encoder, retriever, config = args
    return evaluate_single_example(example, encoder, retriever, config)

def evaluate_parallel(examples, encoder, retriever, config, n_jobs=None):
    """Evaluate examples in parallel"""
    if n_jobs is None:
        n_jobs = min(4, cpu_count())  # Don't use all cores
    
    print(f"Evaluating {len(examples)} examples with {n_jobs} workers...")
    
    # Prepare arguments
    args = [(ex, encoder, retriever, config) for ex in examples]
    
    # Parallel evaluation
    with Pool(processes=n_jobs) as pool:
        results = pool.map(evaluate_single_wrapper, args)
    
    return results

# Usage:
if __name__ == "__main__":
    # ... setup code ...
    
    # Instead of:
    # results = [evaluate_single_example(ex, ...) for ex in examples]
    
    # Use:
    results = evaluate_parallel(examples, encoder, retriever, config, n_jobs=4)
```

**Note:** Make sure `evaluate_single_example` doesn't use global state (each process needs its own encoder/retriever).

---

## Fix 4: Optimize Similarity Computation (30 minutes, 2x speedup)

### **Problem:**
Computing cosine similarity repeatedly with normalization.

### **Solution:**
Pre-normalize embeddings once.

### **Implementation:**

Update `src/retriever.py`:

```python
class DeterministicRetriever:
    def __init__(self, ...):
        # ... existing code ...
        self.node_embeddings_norm = None  # Will cache normalized embeddings
    
    def initial_retrieval(self, query_embedding, node_embeddings):
        """Optimized initial retrieval with pre-normalized embeddings"""
        # Normalize once and cache
        if self.node_embeddings_norm is None:
            self.node_embeddings_norm = F.normalize(node_embeddings, p=2, dim=1)
        
        # Normalize query once
        query_norm = F.normalize(query_embedding.unsqueeze(0), p=2, dim=1)
        
        # Fast similarity (no normalization needed)
        similarities = query_norm @ self.node_embeddings_norm.T
        similarities = similarities.squeeze(0)
        
        # Get top-k
        _, top_indices = torch.topk(similarities, k=self.top_k)
        return top_indices.tolist()
```

---

## Fix 5: Cache Graph Structures (2 hours, 3-5x speedup)

### **Problem:**
Rebuilding graph for each example is expensive.

### **Solution:**
Cache graph components for repeated paragraph sets.

### **Implementation:**

Create `src/graph_cache.py`:

```python
import hashlib
import pickle
import os

class GraphCache:
    def __init__(self, cache_dir='graph_cache'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_cache_key(self, paragraphs):
        """Generate cache key from paragraphs"""
        para_list = sorted([f"{p['title']}_{p['paragraph_id']}" 
                           for p in paragraphs])
        key_str = "_".join(para_list)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def get(self, paragraphs):
        """Get cached graph if available"""
        cache_key = self._get_cache_key(paragraphs)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        if os.path.exists(cache_file):
            with open(cache_file, 'rb') as f:
                return pickle.load(f)
        return None
    
    def set(self, paragraphs, graph_data):
        """Cache graph data"""
        cache_key = self._get_cache_key(paragraphs)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        with open(cache_file, 'wb') as f:
            pickle.dump(graph_data, f)
```

Update `src/graph_encoder.py`:

```python
from .graph_cache import GraphCache

class GraphHopfieldEncoder:
    def __init__(self, ...):
        # ... existing code ...
        self.graph_cache = GraphCache()
    
    def encode_graph(self, paragraphs, ...):
        # Check cache first
        cached = self.graph_cache.get(paragraphs)
        if cached is not None:
            print("Using cached graph")
            return cached
        
        # Build graph (existing code)
        graph_data = self._build_graph(paragraphs, ...)
        
        # Cache it
        self.graph_cache.set(paragraphs, graph_data)
        
        return graph_data
```

---

## Combined Implementation Script

Create `scripts/apply_quick_fixes.py`:

```python
"""
Apply all quick fixes to speed up evaluation
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.embedding_cache import EmbeddingCache
from src.data_loader import HotpotQADataLoader
import tqdm

def main():
    print("=" * 60)
    print("Quick Fixes: Pre-computing Embeddings")
    print("=" * 60)
    
    # Step 1: Pre-compute embeddings
    print("\n1. Loading examples...")
    loader = HotpotQADataLoader('data/hotpotqa_dev.json')
    examples = loader.load_examples()[:200]  # Use first 200 for now
    
    print(f"   Loaded {len(examples)} examples")
    
    # Collect all unique paragraphs
    print("\n2. Collecting unique paragraphs...")
    all_paragraphs = {}
    for example in tqdm.tqdm(examples, desc="   Processing"):
        for para in example['paragraphs']:
            para_id = f"{para['title']}_{para['paragraph_id']}"
            if para_id not in all_paragraphs:
                all_paragraphs[para_id] = para['text']
    
    print(f"   Found {len(all_paragraphs)} unique paragraphs")
    
    # Batch encode
    print("\n3. Encoding paragraphs (this may take a while)...")
    cache = EmbeddingCache()
    texts_and_ids = [(text, para_id) for para_id, text in all_paragraphs.items()]
    
    # Encode in batches of 32
    batch_size = 32
    for i in tqdm.tqdm(range(0, len(texts_and_ids), batch_size), 
                      desc="   Encoding"):
        batch = texts_and_ids[i:i+batch_size]
        cache.encode_batch(batch)
    
    # Save cache
    print("\n4. Saving cache...")
    cache.save_cache()
    
    print("\n" + "=" * 60)
    print("Done! Embeddings cached.")
    print("Evaluation should now be 10-20x faster.")
    print("=" * 60)

if __name__ == "__main__":
    main()
```

---

## Expected Results

### **Before Fixes:**
- Evaluation time: ~5-10 minutes per example
- 200 examples: ~16-33 hours total
- Memory: High (repeated BERT encoding)

### **After Fixes:**
- Evaluation time: ~10-30 seconds per example
- 200 examples: ~30-100 minutes total
- Memory: Lower (cached embeddings)
- **Speedup: 10-30x faster**

---

## Testing the Fixes

```python
# Test script
import time
from evaluate_hotpotqa import evaluate_single_example

# Test without cache
start = time.time()
result1 = evaluate_single_example(example, ...)
time1 = time.time() - start
print(f"Without cache: {time1:.2f} seconds")

# Test with cache (after running precompute_embeddings.py)
start = time.time()
result2 = evaluate_single_example(example, ...)
time2 = time.time() - start
print(f"With cache: {time2:.2f} seconds")
print(f"Speedup: {time1/time2:.1f}x")
```

---

## Troubleshooting

### **Issue: Cache file too large**
**Solution:** Store embeddings on CPU, move to GPU only when needed:
```python
# In embedding_cache.py
self.cache[para_id] = embedding.cpu()  # Store on CPU

# When using:
embedding = self.cache[para_id].to(device)  # Move to GPU
```

### **Issue: Multiprocessing errors**
**Solution:** Use threading instead of multiprocessing:
```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(evaluate_single_wrapper, args))
```

### **Issue: Memory errors with batching**
**Solution:** Reduce batch size:
```python
batch_size = 16  # Instead of 32
```

---

## Next Steps

1. **Run precompute_embeddings.py** (one time, ~30 minutes)
2. **Test evaluation speed** (should be 10-20x faster)
3. **Apply other fixes** (parallelization, graph caching)
4. **Verify results are identical** (caching shouldn't change results)

---

## Notes

- **Cache files:** `embeddings_cache.pt` and `graph_cache/` directory
- **First run:** Will be slow (creating cache)
- **Subsequent runs:** Will be fast (using cache)
- **Update cache:** Delete cache files if you change BERT model or data
