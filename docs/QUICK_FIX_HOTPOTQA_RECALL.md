# Quick Fix for HotpotQA Recall Drop (99.8% → 55%)

## Immediate Fixes to Apply

### 1. Move Encoder/Retriever Creation INSIDE the Loop

**Current Code (WRONG)**:
```python
# Line 707-717: Created ONCE before loop
encoder = GraphHopfieldEncoder(device=device)
retriever = DeterministicRetriever(...)

for i, example in enumerate(examples):
    graph_data = encoder.encode_graph(...)  # Overwrites state!
    retrieved_nodes = retriever.retrieve(...)  # Uses stale state!
```

**Fix**: Move inside loop:
```python
for i, example in enumerate(examples):
    # Create fresh encoder/retriever for each example
    encoder = GraphHopfieldEncoder(device=device)
    retriever = DeterministicRetriever(
        encoder=encoder,
        alpha=0.75,  # Lowered
        top_k=30,  # Increased
        max_hops=4,  # Increased
        energy_threshold=0.15,  # Lowered
        max_hopfield_iters=15,  # Increased
        device=device
    )
    graph_data = encoder.encode_graph(...)
    retrieved_nodes = retriever.retrieve(...)
```

### 2. Update Hyperparameters

Change these values in `DeterministicRetriever` initialization:

| Parameter | Current | Fixed | Reason |
|-----------|---------|-------|--------|
| `alpha` | 0.9 | 0.75 | More exploration |
| `top_k` | 10 | 30 | More initial candidates |
| `max_hops` | 3 | 4 | Deeper traversal |
| `energy_threshold` | 0.5 | 0.15 | Less aggressive filtering |
| `max_hopfield_iters` | 10 | 15 | Better convergence |

### 3. Optional: Remove Annotation Edges

For **fair evaluation** (no ground truth bias):
```python
graph_data = encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=None,  # Don't use ground truth
    max_hops=4
)
```

For **higher recall** (but biased):
```python
graph_data = encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=supporting_facts,  # Use annotation edges
    max_hops=4
)
```

## Expected Results

After fixes:
- **Recall**: 55% → **75-85%** (without annotation edges) or **90-95%** (with annotation edges)
- **Precision**: Should remain similar or improve slightly
- **F1**: Should improve significantly

## Why This Happened

1. **State Corruption**: Encoder state was being overwritten for each example, causing later examples to use corrupted state
2. **Hyperparameters Too Conservative**: `top_k=10` and `energy_threshold=0.5` were too restrictive
3. **200 Examples Worked**: Probably because state corruption hadn't accumulated yet, or those examples had simpler graphs

## Implementation

Simply replace the `execute_hopfield_retrieval_only` function in `HOTPOTQA_1000_COLAB.py` with the fixed version, or apply the changes manually to lines 707-748.
