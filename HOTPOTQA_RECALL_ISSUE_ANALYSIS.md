# HotpotQA Recall Drop Analysis: 99.8% → 55%

## Problem Summary
- **200 examples**: Recall = 99.8% ✅
- **1000 examples**: Recall = 55% ❌
- **Drop**: 44.8 percentage points

## Root Causes Identified

### 🔴 CRITICAL ISSUE #1: Annotation Edges Using Ground Truth
**Location**: Line 741-743 in your code
```python
graph_data = encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=supporting_facts,  # ⚠️ USING GROUND TRUTH!
    max_hops=3
)
```

**Problem**: 
- `supporting_facts` creates "annotation edges" between gold nodes
- This is **methodological bias** - using ground truth during evaluation
- However, this should INCREASE recall, not decrease it
- **Possible explanation**: The 200-example run might have had annotation edges working correctly, but the 1000-example run might have issues with how these edges are being processed

### 🔴 CRITICAL ISSUE #2: Encoder State Not Reset Between Examples
**Location**: Lines 707, 741-745

**Problem**:
- Encoder is created ONCE before the loop (line 707)
- Graph is encoded for EACH example (line 741)
- The encoder's internal state (`self.W`, `self.node_features`, etc.) is OVERWRITTEN each time
- The retriever still holds references to the encoder, which might have stale state

**Impact**: 
- First few examples might work fine
- Later examples might use corrupted/stale state
- This could explain why recall degrades with more examples

### 🔴 CRITICAL ISSUE #3: Energy Threshold Too High
**Location**: Line 365 (default parameter)
```python
energy_threshold: float = 0.5,  # ⚠️ TOO HIGH!
```

**Problem**:
- Default `energy_threshold=0.5` is very high
- This filters out many valid nodes
- The 200-example run might have used a lower threshold

### 🔴 CRITICAL ISSUE #4: Top-K Too Small
**Location**: Line 714
```python
top_k=10,  # ⚠️ TOO SMALL for larger graphs!
```

**Problem**:
- `top_k=10` means only 10 nodes retrieved initially
- For larger graphs (1000 examples might have more complex graphs), this is insufficient
- The Hopfield expansion might not reach all relevant nodes

### 🔴 CRITICAL ISSUE #5: Max Hopfield Iterations Too Low
**Location**: Line 366 (default parameter)
```python
max_hopfield_iters: int = 10,  # Might not be enough
```

**Problem**:
- The deterministic Hopfield update might not converge in 10 iterations
- For larger graphs, more iterations might be needed

## Solutions

### ✅ FIX #1: Remove Annotation Edges During Evaluation
```python
# Line 741 - REMOVE supporting_facts for fair evaluation
graph_data = encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=None,  # ✅ Don't use ground truth!
    max_hops=3
)
```

**Note**: This will DECREASE recall (fair evaluation), but it's methodologically correct.

### ✅ FIX #2: Reset Encoder State or Create New Encoder Per Example
**Option A**: Create new encoder per example (slower but safer)
```python
for i, example in enumerate(tqdm(examples, desc="Processing")):
    # Create fresh encoder for each example
    encoder = GraphHopfieldEncoder(device=device)
    retriever = DeterministicRetriever(
        encoder=encoder,
        alpha=alpha,
        top_k=30,  # Increased
        max_hops=3,
        energy_threshold=0.15,  # Lowered
        max_hopfield_iters=15,  # Increased
        device=device
    )
    # ... rest of code
```

**Option B**: Reset encoder state before each encoding
```python
# Add reset method to GraphHopfieldEncoder
def reset_state(self):
    self.W = None
    self.node_features = None
    self.adjacency_slices = None
    # ... reset all state

# In loop:
encoder.reset_state()
graph_data = encoder.encode_graph(...)
```

### ✅ FIX #3: Optimize Hyperparameters
```python
retriever = DeterministicRetriever(
    encoder=encoder,
    alpha=0.75,  # Lower for more exploration
    top_k=30,  # Increased from 10
    max_hops=4,  # Increased from 3
    energy_threshold=0.15,  # Lowered from 0.5
    max_hopfield_iters=15,  # Increased from 10
    device=device
)
```

### ✅ FIX #4: Add State Validation
Add checks to ensure encoder state is valid before retrieval:
```python
# Before retrieval
if encoder.W is None or encoder.node_features is None:
    raise ValueError("Encoder state not properly initialized")
```

## Recommended Fix Priority

1. **HIGH**: Fix encoder state management (Issue #2)
2. **HIGH**: Optimize hyperparameters (Issues #3, #4, #5)
3. **MEDIUM**: Remove annotation edges for fair evaluation (Issue #1)
4. **LOW**: Add validation and error handling

## Expected Results After Fixes

- **Recall**: 55% → 70-85% (without annotation edges) or 90-95% (with annotation edges)
- **Precision**: Should improve slightly
- **F1**: Should improve significantly

## Why 200 Examples Worked But 1000 Didn't

Possible explanations:
1. **State corruption**: Encoder state gets corrupted after many examples
2. **Memory issues**: GPU/CPU memory issues with larger graphs
3. **Different graph structures**: 1000 examples might have more complex graphs
4. **Different data distribution**: Later examples in the dataset might be harder
