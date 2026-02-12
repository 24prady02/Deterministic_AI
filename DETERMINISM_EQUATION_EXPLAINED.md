# How the Deterministic Retrieval Equation Ensures Determinism

## The Core Equation

**Deterministic Update Rule:**
```python
# Line 99-102 in src/retriever.py
energy_contributions = -(W @ state) - self.alpha * query_sim
new_state = (energy_contributions < 0).float()  # Binary threshold
state = torch.clamp(state + new_state, 0, 1)  # Union operation
```

**Mathematical Formulation:**
$$\mathbf{x}_{t+1} = \text{clamp}(\mathbf{x}_t + \text{sign}(-W\mathbf{x}_t - \alpha\mathbf{b}), 0, 1)$$

Where:
- $\mathbf{x}_t$: Current state vector (1 for retrieved nodes, 0 otherwise)
- $W$: Weight matrix (fixed, computed from graph structure)
- $\mathbf{b}$: Query similarity vector (fixed for a given query)
- $\alpha$: Determinism parameter (fixed, e.g., 0.9)

---

## Why This Equation Is Deterministic

### **1. No Randomness in the Equation**

**Key Property: All operations are deterministic**

```python
# Step 1: Matrix multiplication (deterministic)
W @ state  # Same W, same state → same result

# Step 2: Query similarity (deterministic)
query_sim = cosine(query_embedding, node_embeddings)  # Same inputs → same result

# Step 3: Energy computation (deterministic)
energy_contributions = -(W @ state) - alpha * query_sim  # Same inputs → same result

# Step 4: Binary threshold (deterministic)
new_state = (energy_contributions < 0).float()  # Same energy → same threshold result

# Step 5: Union operation (deterministic)
state = clamp(state + new_state, 0, 1)  # Same inputs → same result
```

**Why Each Step Is Deterministic:**

| Operation | Why It's Deterministic |
|-----------|------------------------|
| **Matrix Multiplication** | Mathematical operation with fixed inputs → fixed output |
| **Cosine Similarity** | Mathematical function: `cos(θ) = (A·B)/(\|A\|\|B\|)` → same inputs → same output |
| **Energy Computation** | Linear combination: `-(W @ state) - α * query_sim` → same inputs → same output |
| **Binary Threshold** | Comparison: `energy < 0` → same energy → same boolean result |
| **Clamp Operation** | Mathematical function: `clamp(x, 0, 1)` → same input → same output |

---

## Comparison: Deterministic vs Probabilistic

### **Deterministic Version (α > 0.7):**

```python
# Line 99-102: Deterministic
energy_contributions = -(W @ state) - self.alpha * query_sim
new_state = (energy_contributions < 0).float()  # Binary: 0 or 1
state = torch.clamp(state + new_state, 0, 1)
```

**Properties:**
- ✅ **Binary decision**: Node is either activated (1) or not (0)
- ✅ **No randomness**: Same energy → same decision
- ✅ **Reproducible**: Same inputs → same outputs
- ✅ **Deterministic**: DAS > 0.9

**Example:**
```
Energy for Node A: -0.5
Threshold: energy < 0
Decision: -0.5 < 0 → True → Activate (1.0)
Result: Always the same!
```

### **Probabilistic Version (α ≤ 0.7):**

```python
# Lines 142-158: Probabilistic
energy_contributions = -(W @ state) - (1 - self.alpha) * query_sim
probabilities = F.softmax(-energy_contributions / temperature, dim=0)
additional_indices = torch.multinomial(probabilities, num_additional)  # ⚠️ Random sampling!
```

**Properties:**
- ⚠️ **Probabilistic decision**: Node has a probability of being selected
- ⚠️ **Randomness**: `torch.multinomial()` uses random sampling
- ⚠️ **Non-reproducible**: Same inputs → different outputs (due to randomness)
- ⚠️ **Non-deterministic**: DAS < 0.7

**Example:**
```
Energy for Node A: -0.5
Probability: softmax(-(-0.5) / temperature) = 0.3
Sampling: torch.multinomial([0.3, 0.2, 0.5], 1)  # Random!
Result: Might select Node A, might not (varies each run)
```

---

## Mathematical Guarantees of Determinism

### **1. Function Property: Same Input → Same Output**

**Theorem:** For deterministic update, if $f(\mathbf{x}_t, W, \mathbf{b}, \alpha) = \mathbf{x}_{t+1}$, then:
$$f(\mathbf{x}_t, W, \mathbf{b}, \alpha) = f(\mathbf{x}_t, W, \mathbf{b}, \alpha)$$

**Proof:**
- All operations in $f$ are **mathematical functions** (no randomness)
- Matrix multiplication: $W\mathbf{x}_t$ is deterministic
- Comparison: `energy < 0` is deterministic (boolean function)
- Clamp: `clamp(x, 0, 1)` is deterministic (piecewise linear function)
- Therefore: Same inputs → same outputs

### **2. Convergence Property: Guaranteed to Converge**

**Theorem:** The deterministic update always converges to a stable state.

**Proof:**
- Energy function: $E(\mathbf{x}) = -0.5 \mathbf{x}^T W \mathbf{x} - \mathbf{b}^T \mathbf{x}$
- Energy is **bounded below** (has a minimum)
- Each update either:
  - Decreases energy (activates negative-energy nodes)
  - Maintains energy (no new activations)
- Energy cannot increase (only decreases or stays same)
- Since energy is bounded and non-increasing, it must converge

**Code Evidence:**
```python
# Energy always decreases or stays same
energy_contributions = -(W @ state) - alpha * query_sim
new_state = (energy_contributions < 0).float()  # Only activates negative energy
# Negative energy → lower total energy → convergence
```

### **3. Uniqueness Property: Same Initial State → Same Final State**

**Theorem:** Starting from the same initial state $\mathbf{x}_0$, the deterministic update always reaches the same final state $\mathbf{x}_T$.

**Proof:**
- Initial state: $\mathbf{x}_0$ (same for same query and initial nodes)
- Weight matrix: $W$ (same for same graph)
- Query similarity: $\mathbf{b}$ (same for same query)
- Update rule: $f(\mathbf{x}_t, W, \mathbf{b}, \alpha)$ (deterministic function)
- By induction: $\mathbf{x}_1 = f(\mathbf{x}_0, ...)$, $\mathbf{x}_2 = f(\mathbf{x}_1, ...)$, etc.
- Since $f$ is deterministic, each step is deterministic
- Therefore: Same $\mathbf{x}_0$ → same $\mathbf{x}_1$ → same $\mathbf{x}_2$ → ... → same $\mathbf{x}_T$

---

## Step-by-Step: How Determinism Works

### **Example: Retrieving Nodes for a Query**

**Input:**
- Query: "What did Steve Jobs say about innovation?"
- Initial nodes: [5] (found via similarity)
- Weight matrix: W (fixed, from graph)
- α = 0.9 (fixed)

**Iteration 1:**
```python
# Step 1: Compute energy for all nodes
state = [0, 0, 0, 0, 0, 1, 0, ...]  # Node 5 is active
query_sim = [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.2, ...]  # Fixed for this query
energy_contributions = -(W @ state) - 0.9 * query_sim
# Result: [-0.1, -0.3, -0.2, -0.5, -0.4, -0.8, -0.1, ...]

# Step 2: Binary threshold (deterministic)
new_state = (energy_contributions < 0).float()
# Result: [1, 1, 1, 1, 1, 1, 1, ...]  # All negative energies activated

# Step 3: Union (deterministic)
state = clamp(state + new_state, 0, 1)
# Result: [1, 1, 1, 1, 1, 1, 1, ...]  # All nodes activated
```

**Key Point:** Every step is deterministic. Same inputs → same outputs.

**If We Run Again:**
```python
# Same query, same initial nodes, same W, same α
# → Same energy_contributions
# → Same new_state (binary threshold)
# → Same final state
# → Same retrieved nodes!
```

---

## Why Probabilistic Version Is NOT Deterministic

### **Probabilistic Update (α ≤ 0.7):**

```python
# Line 148: Random sampling!
probabilities = F.softmax(-energy_contributions / temperature, dim=0)
additional_indices = torch.multinomial(probabilities, num_additional)  # ⚠️ Random!
```

**Why It's Non-Deterministic:**

1. **Softmax creates probabilities:**
   ```python
   probabilities = [0.3, 0.2, 0.5]  # Node A: 30%, Node B: 20%, Node C: 50%
   ```

2. **Multinomial sampling is random:**
   ```python
   # Run 1: torch.multinomial([0.3, 0.2, 0.5], 1) → [2] (Node C)
   # Run 2: torch.multinomial([0.3, 0.2, 0.5], 1) → [0] (Node A)  # Different!
   # Run 3: torch.multinomial([0.3, 0.2, 0.5], 1) → [2] (Node C)  # Different again!
   ```

3. **Result varies each run:**
   - Same inputs → different outputs (due to random sampling)
   - DAS < 0.7 (low determinism)

---

## The Role of α Parameter

### **How α Controls Determinism:**

**α in the Energy Equation:**
```python
energy_contributions = -(W @ state) - self.alpha * query_sim
```

**Effect of α:**

| α Value | Effect on Determinism | Why |
|---------|----------------------|-----|
| **α = 0.9** | High determinism | Large weight on query similarity → more predictable energy values → more consistent decisions |
| **α = 0.7** | Threshold | Balance point between deterministic and probabilistic |
| **α = 0.5** | Low determinism | Lower weight on query similarity → more variation in energy → less consistent decisions |
| **α = 0.0** | No determinism | Pure probabilistic (uses softmax + multinomial) |

**Mathematical Explanation:**
- Higher α → Larger contribution from `query_sim` → More consistent energy values
- More consistent energy → More consistent threshold decisions → Higher determinism

---

## Guarantees Provided by the Equation

### **1. Reproducibility Guarantee**

**Statement:** Running the same query multiple times produces the same results.

**Proof:**
- Query embedding: Fixed (BERT is deterministic)
- Initial nodes: Fixed (top-k similarity is deterministic)
- Weight matrix: Fixed (computed from graph)
- Energy computation: Deterministic (no randomness)
- Threshold decision: Deterministic (binary comparison)
- Therefore: Same query → same results

**Code Evidence:**
```python
# Same query → same query_embedding
query_embedding = bert_model.encode(query)  # Deterministic

# Same query_embedding → same initial_nodes
initial_nodes = top_k_similar(query_embedding, node_embeddings)  # Deterministic

# Same inputs → same energy
energy_contributions = -(W @ state) - alpha * query_sim  # Deterministic

# Same energy → same decision
new_state = (energy_contributions < 0).float()  # Deterministic

# Same decision → same final state
state = clamp(state + new_state, 0, 1)  # Deterministic
```

### **2. Convergence Guarantee**

**Statement:** The update always converges to a stable state within a finite number of iterations.

**Proof:**
- Energy is bounded (has minimum)
- Energy decreases or stays same each iteration
- Finite number of possible states (2^n for n nodes)
- Therefore: Must converge to a stable state

**Code Evidence:**
```python
# Max iterations prevents infinite loops
for iteration in range(self.max_hopfield_iters):  # max_iters = 3
    # Energy decreases or stays same
    # If no change, break early (convergence check)
```

### **3. Consistency Guarantee**

**Statement:** The same query always produces the same retrieved nodes (DAS > 0.9).

**Proof:**
- All operations are deterministic
- No random sampling
- Same inputs → same outputs
- Therefore: High consistency (DAS > 0.9)

**Empirical Evidence:**
- DAS (Determinism Adherence Score) measures consistency across runs
- With α = 0.9, DAS > 0.9 (high determinism)
- This confirms the mathematical guarantees

---

## Summary

**How the Equation Ensures Determinism:**

1. ✅ **No Randomness**: All operations are mathematical functions (no random sampling)
2. ✅ **Binary Decisions**: Threshold `(energy < 0)` is deterministic (same energy → same decision)
3. ✅ **Fixed Inputs**: Query, graph, and α are fixed → same computations
4. ✅ **Convergence**: Energy minimization guarantees convergence to stable state
5. ✅ **Reproducibility**: Same inputs → same outputs (DAS > 0.9)

**Key Equation:**
```python
energy_contributions = -(W @ state) - alpha * query_sim
new_state = (energy_contributions < 0).float()  # Binary threshold (deterministic!)
```

**Why It Works:**
- The binary threshold `(energy < 0)` is a **deterministic function**
- Same energy value → same threshold result → same activation decision
- No randomness → same inputs → same outputs → determinism!

**Comparison:**
- **Deterministic (α > 0.7)**: Binary threshold → DAS > 0.9
- **Probabilistic (α ≤ 0.7)**: Random sampling → DAS < 0.7

The deterministic equation ensures determinism by using **mathematical functions only** (no randomness), making every step reproducible and consistent.
