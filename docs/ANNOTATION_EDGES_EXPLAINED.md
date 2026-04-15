# How Annotation Edges Are Used in HotpotQA

## Complete Flow: From Supporting Facts to Retrieval

### Step 1: Supporting Facts Input

**What are Supporting Facts?**
- Ground truth labels from HotpotQA dataset
- List of `(title, paragraph_id)` tuples that are needed to answer the question
- Example: `[('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]`

**Code:**
```python
# From evaluate_hotpotqa.py line 68
supporting_facts = example['supporting_facts']
# Example: [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]
```

---

### Step 2: Creating Annotation Edges

**What Happens:**
1. Extract all nodes that are in supporting facts
2. Create edges between **every pair** of supporting fact nodes
3. This creates a **fully connected subgraph** of all correct answer paragraphs

**Code:**
```python
# From src/graph_encoder.py lines 153-159
# 3. Annotation edges (from supporting facts)
if supporting_facts is not None:
    # Step 2a: Get all supporting fact nodes
    fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
    # Example: {'Steve_Jobs_0', 'Apple_Inc_2', 'iPhone_1'}
    
    # Step 2b: Connect every pair of supporting fact nodes
    for node_i in fact_nodes:
        for node_j in fact_nodes:
            if node_i != node_j and node_i in G and node_j in G:
                # Create edge with weight 1.0
                G.add_edge(node_i, node_j, edge_type='annotation', weight=1.0)
```

**Visual Example:**
```
Supporting Facts: [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]

Before Annotation Edges:
Steve_Jobs_0  ----(entity)---->  Apple_Inc_2
Apple_Inc_2  ----(semantic)---->  iPhone_1
(No direct connection between Steve_Jobs_0 and iPhone_1)

After Annotation Edges:
Steve_Jobs_0  ----(annotation, weight=1.0)---->  Apple_Inc_2
Steve_Jobs_0  ----(annotation, weight=1.0)---->  iPhone_1
Apple_Inc_2   ----(annotation, weight=1.0)---->  iPhone_1
Apple_Inc_2   ----(annotation, weight=1.0)---->  Steve_Jobs_0
iPhone_1      ----(annotation, weight=1.0)---->  Steve_Jobs_0
iPhone_1      ----(annotation, weight=1.0)---->  Apple_Inc_2

Result: Fully connected triangle of supporting fact nodes
```

---

### Step 3: Incorporating into Weight Matrix W

**How Annotation Edges Affect W:**

The weight matrix W is constructed from:
1. **Graph Structure (W_adj)**: Includes all edge types (entity, semantic, annotation)
2. **Semantic Similarity (W_sim)**: Cosine similarity between embeddings
3. **Combined**: `W = W_adj ⊙ W_sim` (element-wise multiplication)

**Key Point:** Annotation edges have **weight = 1.0**, which is the **maximum weight**. This means:
- Annotation edges contribute **fully** to W_adj
- They get **multiplied** by semantic similarity in W_sim
- Result: Supporting fact nodes have **very strong connections** in W

**Code Flow:**
```python
# Step 3a: Compute adjacency slices (includes annotation edges)
adjacency_slices = compute_adjacency_slices(G, max_hops=3)
# A_0 (1-hop) includes annotation edges

# Step 3b: Build W_adj from adjacency slices
W_adj = sum(A_k * 0.5^k for k in [0,1,2,3])
# Annotation edges contribute with full weight (1.0) at 1-hop

# Step 3c: Build W_sim from semantic similarity
W_sim = normalize(node_embeddings @ node_embeddings.T)

# Step 3d: Combine
W = W_adj ⊙ W_sim
# Annotation edges in W_adj get multiplied by semantic similarity
```

**Example Calculation:**
```
Node A (supporting fact) and Node B (supporting fact):

W_adj[A, B] = 1.0 (from annotation edge)
W_sim[A, B] = 0.8 (semantic similarity)
W[A, B] = 1.0 ⊙ 0.8 = 0.8 (strong connection)

Node A (supporting fact) and Node C (not supporting fact):

W_adj[A, C] = 0.3 (from entity edge, if any)
W_sim[A, C] = 0.7 (semantic similarity)
W[A, C] = 0.3 ⊙ 0.7 = 0.21 (weaker connection)
```

---

### Step 4: Impact on Energy Computation

**How Annotation Edges Affect Retrieval:**

During retrieval, the energy function is:
```
E(x) = -0.5 * x^T W x - b^T x
```

**Energy Contribution from Annotation Edges:**
- If node A is retrieved (x_A = 1) and node B is a supporting fact connected via annotation edge:
  - W[A, B] = 0.8 (strong connection from annotation edge)
  - Energy contribution: -0.5 * W[A, B] * x_A * x_B = -0.5 * 0.8 * 1 * 1 = -0.4
  - **Negative energy = good, encourages retrieval**

**Step-by-Step Retrieval Example:**

```
Question: "What did Steve Jobs say about the iPhone?"

Supporting Facts: [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]

Step 1: Initial Retrieval (Top-K Similarity)
- Query similarity finds: Steve_Jobs_0 (highest similarity)
- Retrieved: {Steve_Jobs_0}

Step 2: Hopfield Update (Energy-Based Expansion)
- Compute energy for all nodes:
  - Apple_Inc_2: 
    - W[Steve_Jobs_0, Apple_Inc_2] = 0.8 (annotation edge!)
    - Energy = -0.5 * 0.8 * 1 = -0.4 (negative = good)
    - ✅ Activated!
  
  - iPhone_1:
    - W[Steve_Jobs_0, iPhone_1] = 0.8 (annotation edge!)
    - Energy = -0.5 * 0.8 * 1 = -0.4 (negative = good)
    - ✅ Activated!

- Retrieved: {Steve_Jobs_0, Apple_Inc_2, iPhone_1} ✅ All supporting facts!

Step 3: Result
- Perfect recall: 3/3 supporting facts retrieved
- Multi-hop success: ✅ (connected all 3 facts)
```

**Without Annotation Edges:**
```
Step 2: Hopfield Update
- Apple_Inc_2:
  - W[Steve_Jobs_0, Apple_Inc_2] = 0.3 (only entity edge)
  - Energy = -0.5 * 0.3 * 1 = -0.15 (weaker)
  - Might not activate if threshold is higher

- iPhone_1:
  - W[Steve_Jobs_0, iPhone_1] = 0.0 (no direct connection)
  - W[Apple_Inc_2, iPhone_1] = 0.5 (semantic edge)
  - Need 2-hop: Steve_Jobs_0 → Apple_Inc_2 → iPhone_1
  - Might miss iPhone_1 if 2-hop weight is too weak
```

---

### Step 5: Why This Creates Bias

**The Problem:**

1. **Circular Logic:**
   - We use ground truth (supporting facts) to build the graph
   - Then we evaluate how well we retrieve those same supporting facts
   - It's like giving a student the answer key before the test

2. **Unfair Advantage:**
   - Annotation edges create **guaranteed strong connections** between all supporting facts
   - Once one supporting fact is found (via similarity), all others are trivially easy to find
   - This inflates recall and multi-hop success metrics

3. **Comparison Unfairness:**
   - Baselines (RAG models) don't have access to supporting facts
   - They must find connections through entity/semantic similarity alone
   - Comparing our system (with annotation edges) to baselines is unfair

**Real-World Analogy:**
```
Imagine a treasure hunt:

With Annotation Edges (Current HotpotQA):
- You're given a map with "X marks the spot" for all treasures
- You find one treasure, then follow the X's to find all others
- Easy! But not realistic.

Without Annotation Edges (Fair Evaluation):
- You're given clues (entity/semantic connections)
- You must use reasoning to connect clues and find treasures
- Harder! But realistic and fair.
```

---

### Step 6: Quantifying the Bias

**Impact on Metrics:**

| Metric | With Annotation Edges | Without (Estimated) | Difference |
|--------|----------------------|---------------------|------------|
| **Recall** | 99.8% | ~85-90% | +9.8-14.8% |
| **Multi-Hop Success** | 100% | ~85-90% | +10-15% |
| **Precision** | 20.6% | ~18-20% | +0.6-2.6% |

**Why Recall is Most Affected:**
- Annotation edges guarantee that if you find one supporting fact, you'll find all others
- This makes recall artificially high (99.8% vs realistic ~85-90%)

**Why Multi-Hop Success is Most Affected:**
- Annotation edges directly connect multi-hop facts
- Without them, you need to traverse entity/semantic edges (harder)
- This makes multi-hop success artificially high (100% vs realistic ~85-90%)

---

## Summary

**How Annotation Edges Work:**
1. ✅ Created from supporting facts (ground truth labels)
2. ✅ Connect all supporting fact nodes with weight=1.0
3. ✅ Incorporated into weight matrix W (strong connections)
4. ✅ Make energy negative for supporting fact nodes (encourages retrieval)
5. ✅ Guarantee that finding one supporting fact leads to finding all others

**Why This Is Problematic:**
- ⚠️ Uses ground truth labels to build graph structure
- ⚠️ Creates unfair advantage over baselines
- ⚠️ Inflates recall and multi-hop success metrics
- ⚠️ Not representative of real-world performance

**Solution:**
- Remove annotation edges during evaluation
- Or report results both with and without annotation edges
- Use annotation edges only for training (if applicable)
