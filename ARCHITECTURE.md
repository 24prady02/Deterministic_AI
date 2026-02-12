# Architecture Documentation

## System Overview

The Deterministic AI Architecture implements a three-phase pipeline for multi-hop question answering on HotpotQA:

1. **Graph-Hopfield Encoding** (Algorithm 1)
2. **α-Controlled Multi-Hop Retrieval** (Algorithm 2)
3. **Consistency-Preserving Answer Generation** (Algorithm 3)

## Phase 1: Graph-Hopfield Encoding

### Input
- HotpotQA dataset: Wikipedia paragraphs, questions, supporting facts

### Process
1. **Node Creation**: Each Wikipedia paragraph becomes a node
   - Node features: BERT embeddings (768-dim), paragraph_id, entities, timestamp
   
2. **Edge Creation**:
   - **Entity-based edges**: Connect paragraphs sharing named entities
   - **Hyperlink edges**: Use Wikipedia link structure
   - **Semantic edges**: Cosine similarity > threshold between embeddings
   - **Annotation edges**: Explicit connections from HotpotQA supporting facts

3. **Pattern Encoding** (Multi-component):
   - Node embeddings: 768-dim BERT embeddings
   - Adjacency slices: 3-hop connectivity matrices
   - Edge-type encodings: One-hot for [entity, link, semantic, annotation]
   - Structural distance: Shortest path between nodes
   - Global relational: PageRank scores as importance weights

### Output
- Multi-component Hopfield network pattern
- Weight matrix W for energy computation

## Phase 2: Deterministic Retrieval

### Algorithm Flow

```
Input: Query Q, determinism parameter α ∈ [0,1]

1. Query Encoding:
   q = BERT(Q)  // Query embedding
   
2. Initial Retrieval (α=0 → pure similarity):
   S₀ = Top-k similar nodes via cosine(q, node_embeddings)
   
3. Deterministic Expansion (α-controlled):
   For each retrieved node n in S₀:
     // Energy-based expansion
     E(x) = -∑ᵢ∑ⱼ Wᵢⱼ xᵢxⱼ - ∑ᵢ bᵢxᵢ
     where Wᵢⱼ = adjacency_slice × edge_type_weight
     
     // α blends deterministic vs probabilistic
     if α > 0.7:
         nodes = deterministic_hopfield_update(q, E, max_iters=3)
     else:
         nodes = softmax_energy(q, E, temperature=1/α)
     
     Add nodes to retrieved_set
   
4. Contradiction Filtering:
   // Energy barrier check from Theorem 3
   For each node pair (a,b):
     if E(a,b) > threshold_τ:
         mark as contradictory, keep higher-energy node
```

### Key Components

- **Initial Retrieval**: Cosine similarity between query and node embeddings
- **Deterministic Update**: For α > 0.7, uses energy minimization
- **Probabilistic Update**: For α ≤ 0.7, uses softmax over energy
- **Contradiction Filtering**: Removes nodes with high energy barriers

## Phase 3: Answer Generation with Repair

### Algorithm Flow

```
1. Context Preparation:
   C = Concatenate retrieved paragraphs in energy-descending order
   
2. LLM Prompting (with consistency guardrails):
   Prompt = f"""
   Question: {Q}
   Context: {C}
   
   Instructions:
   1. Answer must only use facts from Context
   2. If contradictory facts exist, use the most recent/highest-energy
   3. Mark uncertain parts with [UNVERIFIED]
   """
   
3. Consistency Repair Layer:
   // Post-generation validation
   For each claim in answer:
     - Extract supporting entities
     - Verify against retrieved graph via energy function
     - If E(claim) < 0 (negative energy = inconsistent):
         repair_claim = retrieve_correct_fact_from_graph(claim)
         Replace claim with repair_claim
```

### Key Components

- **Context Ordering**: By energy (higher = more consistent)
- **Generation**: LLM with consistency instructions
- **Repair**: NLI-based contradiction detection and fact replacement

## Energy Function

The Hopfield energy function is:

```
E(x) = -0.5 * x^T W x - b^T x
```

Where:
- `x`: State vector (1 for retrieved nodes, 0 otherwise)
- `W`: Weight matrix (from graph structure and node similarities)
- `b`: Bias vector (query similarity)

## Determinism Parameter α

- **α = 0**: Pure similarity-based retrieval (no determinism)
- **α = 0.5**: Balanced probabilistic retrieval
- **α = 0.7**: Threshold for deterministic vs probabilistic
- **α = 0.9**: High determinism (recommended)
- **α = 1.0**: Fully deterministic

## Evaluation Metrics

### Standard Metrics
- **Exact Match (EM)**: Exact string match
- **F1 Score**: Token-level overlap
- **Joint F1**: Answer + supporting facts

### Novel Metrics
- **DAS**: Determinism Adherence Score (consistency across runs)
- **CI**: Contradiction Index (percentage of contradictory claims)
- **MHC**: Multi-Hop Capability (multi-hop - single-hop accuracy)
- **URS**: Update Robustness Score (robustness to graph changes)

## Implementation Details

### Graph Encoding
- Uses NetworkX for graph structure
- BERT-base-uncased for embeddings (can be upgraded to RoBERTa-large)
- PageRank for global importance
- Multi-hop adjacency matrices (up to 3 hops)

### Retrieval
- Initial top-k: 10 nodes (configurable)
- Max hops: 3 (configurable)
- Energy threshold: 0.3 (configurable)
- Hopfield iterations: 3 (configurable)

### Generation
- Default LLM: GPT-2 (can be replaced with larger models)
- NLI model: DeBERTa-v3-base for contradiction detection
- Fallback: Template-based generation if LLM unavailable

## Performance Targets

Based on architecture design:
- **EM**: ~78.5 (3-4% improvement over HGN/SAE)
- **F1**: ~88.0 (1-2% improvement)
- **DAS**: >0.9 at α=0.9
- **CI**: <5% (vs ~15% for GPT-3.5)
- **MHC**: >0.28

## Baseline Comparison

### Multi-Hop Specialized Models
- HGN: 74.3 EM, 86.2 F1
- SAE: 75.2 EM, 86.8 F1
- CogQA: 68.5 EM, 81.7 F1

### Retrieval-Augmented Models
- FiD: 72.2 EM, 84.7 F1
- RAG-Token: 70.1 EM, 82.5 F1
- EMDR²: 73.4 EM, 85.2 F1

## File Structure

```
src/
├── graph_encoder.py    # Algorithm 1 implementation
├── retriever.py        # Algorithm 2 implementation
├── generator.py        # Algorithm 3 implementation
├── metrics.py          # Evaluation metrics
└── data_loader.py      # Dataset loading

evaluate_hotpotqa.py    # Main evaluation script
config.py               # Configuration
example_usage.py        # Usage examples
```

## Key Classes

### GraphHopfieldEncoder
- `encode_graph()`: Main encoding function
- `create_graph()`: Build NetworkX graph
- `compute_energy()`: Compute Hopfield energy

### DeterministicRetriever
- `retrieve()`: Main retrieval function
- `deterministic_hopfield_update()`: Deterministic expansion
- `probabilistic_retrieval()`: Probabilistic expansion
- `contradiction_filtering()`: Remove contradictions

### ConsistencyRepairLayer
- `generate_with_repair()`: Generate and repair
- `verify_claim_energy()`: Check consistency
- `repair_claim()`: Fix contradictions

## Future Improvements

1. **Better Entity Extraction**: Replace simple heuristics with NER model
2. **Larger LLMs**: Use GPT-3.5/4 or LLaMA for generation
3. **Graph Optimization**: Pre-compute and cache graph structures
4. **Distributed Processing**: Parallelize graph encoding
5. **Advanced NLI**: Fine-tune NLI model on HotpotQA contradictions














