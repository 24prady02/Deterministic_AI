# Deterministic AI Architecture for HotpotQA Benchmarking

A complete implementation of a deterministic graph-based Hopfield network architecture for multi-hop question answering on the HotpotQA benchmark.

## Overview

This codebase implements a novel architecture that combines:
- **Graph-Hopfield Encoding**: Converts Wikipedia paragraphs into multi-component Hopfield network patterns
- **α-Controlled Retrieval**: Deterministic multi-hop retrieval with tunable determinism parameter
- **Consistency-Preserving Generation**: Answer generation with automatic contradiction repair

## Architecture

### Phase 1: Knowledge Graph Construction (Algorithm 1)

The system encodes HotpotQA paragraphs into a graph structure with:
- **Node Features**: BERT embeddings (768-dim) for each paragraph
- **Edge Types**: Entity-based, hyperlink, semantic similarity, and annotation edges
- **Multi-Component Patterns**: Adjacency slices (k-hop), structural distances, and PageRank scores

### Phase 2: Deterministic Retrieval (Algorithm 2)

α-controlled retrieval pipeline:
- **Initial Retrieval**: Top-k similar nodes via cosine similarity
- **Deterministic Expansion**: Hopfield energy minimization for α > 0.7
- **Probabilistic Expansion**: Softmax energy for α ≤ 0.7
- **Contradiction Filtering**: Energy barrier checks to remove contradictory nodes

### Phase 3: Answer Generation (Algorithm 3)

Knowledge-grounded generation with repair:
- **Context Preparation**: Order retrieved paragraphs by energy
- **LLM Generation**: Generate answer with consistency guardrails
- **Consistency Repair**: Verify claims against graph and repair contradictions

## Documentation

Long-form guides, evaluation notes, methodology, and paper drafts are in **[`docs/`](docs/)**. Retrieval metrics and tracked result JSON live under **`results/`** (start with `results/CANONICAL_RESULTS.md`).

## Installation

```bash
# Clone repository
git clone <repository-url>
cd Deterministic_AI

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (if needed)
python -c "import nltk; nltk.download('punkt')"
```

## Usage

### Step 1: Execute Hopfield Architecture on WikiQuote (Recommended First)

```bash
# Execute your Hopfield network architecture and generate outputs
python execute_hopfield_wikiquote.py \
  --api_key "your-openai-api-key" \
  --people "Steve Jobs" "Albert Einstein" "Mahatma Gandhi" \
  --num_questions 10 \
  --alpha 0.9

# With RAG comparison after execution
python execute_hopfield_wikiquote.py \
  --api_key "your-openai-api-key" \
  --people "Steve Jobs" "Albert Einstein" \
  --num_questions 15 \
  --compare_rag
```

### Step 2: Full Comparison Framework

```bash
# Compare Hopfield vs all RAG models on WikiQuote and HotpotQA
python run_comparison.py \
  --api_key "your-openai-api-key" \
  --people "Steve Jobs" "Albert Einstein" "Mahatma Gandhi" \
  --use_hotpotqa \
  --max_examples 30
```

### Step 3: HotpotQA Evaluation

```bash
# Evaluate on HotpotQA dev set with default alpha=0.9
python evaluate_hotpotqa.py --subset dev --max_examples 100

# Evaluate with custom alpha
python evaluate_hotpotqa.py --alpha 0.7 --subset dev

# Full evaluation with baseline comparison
python evaluate_hotpotqa.py \
  --alpha 0.9 \
  --subset test \
  --compute_das \
  --compare_baselines \
  --output_format latex
```

### Programmatic Usage

```python
from config import Config
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.generator import ConsistencyRepairLayer
from src.data_loader import HotpotQADataLoader

# Load configuration
config = Config()
config.retrieval.alpha = 0.9

# Initialize components
encoder = GraphHopfieldEncoder()
retriever = DeterministicRetriever(encoder, alpha=0.9)
generator = ConsistencyRepairLayer(retriever)

# Load data
data_loader = HotpotQADataLoader()
examples = data_loader.load_examples(subset="dev", max_examples=10)

# Process example
example = examples[0]
graph_data = encoder.encode_graph(
    paragraphs=example['paragraphs'],
    supporting_facts=example['supporting_facts']
)

retrieved_nodes, _ = retriever.retrieve(example['question'])
answer, _ = generator.generate_with_repair(
    question=example['question'],
    retrieved_node_indices=retrieved_nodes,
    node_list=graph_data['node_list'],
    paragraphs=example['paragraphs']
)
```

## Evaluation Metrics

### Standard HotpotQA Metrics
- **Exact Match (EM)**: Exact string match with gold answer
- **F1 Score**: Token-level F1 overlap
- **Joint F1**: Combined answer + supporting facts F1

### Novel Determinism Metrics
- **DAS (Determinism Adherence Score)**: Consistency across multiple runs (0-1, higher is better)
- **CI (Contradiction Index)**: Percentage of contradictory claims (lower is better)
- **MHC (Multi-Hop Capability)**: Difference between multi-hop and single-hop accuracy
- **URS (Update Robustness Score)**: Robustness to graph perturbations (0-1, higher is better)

## Configuration

Edit `config.py` to customize:

```python
from config import Config

config = Config()

# Model settings
config.model.embedding_dim = 768
config.model.bert_model_name = "bert-base-uncased"

# Retrieval settings
config.retrieval.alpha = 0.9  # Determinism parameter [0, 1]
config.retrieval.top_k = 10
config.retrieval.max_hops = 3
config.retrieval.energy_threshold = 0.3

# Evaluation settings
config.evaluation.num_runs = 10  # For DAS computation
config.evaluation.alpha_values = [0.3, 0.5, 0.7, 0.9, 1.0]
```

## Baseline Comparison

The system includes published baseline results from:
- **Multi-Hop Specialized**: HGN (74.3 EM), SAE (75.2 EM), CogQA, QGG, etc.
- **Retrieval-Augmented**: FiD (72.2 EM), RAG (70.1 EM), EMDR², etc.

Results are automatically compared when using `--compare_baselines` flag.

## Expected Performance

Based on the architecture design:
- **Target EM**: ~78.5 (3-4% improvement over HGN/SAE)
- **Target F1**: ~88.0 (1-2% improvement)
- **DAS**: >0.9 at α=0.9
- **CI**: <5% (vs ~15% for GPT-3.5)
- **MHC**: >0.28 (multi-hop advantage)

## Project Structure

```
Deterministic_AI/
├── config.py                 # Configuration settings
├── requirements.txt          # Dependencies
├── evaluate_hotpotqa.py      # Main evaluation script
├── README.md                 # This file
├── QUICKSTART.md             # Quick start guide
├── docs/                     # Guides, evaluation notes, paper drafts
├── src/
│   ├── __init__.py
│   ├── graph_encoder.py      # Algorithm 1: Graph-Hopfield Encoding
│   ├── retriever.py          # Algorithm 2: α-Controlled Retrieval
│   ├── generator.py          # Algorithm 3: Generation with Repair
│   ├── metrics.py            # Evaluation metrics
│   └── data_loader.py        # HotpotQA dataset loader
├── data/                     # Dataset storage (created automatically)
├── cache/                    # HuggingFace cache (created automatically)
└── results/                  # Evaluation results (created automatically)
```

## Key Classes

### GraphHopfieldEncoder
- `encode_graph()`: Main encoding function
- `create_graph()`: Build NetworkX graph from paragraphs
- `compute_energy()`: Compute Hopfield energy

### DeterministicRetriever
- `retrieve()`: Main retrieval function
- `deterministic_hopfield_update()`: Deterministic expansion
- `probabilistic_retrieval()`: Probabilistic expansion
- `contradiction_filtering()`: Remove contradictory nodes

### ConsistencyRepairLayer
- `generate_with_repair()`: Generate and repair answers
- `verify_claim_energy()`: Check claim consistency
- `repair_claim()`: Fix contradictory claims

## Hyperparameter Tuning

Recommended search space:

```python
param_grid = {
    'alpha': [0.3, 0.5, 0.7, 0.9, 1.0],
    'energy_threshold': [0.1, 0.3, 0.5],
    'max_hops': [1, 2, 3],
    'top_k': [5, 10, 20]
}
```

## Output Format

Results are saved as JSON:

```json
{
  "model": "Deterministic-Graph-Hopfield",
  "dataset": "HotpotQA",
  "metrics": {
    "exact_match": 78.5,
    "f1": 88.0,
    "das": 0.92,
    "ci": 4.2,
    "mhc": 0.28
  },
  "comparison": {
    "HGN": {
      "em_improvement_pct": 4.2,
      "f1_improvement_pct": 1.8
    }
  }
}
```

## Troubleshooting

### CUDA Out of Memory
- Reduce `max_examples` for testing
- Use smaller BERT model (e.g., `bert-base-uncased`)
- Set `device="cpu"` in config

### Dataset Loading Issues
- Ensure `datasets` library is installed: `pip install datasets`
- Check internet connection for HuggingFace downloads
- Use `cache_dir` to specify cache location

### NLI Model Loading
- If NLI model fails to load, the system falls back to heuristic contradiction detection
- For better performance, ensure `microsoft/deberta-v3-base` is available

## Citation

If you use this codebase, please cite:

```bibtex
@article{deterministic_ai_2024,
  title={Deterministic AI Architecture for Multi-Hop Question Answering},
  author={Your Name},
  journal={Your Journal},
  year={2024}
}
```

## License

[Specify your license]

## Contact

[Your contact information]


