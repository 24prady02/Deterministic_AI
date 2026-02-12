# Quick Start Guide

## Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Set API key (for answer generation):**
```bash
export OPENAI_API_KEY="your-api-key-here"
# OR
export ANTHROPIC_API_KEY="your-api-key-here"
```

## Run Comparison

### Basic Usage (WikiQuote only)

```bash
python run_comparison.py \
  --api_key "your-api-key" \
  --people "Steve Jobs" "Albert Einstein" "Mahatma Gandhi" \
  --max_examples 20
```

### With HotpotQA

```bash
python run_comparison.py \
  --api_key "your-api-key" \
  --people "Steve Jobs" "Albert Einstein" \
  --use_hotpotqa \
  --max_examples 30
```

### Using Cached Graph (skip scraping)

```bash
python run_comparison.py \
  --api_key "your-api-key" \
  --cache_graph ./results/wikiquote_graph.json \
  --max_examples 50
```

## What It Does

1. **Scrapes WikiQuote** - Builds knowledge graph from specified people
2. **Encodes with Hopfield** - Your deterministic model processes the graph
3. **Initializes RAG Models** - DPR, FiD, Simple Dense RAG, etc.
4. **Executes All Models** - Runs queries through each model
5. **Compares Results** - Generates comparison tables and metrics

## Output

Results are saved in `./results/`:
- `wikiquote_comparison.json` - Detailed results
- `wikiquote_comparison_table.md` - Comparison table
- `wikiquote_graph.json` - Knowledge graph (for caching)
- `hotpotqa_comparison.json` - HotpotQA results (if enabled)

## Example Output

```
Model Comparison Results

| Model | Exact Match | F1 Score | Error Rate |
|-------|-------------|----------|------------|
| hopfield | 0.850 | 0.920 | 0.020 |
| simple_dense_rag | 0.720 | 0.850 | 0.050 |
| fid_rag | 0.750 | 0.880 | 0.030 |
| dpr_rag | 0.680 | 0.820 | 0.080 |
```

## Troubleshooting

### API Key Issues
- Make sure API key is set: `echo $OPENAI_API_KEY`
- Or pass directly: `--api_key "sk-..."`

### Scraping Issues
- WikiQuote may rate limit - increase delay in scraper
- Use `--cache_graph` to skip scraping on subsequent runs

### Memory Issues
- Reduce `--max_examples`
- Use CPU: models will auto-detect

### Model Loading Issues
- Some RAG models require large downloads
- Check internet connection
- Models will fallback gracefully if unavailable













