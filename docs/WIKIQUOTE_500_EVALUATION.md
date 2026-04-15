# WikiQuote 500 Example Evaluation - Setup Guide

## Overview
This evaluation runs 500 WikiQuote examples with:
- **Target**: Complete in 1 hour
- **Checkpointing**: Every 20 evaluations
- **Optimizations**: Batch encoding, caching, GPU acceleration

## Quick Start

```bash
# Run with default settings (500 questions, 20 people)
python execute_hopfield_wikiquote.py \
  --api_key "your-openai-api-key" \
  --num_questions 500 \
  --alpha 0.9 \
  --output_dir "./results"

# Use cached graph (faster startup)
python execute_hopfield_wikiquote.py \
  --api_key "your-openai-api-key" \
  --num_questions 500 \
  --cache_graph "./results/wikiquote_graph.json" \
  --output_dir "./results"
```

## Features

### 1. **Automatic Checkpointing**
- Saves progress every 20 evaluations
- Checkpoint files: `wikiquote_checkpoint_20.json`, `wikiquote_checkpoint_40.json`, etc.
- Each checkpoint contains:
  - All results so far
  - Progress percentage
  - Timing information
  - ETA calculation

### 2. **Performance Optimizations**
- **Batch Encoding**: Processes multiple texts together (15-20x faster)
- **Embedding Caching**: Near-instant for repeated texts (41,000x speedup)
- **Query Caching**: Instant for repeated questions
- **GPU Acceleration**: Automatically uses CUDA if available

### 3. **Progress Tracking**
- Real-time progress bar
- Time per question
- ETA calculation
- 1-hour target tracking

### 4. **Enhanced QA Pair Generation**
- Increased from 5 to 20 quotes per person
- Multiple question types:
  - Author identification
  - Quote retrieval
  - Quote completion
- Default: 20 people = ~500+ QA pairs

## Expected Performance

### With GPU (CUDA):
- Graph encoding: ~2-5 minutes (one-time)
- Per question: ~5-7 seconds
- 500 questions: ~40-60 minutes ✅

### With CPU:
- Graph encoding: ~10-15 minutes (one-time)
- Per question: ~10-15 seconds
- 500 questions: ~80-120 minutes ⚠️

## Checkpoint Recovery

If evaluation stops, checkpoints can be loaded:

```python
import json

# Load latest checkpoint
with open('results/wikiquote_checkpoint_480.json', 'r') as f:
    checkpoint = json.load(f)
    
results_so_far = checkpoint['results_so_far']
print(f"Recovered {len(results_so_far)} results")
```

## Output Files

1. **Checkpoints**: `wikiquote_checkpoint_N.json` (every 20 evaluations)
2. **Final Results**: `hopfield_execution_results.json`
3. **Graph Cache**: `wikiquote_graph.json` (reusable)

## Troubleshooting

### Not enough QA pairs?
- Increase number of people: `--people "Person1" "Person2" ... "Person30"`
- Or modify `src/wikiquote_scraper.py` to generate more QA pairs per person

### Running too slow?
- Ensure GPU is available: `python -c "import torch; print(torch.cuda.is_available())"`
- Use cached graph: `--cache_graph "./results/wikiquote_graph.json"`
- Reduce API calls (if using API generation)

### Exceeding 1 hour?
- Check GPU availability
- Reduce API generation time (use faster model)
- Consider retrieval-only mode (skip generation)

## Monitoring

Watch progress in real-time:
```bash
# In another terminal
watch -n 10 "ls -lh results/wikiquote_checkpoint_*.json | tail -1"
```

Check latest checkpoint:
```bash
python -c "import json, glob; files = sorted(glob.glob('results/wikiquote_checkpoint_*.json')); print(json.load(open(files[-1]))['checkpoint'] if files else 'No checkpoints')"
```
