# Google Colab Usage Guide - WikiQuote 500 RETRIEVAL-ONLY Evaluation

## Quick Start

### Step 1: Install Dependencies
```python
!pip install torch transformers networkx scipy scikit-learn beautifulsoup4 requests tqdm
```

**Note**: No `openai` package needed - this is RETRIEVAL-ONLY evaluation!

### Step 2: NO API KEY NEEDED
This is retrieval-only evaluation - no answer generation, so no API key required!

### Step 3: Upload and Run
1. Upload `WIKIQUOTE_500_COLAB.py` to Colab
2. Run the entire file:
```python
exec(open('WIKIQUOTE_500_COLAB.py').read())
```

Or simply:
```python
# Copy and paste the entire WIKIQUOTE_500_COLAB.py content into a Colab cell
# Then run it
```

## Features

✅ **RETRIEVAL-ONLY**: No answer generation, no API calls, much faster!
✅ **Complete Codebase**: All classes and functions in one file
✅ **GPU Acceleration**: Automatically uses Colab's free GPU
✅ **Checkpointing**: Saves progress every 20 evaluations
✅ **Optimizations**: Batch encoding, caching, fast retrieval
✅ **500 Questions**: Evaluates 500 WikiQuote examples
✅ **1-Hour Target**: Designed to complete within 1 hour (faster without generation!)

## Expected Performance in Colab (RETRIEVAL-ONLY)

- **With GPU (T4)**: ~15-30 minutes for 500 questions (much faster without generation!)
- **With CPU**: ~30-60 minutes (should complete within 1 hour)
- **Checkpoints**: Saved every 20 questions
- **Speed**: ~2-4 seconds per question (vs 5-7 seconds with generation)

## Output Files

All files saved to `./results/` directory:
- `wikiquote_checkpoint_20.json` - First checkpoint
- `wikiquote_checkpoint_40.json` - Second checkpoint
- ... (every 20 questions)
- `hopfield_retrieval_results.json` - Final results (RETRIEVAL-ONLY)
- `wikiquote_graph.json` - Knowledge graph (reusable)

## Metrics Reported

**Retrieval-Only Metrics**:
- `avg_num_retrieved`: Average number of nodes retrieved per question
- `avg_retrieval_ratio`: Average ratio of retrieved nodes to total nodes
- `std_num_retrieved`: Standard deviation of retrieved nodes
- `std_retrieval_ratio`: Standard deviation of retrieval ratio
- `avg_processing_time`: Average time per question

## Monitoring Progress

Checkpoints show:
- Progress percentage
- Elapsed time
- Average time per question (should be ~2-4 seconds)
- ETA
- Whether on track for 1-hour target

## What Gets Measured

**RETRIEVAL-ONLY MODE** measures:
- Number of nodes retrieved per question
- Retrieval ratio (retrieved/total nodes)
- Processing time per question
- Retrieval metadata (initial_count, expanded_count, filtered_count)

**NOT measured** (since no generation):
- Answer quality (EM, F1)
- Answer generation time

## Troubleshooting

### Out of Memory?
- Reduce batch size in `encode_text_batch(batch_size=16)` instead of 32
- Process fewer questions: Change `NUM_QUESTIONS = 500` to smaller number

### Slow Performance?
- Ensure GPU is enabled: Runtime → Change runtime type → GPU
- Check GPU usage: `!nvidia-smi`
- Retrieval-only should be much faster (2-4s per question vs 5-7s with generation)

## Customization

Edit these variables in the `main()` function:
```python
NUM_QUESTIONS = 500  # Change number of questions
ALPHA = 0.9  # Determinism parameter [0, 1]
PEOPLE = [...]  # List of people to scrape
```

## Download Results

After completion, download results:
```python
from google.colab import files
files.download('results/hopfield_retrieval_results.json')
```

Or download entire results folder:
```python
!zip -r results.zip results/
files.download('results.zip')
```

## Why Retrieval-Only?

✅ **Much Faster**: No API calls = 2-3x speedup
✅ **No API Costs**: No OpenAI API usage
✅ **Focus on Retrieval**: Measures core retrieval performance
✅ **Easier to Debug**: Simpler pipeline, fewer moving parts
✅ **Still Comprehensive**: Measures all retrieval metrics
