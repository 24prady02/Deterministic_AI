# Evaluation Type Analysis

## Current Evaluation: **END-TO-END**

The evaluation is performing **full end-to-end evaluation**, which includes:

### Pipeline Steps:
1. **Graph Encoding** (`encode_graph_fast`)
   - Builds graph from paragraphs
   - Computes embeddings
   - Creates adjacency matrices

2. **Retrieval** (`retriever.retrieve`)
   - Retrieves relevant nodes using Hopfield network
   - Multi-hop expansion

3. **Answer Generation** (`generator.generate`)
   - Uses LLM (GPT-2 by default) to generate answer from retrieved context
   - This is the **SLOWEST** step (likely 40-50 seconds per example)

4. **Metrics Computation**
   - Exact Match (EM): Compares generated answer to gold answer
   - F1 Score: Token-level F1 between generated and gold answer

### Evidence:
- Line 336: `answer, generation_metadata = self.generator.generate(...)`
- Line 350: `em = HotpotQAMetrics.exact_match(answer, gold_answer)`
- Line 351: `f1 = HotpotQAMetrics.token_f1(answer, gold_answer)`

### Why It's Slow:
The generation step uses a local LLM model (GPT-2) which:
- Takes 40-50 seconds per example to generate answers
- Runs on CPU (if no GPU) making it even slower
- Uses `do_sample=True` which is slower than greedy decoding

### If You Want Retrieval-Only Evaluation:
Would need to:
1. Skip the `generator.generate()` step
2. Evaluate retrieval metrics only:
   - Precision/Recall of retrieved nodes vs. supporting facts
   - Multi-hop success rate
   - No answer generation or EM/F1 on answers

---

## Recommendation:

For faster evaluation, you could:
1. **Use retrieval-only evaluation** (skip generation) - would be ~10x faster
2. **Use a faster/smaller model** (e.g., distilgpt2) - would be ~2-3x faster
3. **Use template-based generation** (no LLM) - would be ~20x faster but lower quality
4. **Use greedy decoding** instead of sampling - would be ~1.5x faster
