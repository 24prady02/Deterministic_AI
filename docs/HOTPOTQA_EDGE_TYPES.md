# HotpotQA Edge Types Used

## Summary

For **HotpotQA evaluation**, the system uses **3 out of 4 possible edge types**:

### ✅ **Edge Types Used:**

1. **Entity-Based Edges** ✅
   - **How**: Connects paragraphs that share named entities (people, places, organizations)
   - **Extraction**: Simple heuristic - capitalized words/phrases
   - **Weight**: Number of overlapping entities
   - **Code**: `src/graph_encoder.py` lines 126-135
   - **Bias**: ❌ None - fair and unbiased

2. **Semantic Edges** ✅
   - **How**: Connects paragraphs with similar meanings (cosine similarity > 0.7)
   - **Method**: BERT embeddings compared via cosine similarity
   - **Weight**: Similarity score (0.7 to 1.0)
   - **Code**: `src/graph_encoder.py` lines 137-151
   - **Bias**: ❌ None - fair and unbiased

3. **Annotation Edges** ✅ ⚠️
   - **How**: Connects all paragraphs that are in the `supporting_facts` (ground truth labels)
   - **Source**: HotpotQA's supporting facts annotations
   - **Weight**: 1.0 (full connection)
   - **Code**: `src/graph_encoder.py` lines 153-159
   - **Bias**: ⚠️ **YES - This creates evaluation bias!**

### ❌ **Edge Types NOT Used:**

4. **Hyperlink Edges** ❌
   - **Status**: Not implemented for HotpotQA
   - **Reason**: Would require hyperlink metadata in paragraphs
   - **Code**: `src/graph_encoder.py` lines 161-162 (commented out)

---

## Code Evidence

### HotpotQA Evaluation (Uses Annotation Edges):
```python
# From evaluate_hotpotqa.py lines 73-77
graph_data = self.encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=supporting_facts,  # ⚠️ Passes supporting facts
    max_hops=self.config.retrieval.max_hops
)
```

### Graph Construction (Creates Annotation Edges):
```python
# From src/graph_encoder.py lines 153-159
# 3. Annotation edges (from supporting facts)
if supporting_facts is not None:  # ⚠️ This is True for HotpotQA
    fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
    for node_i in fact_nodes:
        for node_j in fact_nodes:
            if node_i != node_j and node_i in G and node_j in G:
                G.add_edge(node_i, node_j, edge_type='annotation', weight=1.0)
```

---

## Comparison: HotpotQA vs WikiQuote

| Edge Type | HotpotQA | WikiQuote | Notes |
|-----------|----------|-----------|-------|
| **Entity-Based** | ✅ Yes | ✅ Yes | Fair - no bias |
| **Semantic** | ✅ Yes | ✅ Yes | Fair - no bias |
| **Hyperlink** | ❌ No | ❌ No | Not implemented |
| **Annotation** | ✅ Yes ⚠️ | ❌ No | **Bias issue for HotpotQA** |

---

## Impact of Annotation Edges

### What Annotation Edges Do:
- **Directly connect** all paragraphs that are in the supporting facts
- Create a **fully connected subgraph** of all correct answer paragraphs
- Make it **trivially easy** to find all supporting facts once one is found

### Example:
If a question needs paragraphs A, B, and C to answer:
- **Without annotation edges**: System must find A, B, C through entity/semantic connections (harder)
- **With annotation edges**: System finds A, then immediately finds B and C through annotation edges (easier)

### Impact on Metrics:
- **Recall**: Likely inflated (99.8% may be artificially high)
- **Multi-Hop Success**: Likely inflated (100% may be artificially high)
- **Fairness**: Unfair comparison with baselines (they don't have supporting facts)

---

## Recommendations

### Option 1: Remove Annotation Edges (Recommended)
```python
# In evaluate_hotpotqa.py, change line 75:
graph_data = self.encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=None,  # ✅ Don't use supporting facts
    max_hops=self.config.retrieval.max_hops
)
```

### Option 2: Report Both Configurations
- Run evaluation **with** annotation edges (current setup)
- Run evaluation **without** annotation edges (fair setup)
- Report both results clearly labeled

### Option 3: Use Annotation Edges Only for Training
- Use annotation edges to **learn** graph patterns during training
- Build evaluation graphs **without** annotation edges
- More realistic for real-world deployment

---

## Conclusion

**HotpotQA currently uses:**
- ✅ Entity-based edges (fair)
- ✅ Semantic edges (fair)
- ✅ Annotation edges (⚠️ **biased**)
- ❌ Hyperlink edges (not implemented)

**The annotation edges create evaluation bias** because they use ground truth labels (supporting facts) to build the graph structure, then evaluate retrieval of those same facts. This is like giving a student the answer key before the test.

**WikiQuote results (90.1% recall) are fair** because they don't use annotation edges - only entity and semantic edges.
