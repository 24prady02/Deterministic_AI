# How Supporting Facts Are Determined in HotpotQA

## Key Point: They're NOT Deciphered - They're Pre-Labeled Ground Truth

**Important:** Supporting facts are **NOT** automatically extracted or "deciphered" by the system. They come **pre-labeled** in the HotpotQA dataset as **human-annotated ground truth labels**.

---

## Where Supporting Facts Come From

### **1. HotpotQA Dataset Creation (Original Source)**

**HotpotQA Dataset:**
- Created by researchers at Stanford (Yang et al., 2018)
- **Human-annotated** dataset for multi-hop question answering
- Each question has:
  - Question text
  - Answer (gold answer)
  - **Supporting facts** (human-labeled paragraphs needed to answer)

**How They Were Created:**
1. **Crowdworkers** were given questions and Wikipedia paragraphs
2. They **manually identified** which paragraphs are needed to answer each question
3. These were saved as **ground truth labels** in the dataset
4. The dataset is now publicly available with these labels included

**Example from HotpotQA Dataset:**
```json
{
  "question": "What did Steve Jobs say about the iPhone?",
  "answer": "Innovation distinguishes between a leader and a follower.",
  "supporting_facts": {
    "title": ["Steve_Jobs", "Apple_Inc", "iPhone"],
    "sent_id": [0, 2, 1]
  },
  "context": {
    "title": ["Steve_Jobs", "Apple_Inc", "iPhone", "Innovation", ...],
    "sentences": [[...], [...], [...], ...]
  }
}
```

---

## How Your System Reads Supporting Facts

### **Step 1: Loading from Dataset**

**Code:**
```python
# From src/data_loader.py lines 30-44
dataset = load_dataset("hotpot_qa", "fullwiki", cache_dir=self.cache_dir)
# This loads the pre-labeled HotpotQA dataset
```

**What Happens:**
- The `datasets` library loads HotpotQA from HuggingFace
- Each example already contains `supporting_facts` as part of the dataset
- These are **not computed** - they're **read directly** from the dataset

### **Step 2: Parsing Supporting Facts**

**Code:**
```python
# From src/data_loader.py lines 72-90
supporting_facts = []
if 'supporting_facts' in example:
    sf = example['supporting_facts']
    # HotpotQA format: supporting_facts is a dict with 'title' (list) and 'sent_id' (list)
    if isinstance(sf, dict) and 'title' in sf and 'sent_id' in sf:
        titles = sf['title']      # e.g., ["Steve_Jobs", "Apple_Inc"]
        sent_ids = sf['sent_id']  # e.g., [0, 2]
        for title, sent_id in zip(titles, sent_ids):
            supporting_facts.append((title, sent_id))
    # Result: [('Steve_Jobs', 0), ('Apple_Inc', 2)]
```

**What This Does:**
- Extracts the pre-labeled supporting facts from the dataset
- Converts them to a list of `(title, paragraph_id)` tuples
- **No computation or "deciphering"** - just reading the labels

### **Step 3: Using Supporting Facts for Annotation Edges**

**Code:**
```python
# From evaluate_hotpotqa.py lines 73-77
graph_data = self.encoder.encode_graph(
    paragraphs=paragraphs,
    supporting_facts=supporting_facts,  # ⚠️ Pre-labeled ground truth
    max_hops=self.config.retrieval.max_hops
)

# From src/graph_encoder.py lines 153-159
if supporting_facts is not None:
    fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
    # Creates annotation edges between all supporting fact nodes
    for node_i in fact_nodes:
        for node_j in fact_nodes:
            if node_i != node_j:
                G.add_edge(node_i, node_j, edge_type='annotation', weight=1.0)
```

**What This Does:**
- Takes the **pre-labeled** supporting facts
- Creates annotation edges connecting all of them
- **No "deciphering"** - just uses the ground truth labels directly

---

## The Problem: Using Ground Truth Labels

### **Why This Is Problematic:**

1. **Circular Evaluation:**
   ```
   Dataset provides: supporting_facts = [('A', 0), ('B', 2)]  (ground truth)
   ↓
   System uses: Create annotation edges between A and B
   ↓
   System evaluates: How well did we retrieve A and B?
   ↓
   Result: Perfect! (because we used the answer key)
   ```

2. **Not Realistic:**
   - In real-world deployment, you **won't have** supporting facts
   - You must find relevant paragraphs **without** knowing the answer
   - Using supporting facts is like having the answer key before the test

3. **Unfair Comparison:**
   - Baselines (RAG models) don't have access to supporting facts
   - They must find connections through entity/semantic similarity alone
   - Comparing your system (with supporting facts) to baselines is unfair

---

## What "Deciphering" Would Look Like (If It Existed)

**If the system tried to automatically determine supporting facts:**

```python
# Hypothetical: Automatic supporting fact detection (NOT what happens)
def auto_detect_supporting_facts(question, paragraphs):
    # This would be hard! How do you know which paragraphs are needed?
    # You'd need to:
    # 1. Understand the question
    # 2. Find paragraphs that contain answer-relevant information
    # 3. Determine which paragraphs are necessary vs optional
    # 4. Handle multi-hop reasoning
    
    # This is essentially what the retrieval system is trying to do!
    # But we're using ground truth labels instead
    pass
```

**Why This Doesn't Happen:**
- Determining supporting facts automatically is **exactly the problem** we're trying to solve
- If we could do this perfectly, we wouldn't need the retrieval system
- The system is **evaluated on** how well it finds supporting facts
- Using supporting facts to build the graph is circular

---

## Comparison: What Should Happen vs What Does Happen

### **What Should Happen (Fair Evaluation):**
```
1. Question: "What did Steve Jobs say about the iPhone?"
2. Paragraphs: [Steve_Jobs_0, Apple_Inc_2, iPhone_1, Innovation_5, ...]
3. System builds graph using ONLY:
   - Entity edges (shared entities)
   - Semantic edges (similarity > 0.7)
   - Hyperlink edges (if available)
4. System retrieves paragraphs using graph structure
5. Evaluate: Did we retrieve the supporting facts?
   - Supporting facts: [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]
   - Retrieved: [Steve_Jobs_0, Apple_Inc_2, iPhone_1] ✅
   - Recall: 3/3 = 100% (fair)
```

### **What Actually Happens (Current Setup):**
```
1. Question: "What did Steve Jobs say about the iPhone?"
2. Paragraphs: [Steve_Jobs_0, Apple_Inc_2, iPhone_1, Innovation_5, ...]
3. Supporting facts (from dataset): [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]
4. System builds graph using:
   - Entity edges
   - Semantic edges
   - Annotation edges (connecting all supporting facts!) ⚠️
5. System retrieves paragraphs using graph structure
   - Finds Steve_Jobs_0 (via similarity)
   - Finds Apple_Inc_2 (via annotation edge from Steve_Jobs_0)
   - Finds iPhone_1 (via annotation edge from Steve_Jobs_0)
6. Evaluate: Did we retrieve the supporting facts?
   - Supporting facts: [('Steve_Jobs', 0), ('Apple_Inc', 2), ('iPhone', 1)]
   - Retrieved: [Steve_Jobs_0, Apple_Inc_2, iPhone_1] ✅
   - Recall: 3/3 = 100% (but inflated because we used the answer key!)
```

---

## Summary

**How Supporting Facts Are "Deciphered":**
- ❌ **They're NOT deciphered** by the system
- ✅ **They're pre-labeled** in the HotpotQA dataset
- ✅ **They're human-annotated** ground truth labels
- ✅ **They're read directly** from the dataset
- ⚠️ **They're used to create annotation edges** (this creates bias)

**The Flow:**
```
HotpotQA Dataset (human-labeled)
    ↓
load_dataset() reads supporting_facts
    ↓
parse_example() extracts (title, para_id) tuples
    ↓
encode_graph() uses them to create annotation edges
    ↓
Retrieval system uses annotation edges (bias!)
    ↓
Evaluation: "Did we find the supporting facts?" (circular!)
```

**The Solution:**
- Don't use supporting facts during evaluation
- Build graph using only entity, semantic, and hyperlink edges
- Evaluate retrieval fairly without the answer key
