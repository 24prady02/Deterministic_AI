# Complete Evaluation Checklist for ICML Submission

## 📋 What You Need to Run Full Evaluation

### 1. **Software Dependencies** ✅

Install all required packages:

```bash
# Install core dependencies
pip install -r requirements.txt

# Or install individually:
pip install torch>=2.0.0
pip install numpy>=1.24.0
pip install networkx>=3.0
pip install transformers>=4.30.0
pip install datasets>=2.14.0
pip install sentence-transformers>=2.2.0
pip install faiss-cpu>=1.7.4
pip install tqdm>=4.65.0
pip install scipy>=1.11.0
```

**Key Libraries:**
- `datasets` - For loading HotpotQA
- `transformers` - For BERT embeddings
- `torch` - For neural network operations
- `networkx` - For graph construction
- `faiss-cpu` - For fast similarity search (RAG baselines)

---

### 2. **Dataset: HotpotQA** 📊

**Automatic Download (Recommended):**
The code automatically downloads HotpotQA using HuggingFace `datasets`:

```python
# This happens automatically when you run:
python evaluate_hotpotqa.py --subset dev
```

**What happens:**
- Downloads from HuggingFace Hub: `hotpot_qa` dataset
- Split: `fullwiki` (default) or `distractor`
- Cached in `./cache/` directory
- **Size**: ~500MB download, ~2GB after processing

**Manual Download (if needed):**
```bash
# Option 1: Download via HuggingFace CLI
pip install huggingface_hub
huggingface-cli download hotpot_qa

# Option 2: Download from official site
# https://hotpotqa.github.io/
# Then place in ./data/hotpot_qa/
```

**Dataset Structure:**
- **Train**: 70,000 examples
- **Dev**: 5,000 examples (use this for evaluation)
- **Test**: 7,405 examples

**Storage Requirements:**
- Download: ~500MB
- Cache: ~2GB
- Working directory: ~5GB (with embeddings)

---

### 3. **Pre-trained Models** 🤖

**BERT Model (Automatic Download):**
- Model: `bert-base-uncased`
- **Size**: ~440MB
- **Auto-downloaded** by transformers library
- Cached in `~/.cache/huggingface/transformers/`

**Other Models (Optional):**
- NLI Model: `microsoft/deberta-v3-base` (for contradiction detection)
- **Size**: ~500MB
- Auto-downloaded if used

**Storage:** ~1GB for all models

---

### 4. **Answer Generation** 💬

You have **3 options** for answer generation:

#### **Option A: OpenAI API** (Recommended for best results)
```bash
# Set environment variable
export OPENAI_API_KEY="sk-your-key-here"

# Or in Python:
import os
os.environ["OPENAI_API_KEY"] = "sk-your-key-here"
```

**Cost Estimate:**
- GPT-3.5-turbo: ~$0.002 per 1K tokens
- For 1000 examples: ~$5-10
- For 5000 examples: ~$25-50

**Get API Key:**
1. Go to https://platform.openai.com/
2. Sign up / Log in
3. Go to API Keys section
4. Create new key

#### **Option B: Anthropic Claude API**
```bash
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
```

**Cost Estimate:**
- Claude 3 Haiku: ~$0.25 per 1M tokens
- For 1000 examples: ~$2-5

**Get API Key:**
1. Go to https://console.anthropic.com/
2. Sign up / Log in
3. Create API key

#### **Option C: Local LLM** (Free, but lower quality)
```python
# Uses GPT-2 or other local models
# Already implemented in src/generator.py
# No API key needed, but quality is lower
```

**Recommendation:** Use **OpenAI GPT-3.5-turbo** for best results and reasonable cost.

---

### 5. **Hardware Requirements** 💻

**Minimum:**
- **CPU**: 4+ cores
- **RAM**: 8GB
- **Storage**: 10GB free space
- **GPU**: Optional (CPU works, but slower)

**Recommended:**
- **CPU**: 8+ cores
- **RAM**: 16GB+
- **Storage**: 20GB free space
- **GPU**: NVIDIA GPU with 6GB+ VRAM (CUDA)

**GPU Benefits:**
- BERT encoding: 10-50x faster
- Graph operations: 5-10x faster
- Overall: 5-20x speedup

**Without GPU:**
- 100 examples: ~30-60 minutes
- 1000 examples: ~5-10 hours
- 5000 examples: ~1-2 days

**With GPU:**
- 100 examples: ~5-10 minutes
- 1000 examples: ~30-60 minutes
- 5000 examples: ~3-6 hours

---

### 6. **Directory Structure** 📁

Create these directories (auto-created by code):

```
Deterministic_AI/
├── data/              # Dataset storage
├── cache/            # HuggingFace cache
├── results/          # Evaluation results
├── models/           # Fine-tuned models (optional)
└── src/              # Source code
```

**Auto-created on first run.**

---

### 7. **Configuration** ⚙️

**Default Config (in `config.py`):**
```python
# Already set up, but you can modify:
config.retrieval.alpha = 0.9  # Determinism parameter
config.retrieval.top_k = 10   # Initial retrieval
config.retrieval.max_hops = 3 # Graph hops
```

**No changes needed for basic evaluation.**

---

## 🚀 Step-by-Step Evaluation Process

### **Step 1: Install Dependencies**
```bash
cd Deterministic_AI
pip install -r requirements.txt
```

### **Step 2: Set API Key (for answer generation)**
```bash
# Windows (CMD):
set OPENAI_API_KEY=sk-your-key-here

# Windows (PowerShell):
$env:OPENAI_API_KEY="sk-your-key-here"

# Linux/Mac:
export OPENAI_API_KEY="sk-your-key-here"
```

### **Step 3: Test with Small Sample**
```bash
# Test with 10 examples first
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 10 \
  --alpha 0.9
```

**Expected Output:**
- Downloads HotpotQA (first time only)
- Downloads BERT model (first time only)
- Runs evaluation on 10 examples
- Saves results to `./results/results_alpha_0.9.json`

**Time:** ~5-15 minutes (first run), ~2-5 minutes (subsequent)

### **Step 4: Run Full Evaluation**
```bash
# Evaluate on 1000 examples (recommended minimum)
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --alpha 0.9 \
  --compute_das \
  --compare_baselines \
  --output_format json
```

**Expected Output:**
- Exact Match (EM) score
- F1 Score
- Multi-Hop Capability (MHC)
- Contradiction Index (CI)
- Determinism Adherence Score (DAS)
- Comparison with baselines

**Time:** ~30-60 minutes (with GPU), ~5-10 hours (CPU only)

### **Step 5: Get Statistical Significance**
```bash
# Run multiple times for statistical analysis
for i in {1..5}; do
  python evaluate_hotpotqa.py \
    --subset dev \
    --max_examples 1000 \
    --alpha 0.9 \
    --output_dir ./results/run_$i
done
```

**Then compute:**
- Mean and standard deviation
- Confidence intervals
- Statistical significance tests

---

## 📊 What Results You'll Get

### **Output Files:**
1. `results/results_alpha_0.9.json` - Full results
2. `results/results_table_alpha_0.9.tex` - LaTeX table (if requested)

### **Metrics Included:**
```json
{
  "exact_match": 0.785,      // EM score (0-1)
  "f1": 0.880,                // F1 score (0-1)
  "exact_match_std": 0.012,   // Standard deviation
  "f1_std": 0.008,            // Standard deviation
  "mhc": 0.15,                // Multi-hop capability
  "ci": 4.2,                  // Contradiction index (%)
  "das": 0.92,                // Determinism score (0-1)
  "multi_hop_em": 0.78,       // Multi-hop EM
  "single_hop_em": 0.79,      // Single-hop EM
  "comparison": {              // vs baselines
    "SAE": {
      "baseline_em": 75.2,
      "your_em": 78.5,
      "em_improvement_pct": 4.4
    }
  }
}
```

---

## ⚠️ Common Issues & Solutions

### **Issue 1: "No module named 'datasets'"**
```bash
pip install datasets
```

### **Issue 2: "CUDA out of memory"**
```python
# Reduce batch size or use CPU
# In config.py:
device = "cpu"  # Instead of "cuda"
```

### **Issue 3: "OpenAI API key not found"**
```bash
# Set environment variable (see Step 2 above)
# Or use local LLM (Option C)
```

### **Issue 4: "HotpotQA download fails"**
```bash
# Manual download:
pip install huggingface_hub
python -c "from datasets import load_dataset; load_dataset('hotpot_qa', 'fullwiki')"
```

### **Issue 5: "Slow evaluation"**
- Use GPU if available
- Reduce `max_examples` for testing
- Use smaller BERT model (but lower quality)

---

## 💰 Cost Estimates

### **API Costs (OpenAI GPT-3.5-turbo):**
- **10 examples**: ~$0.05-0.10
- **100 examples**: ~$0.50-1.00
- **1000 examples**: ~$5-10
- **5000 examples**: ~$25-50

### **Compute Costs:**
- **Local (CPU)**: Free (time cost)
- **Local (GPU)**: Free (electricity)
- **Cloud GPU** (if needed): ~$0.50-2.00/hour

### **Total Estimated Cost:**
- **Full evaluation (1000 examples)**: ~$5-15
- **Full evaluation (5000 examples)**: ~$25-60

---

## ✅ Pre-Flight Checklist

Before running evaluation, verify:

- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] API key set (if using OpenAI/Anthropic)
- [ ] At least 10GB free disk space
- [ ] Internet connection (for dataset/model download)
- [ ] Python 3.8+ installed
- [ ] CUDA installed (if using GPU) - optional

---

## 🎯 Recommended Evaluation Plan

### **Phase 1: Quick Test (Day 1)**
```bash
# Test with 10 examples
python evaluate_hotpotqa.py --subset dev --max_examples 10
```
**Goal:** Verify everything works
**Time:** ~15 minutes

### **Phase 2: Small Evaluation (Day 1-2)**
```bash
# Evaluate on 100 examples
python evaluate_hotpotqa.py --subset dev --max_examples 100 --compute_das
```
**Goal:** Get initial results
**Time:** ~1-2 hours

### **Phase 3: Full Evaluation (Day 2-3)**
```bash
# Evaluate on 1000 examples
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --compute_das \
  --compare_baselines
```
**Goal:** Get publication-ready results
**Time:** ~5-10 hours

### **Phase 4: Statistical Analysis (Day 3-4)**
- Run multiple times
- Compute confidence intervals
- Statistical significance tests
- Update paper with results

---

## 📝 Next Steps After Evaluation

1. **Update Paper:**
   - Replace "target" with actual results
   - Add confidence intervals
   - Include statistical significance

2. **Create Tables:**
   - Main results table
   - Ablation studies
   - Comparison with baselines

3. **Analysis:**
   - Error analysis
   - Case studies
   - Failure modes

---

## 🆘 Need Help?

If you encounter issues:

1. **Check logs:** Look for error messages
2. **Test components:** Run smaller examples first
3. **Verify setup:** Check all dependencies installed
4. **Check API key:** Verify it's set correctly
5. **Check disk space:** Ensure enough free space

---

**Ready to start? Begin with Phase 1 (Quick Test) above!**







