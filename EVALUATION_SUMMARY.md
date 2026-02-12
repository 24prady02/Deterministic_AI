# Quick Summary: What You Need for Evaluation

## 🎯 The Essentials (Minimum Requirements)

### 1. **Install Dependencies** (5 minutes)
```bash
pip install -r requirements.txt
```

### 2. **API Key?** ❌ **NOT NEEDED for Retrieval Evaluation!**
**You only need API keys if you want to generate answers.**
- ✅ **For retrieval evaluation (recall, precision, multi-hop)**: NO API KEY NEEDED
- ❌ **For answer generation (EM, F1)**: API key needed

### 3. **Run Retrieval-Only Evaluation** (NO API KEY!)
```bash
# Quick test (10 examples, ~15 minutes)
python evaluate_retrieval_only.py --subset dev --max_examples 10

# Full evaluation (1000 examples, ~1-10 hours)
python evaluate_retrieval_only.py --subset dev --max_examples 1000 --compare_rag
```

**This evaluates:**
- ✅ Recall (how much relevant info retrieved)
- ✅ Precision (how much retrieved is relevant)
- ✅ F1 Score
- ✅ Multi-hop success rate
- ✅ Comparison with RAG baselines

**This does NOT evaluate:**
- ❌ Answer generation quality (EM, F1 on answers)
- ❌ Requires API key for answer generation

---

## 📦 What Gets Downloaded Automatically

✅ **HotpotQA Dataset** (~500MB)
- Downloads automatically on first run
- Cached in `./cache/`

✅ **BERT Model** (~440MB)
- Downloads automatically
- Cached in `~/.cache/huggingface/`

✅ **Other Models** (~500MB)
- Only if needed
- Auto-downloaded

**Total:** ~1.5GB download (one-time)

---

## 💰 Cost Breakdown

### **Free Components:**
- ✅ Dataset download
- ✅ Model downloads
- ✅ Local computation (CPU/GPU)

### **Paid Components (Optional):**
- 💵 **OpenAI API**: ~$5-10 for 1000 examples
- 💵 **Anthropic API**: ~$2-5 for 1000 examples
- 💵 **Cloud GPU** (if needed): ~$0.50-2/hour

### **Total Cost:**
- **Minimum (local LLM)**: $0
- **Recommended (OpenAI API)**: ~$5-15 for full evaluation

---

## ⏱️ Time Estimates

### **First Run (with downloads):**
- 10 examples: ~20-30 minutes
- 100 examples: ~2-3 hours
- 1000 examples: ~6-12 hours

### **Subsequent Runs (cached):**
- 10 examples: ~5-10 minutes
- 100 examples: ~30-60 minutes
- 1000 examples: ~1-5 hours

### **With GPU:**
- 5-20x faster than CPU
- 1000 examples: ~30-60 minutes

---

## 🚀 Quick Start (3 Steps)

### **Step 1: Check Setup**
```bash
python quick_evaluation.py
```
This checks if everything is ready.

### **Step 2: Run Quick Test**
```bash
python evaluate_hotpotqa.py --subset dev --max_examples 10
```
Verify everything works (~15 minutes).

### **Step 3: Run Full Evaluation**
```bash
python evaluate_hotpotqa.py \
  --subset dev \
  --max_examples 1000 \
  --compute_das \
  --compare_baselines
```
Get publication-ready results (~1-10 hours).

---

## 📊 What Results You'll Get

After evaluation, you'll have:

1. **JSON Results File**: `results/results_alpha_0.9.json`
   - Exact Match (EM) score
   - F1 Score
   - Multi-Hop Capability
   - Contradiction Index
   - Determinism Score
   - Comparison with baselines

2. **LaTeX Table** (optional): `results/results_table_alpha_0.9.tex`
   - Ready to paste into paper

3. **Detailed Results**: Per-example breakdowns

---

## ⚠️ Common Issues

### **"No module named 'datasets'"**
→ `pip install datasets`

### **"OpenAI API key not found"**
→ Set `export OPENAI_API_KEY="sk-..."` or use local LLM

### **"CUDA out of memory"**
→ Use CPU: modify code to use `device="cpu"`

### **"Download fails"**
→ Check internet connection, try again

---

## 📋 Complete Checklist

Before starting:

- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] API key set (optional, but recommended)
- [ ] 10GB+ free disk space
- [ ] Internet connection (for first run)
- [ ] GPU available (optional, but faster)

---

## 🎓 For ICML Submission

**Minimum Required:**
- ✅ 1000+ examples evaluated
- ✅ Actual EM and F1 scores (not targets)
- ✅ Statistical significance tests
- ✅ Complete end-to-end evaluation

**Recommended:**
- ✅ 5000 examples (full dev set)
- ✅ Multiple runs for statistics
- ✅ Ablation studies
- ✅ Error analysis

---

## 📚 More Details

- **Full Checklist**: See `EVALUATION_CHECKLIST.md`
- **Assessment**: See `ICML_SUBMISSION_ASSESSMENT.md`
- **Quick Start**: Run `python quick_evaluation.py`

---

## 🆘 Need Help?

1. **Run diagnostic**: `python quick_evaluation.py`
2. **Check logs**: Look for error messages
3. **Start small**: Test with 10 examples first
4. **Check documentation**: See `EVALUATION_CHECKLIST.md`

---

**Ready? Start with:**
```bash
python quick_evaluation.py
```

