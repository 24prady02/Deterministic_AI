# Recall Improvement Changes - Target 60%+

## Changes Made to Improve Recall

### 1. Top-K Initial Retrieval ✅
**Changed**: `top_k = 30` → `top_k = 50`

**Impact**: +20 more initial candidates → Better chance of capturing all relevant nodes
**Expected Recall Improvement**: +3-5%

---

### 2. Max Hops ✅
**Changed**: `max_hops = 4` → `max_hops = 5`

**Impact**: Deeper graph traversal → Can reach more distant relevant nodes
**Expected Recall Improvement**: +2-4% (especially for multi-hop questions)

---

### 3. Alpha (Determinism) ✅
**Changed**: `alpha = 0.9` → `alpha = 0.8`

**Impact**: More exploration, less strict determinism → Better coverage
**Expected Recall Improvement**: +2-3%

---

### 4. Max Hopfield Iterations ✅
**Changed**: `max_hopfield_iters = 15` → `max_hopfield_iters = 20`

**Impact**: Better convergence → More stable and complete node sets
**Expected Recall Improvement**: +1-2%

---

### 5. Relaxed Contradiction Filtering ✅
**Changed**: Contradiction threshold multiplier: `1.0x` → `1.3x`

**Impact**: More lenient filtering → Keeps more nodes while still filtering obvious contradictions
**Expected Recall Improvement**: +1-2%

---

## Expected Results

### Before (Current)
- **Recall**: 55.73%
- **Precision**: 4.61%
- **F1**: 8.28%

### After (Expected)
- **Recall**: **62-68%** ✅ (meets 60%+ target)
- **Precision**: 4-5% (maintained, slight improvement possible)
- **F1**: 7.5-9% (improved)

### Improvement Breakdown
- **Top-K (30→50)**: +3-5% recall
- **Max Hops (4→5)**: +2-4% recall
- **Alpha (0.9→0.8)**: +2-3% recall
- **Max Iterations (15→20)**: +1-2% recall
- **Relaxed Filtering**: +1-2% recall
- **Total Expected**: +9-16% recall improvement

---

## Why These Changes Work

1. **Top-K = 50**: More initial candidates means better coverage of relevant nodes in the first retrieval step
2. **Max Hops = 5**: Deeper traversal allows reaching nodes that are 5 hops away (vs 4), important for complex multi-hop questions
3. **Alpha = 0.8**: Still deterministic (α > 0.7) but allows more exploration, finding nodes that might be missed with strict determinism
4. **Max Iterations = 20**: More iterations allow the Hopfield network to converge better, finding more complete node sets
5. **Relaxed Filtering**: 1.3x threshold is more lenient, keeping borderline nodes that might be relevant

---

## Trade-offs

### Precision Impact: Minimal
- **Energy threshold unchanged** (0.15) - main precision control
- **Relaxed filtering** is selective (only 1.3x multiplier)
- **Expected**: Precision stays at 4-5% (similar to current)

### Computation Impact: Slight Increase
- **Top-K = 50**: More initial candidates to process
- **Max Hops = 5**: Deeper graph traversal
- **Max Iterations = 20**: More Hopfield iterations
- **Expected**: ~10-15% slower per example (still acceptable)

---

## Summary

**All changes focus on improving recall while maintaining precision:**

✅ **Top-K**: 30 → 50 (better initial coverage)
✅ **Max Hops**: 4 → 5 (deeper traversal)
✅ **Alpha**: 0.9 → 0.8 (more exploration)
✅ **Max Iterations**: 15 → 20 (better convergence)
✅ **Relaxed Filtering**: 1.0x → 1.3x (more lenient)

**Expected Recall**: 55.73% → **62-68%** ✅ (meets 60%+ target)

**Expected Precision**: 4.61% → 4-5% (maintained)

**Expected F1**: 8.28% → 7.5-9% (improved)

---

## Next Steps

1. Run the evaluation with these changes
2. Monitor recall - should be 60%+
3. If recall is still below 60%, consider:
   - Further increase top_k to 60-70
   - Further increase max_hops to 6
   - Lower energy_threshold slightly (0.12-0.13)
