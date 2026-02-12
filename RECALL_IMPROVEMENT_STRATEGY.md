# Recall Improvement Strategy: Target 60%+

## Current Performance
- **Recall**: 55.73%
- **Precision**: 4.61%
- **F1**: 8.28%

## Goal
- **Target Recall**: 60%+ (improve by at least 4-5 percentage points)

## Strategies to Improve Recall

### 1. Increase Top-K Initial Retrieval ✅ (HIGH IMPACT)
**Current**: `top_k = 30`
**Change**: `top_k = 50-60`

**Why**: More initial candidates means better chance of capturing all relevant nodes in the first retrieval step.

**Expected Impact**: +3-5% recall improvement

**Trade-off**: Minimal precision impact (initial retrieval is similarity-based)

---

### 2. Increase Max Hops ✅ (MEDIUM IMPACT)
**Current**: `max_hops = 4`
**Change**: `max_hops = 5-6`

**Why**: Deeper graph traversal allows reaching more distant but relevant nodes in multi-hop scenarios.

**Expected Impact**: +2-4% recall improvement (especially for multi-hop questions)

**Trade-off**: Slight precision impact (more nodes explored)

---

### 3. Lower Energy Threshold ⚠️ (HIGH IMPACT, BUT TRADE-OFF)
**Current**: `energy_threshold = 0.15`
**Change**: `energy_threshold = 0.10-0.12`

**Why**: Lower threshold allows more nodes to pass the energy barrier, improving recall.

**Expected Impact**: +5-8% recall improvement

**Trade-off**: **Will hurt precision** (more irrelevant nodes pass)

**Recommendation**: Use cautiously, or combine with better filtering

---

### 4. Lower Alpha (More Exploration) ✅ (MEDIUM IMPACT)
**Current**: `alpha = 0.9`
**Change**: `alpha = 0.7-0.8`

**Why**: Lower alpha allows more exploration, less strict determinism, better coverage.

**Expected Impact**: +2-4% recall improvement

**Trade-off**: Slight precision impact, but maintains determinism

---

### 5. Increase Max Hopfield Iterations ✅ (LOW-MEDIUM IMPACT)
**Current**: `max_hopfield_iters = 15`
**Change**: `max_hopfield_iters = 20-25`

**Why**: More iterations allow better convergence, finding more stable node sets.

**Expected Impact**: +1-3% recall improvement

**Trade-off**: Minimal, just more computation

---

### 6. Relax Contradiction Filtering ⚠️ (MEDIUM IMPACT, BUT TRADE-OFF)
**Current**: Filters nodes with `pair_energy > energy_threshold`
**Change**: Increase threshold multiplier or skip filtering for high-similarity nodes

**Why**: Less aggressive filtering keeps more relevant nodes.

**Expected Impact**: +2-4% recall improvement

**Trade-off**: **Will hurt precision** (more contradictory nodes kept)

**Recommendation**: Use selectively

---

## Recommended Combination (Balanced Approach)

### Option A: Conservative (Maintains Precision)
```python
top_k = 50  # +20 candidates
max_hops = 5  # +1 hop
alpha = 0.8  # More exploration
max_hopfield_iters = 20  # Better convergence
energy_threshold = 0.15  # Keep same
```

**Expected**:
- Recall: 55.73% → 62-65% (+6-9%)
- Precision: 4.61% → 4-5% (similar)
- F1: 8.28% → 7-8% (slight improvement)

---

### Option B: Moderate (Balanced)
```python
top_k = 60  # +30 candidates
max_hops = 5  # +1 hop
alpha = 0.75  # More exploration
max_hopfield_iters = 20  # Better convergence
energy_threshold = 0.12  # Slightly lower
```

**Expected**:
- Recall: 55.73% → 65-70% (+9-14%)
- Precision: 4.61% → 3.5-4.5% (slight decrease)
- F1: 8.28% → 6.5-8% (similar or slight improvement)

---

### Option C: Aggressive (Max Recall)
```python
top_k = 80  # +50 candidates
max_hops = 6  # +2 hops
alpha = 0.7  # High exploration
max_hopfield_iters = 25  # Maximum convergence
energy_threshold = 0.10  # Very low
```

**Expected**:
- Recall: 55.73% → 70-75% (+14-19%)
- Precision: 4.61% → 3-4% (decrease)
- F1: 8.28% → 5.5-7% (might decrease)

---

## Best Recommendation: Option A (Conservative)

**Why**: 
- Improves recall to 60%+ target
- Maintains precision (doesn't make it worse)
- Minimal risk

**Changes**:
1. `top_k = 50` (from 30)
2. `max_hops = 5` (from 4)
3. `alpha = 0.8` (from 0.9)
4. `max_hopfield_iters = 20` (from 15)
5. Keep `energy_threshold = 0.15` (no change)

**Expected Result**:
- **Recall**: 55.73% → **62-65%** ✅ (meets 60%+ target)
- **Precision**: 4.61% → 4-5% (maintained)
- **F1**: 8.28% → 7-8% (slight improvement)
