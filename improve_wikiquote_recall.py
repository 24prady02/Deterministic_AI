"""
Improve WikiQuote Recall and F1 Score
======================================
This script provides optimized hyperparameters and strategies to improve
recall from ~52% to 70%+ and F1 from ~66% to 75%+.
"""

# ============================================================================
# OPTIMIZATION STRATEGIES
# ============================================================================

OPTIMIZATION_RECOMMENDATIONS = {
    "1. Increase Initial Retrieval (top_k)": {
        "current": 10,
        "recommended": [20, 30, 50],
        "rationale": "Current top_k=10 is too small. Increasing to 20-30 will capture more relevant nodes initially.",
        "impact": "High - Directly increases recall by retrieving more candidates"
    },
    
    "2. Increase Hopfield Iterations": {
        "current": 3,
        "recommended": [5, 10, 15],
        "rationale": "More iterations allow the Hopfield network to converge better and explore more nodes.",
        "impact": "High - Allows better multi-hop exploration"
    },
    
    "3. Adjust Alpha (Determinism)": {
        "current": 0.9,
        "recommended": [0.7, 0.8, 0.85],
        "rationale": "Alpha=0.9 is very deterministic. Slightly lower (0.7-0.8) allows more exploration while maintaining determinism.",
        "impact": "Medium - Balances determinism with exploration"
    },
    
    "4. Lower Energy Threshold": {
        "current": 0.3,
        "recommended": [0.1, 0.15, 0.2],
        "rationale": "Lower threshold allows more nodes to pass the energy barrier, increasing recall.",
        "impact": "Medium - Reduces filtering, increases recall"
    },
    
    "5. Increase Max Hops": {
        "current": 3,
        "recommended": [4, 5],
        "rationale": "More hops allow deeper graph traversal, finding more distant but relevant nodes.",
        "impact": "Medium - Better multi-hop retrieval"
    },
    
    "6. Improve Query Encoding": {
        "current": "BERT-base-uncased",
        "recommended": ["sentence-transformers/all-mpnet-base-v2", "sentence-transformers/all-MiniLM-L6-v2"],
        "rationale": "Better sentence encoders provide more semantic query understanding.",
        "impact": "High - Better initial retrieval quality"
    },
    
    "7. Adjust Graph Edge Weights": {
        "current": "Equal weights",
        "recommended": "Weighted by semantic similarity + entity overlap",
        "rationale": "Better edge weights improve multi-hop traversal quality.",
        "impact": "Medium - Better graph structure"
    },
    
    "8. Reduce Contradiction Filtering Aggressiveness": {
        "current": "Strict filtering",
        "recommended": "Relaxed filtering or post-filtering",
        "rationale": "Current filtering might be removing valid nodes. Consider filtering only obvious contradictions.",
        "impact": "Low-Medium - May slightly reduce precision but increase recall"
    }
}

# ============================================================================
# RECOMMENDED CONFIGURATIONS
# ============================================================================

RECOMMENDED_CONFIGS = {
    "High Recall (Target: 70%+)": {
        "alpha": 0.75,
        "top_k": 30,
        "max_hops": 4,
        "energy_threshold": 0.15,
        "max_hopfield_iters": 10,
        "description": "Balanced approach: More initial candidates, more iterations, relaxed filtering"
    },
    
    "Balanced (Target: 65-70% F1)": {
        "alpha": 0.8,
        "top_k": 20,
        "max_hops": 3,
        "energy_threshold": 0.2,
        "max_hopfield_iters": 7,
        "description": "Moderate improvements across all parameters"
    },
    
    "High Precision Maintained (Target: 85%+ Precision, 60%+ Recall)": {
        "alpha": 0.85,
        "top_k": 25,
        "max_hops": 3,
        "energy_threshold": 0.25,
        "max_hopfield_iters": 5,
        "description": "Increases recall while maintaining high precision"
    }
}

# ============================================================================
# CODE MODIFICATIONS
# ============================================================================

def get_optimized_retriever_config(config_name: str = "High Recall"):
    """Get optimized retriever configuration"""
    config = RECOMMENDED_CONFIGS.get(config_name, RECOMMENDED_CONFIGS["High Recall"])
    return config

def print_optimization_guide():
    """Print comprehensive optimization guide"""
    print("="*80)
    print("WIKIQUOTE RECALL & F1 IMPROVEMENT GUIDE")
    print("="*80)
    print("\nCURRENT METRICS:")
    print("  Recall: 51.72% ± 12.60%")
    print("  Precision: 90.99% ± 22.16%")
    print("  F1 Score: 65.95% ± 16.06%")
    print("  Multi-Hop Success: 100.00%")
    
    print("\n" + "="*80)
    print("OPTIMIZATION STRATEGIES")
    print("="*80)
    
    for i, (strategy, details) in enumerate(OPTIMIZATION_RECOMMENDATIONS.items(), 1):
        print(f"\n{i}. {strategy}")
        print(f"   Current: {details['current']}")
        print(f"   Recommended: {details['recommended']}")
        print(f"   Impact: {details['impact']}")
        print(f"   Rationale: {details['rationale']}")
    
    print("\n" + "="*80)
    print("RECOMMENDED CONFIGURATIONS")
    print("="*80)
    
    for config_name, config in RECOMMENDED_CONFIGS.items():
        print(f"\n{config_name}:")
        print(f"  Description: {config['description']}")
        print(f"  Alpha: {config['alpha']}")
        print(f"  Top-K: {config['top_k']}")
        print(f"  Max Hops: {config['max_hops']}")
        print(f"  Energy Threshold: {config['energy_threshold']}")
        print(f"  Max Hopfield Iterations: {config['max_hopfield_iters']}")
    
    print("\n" + "="*80)
    print("IMPLEMENTATION STEPS")
    print("="*80)
    print("""
1. Update WIKIQUOTE_500_COLAB.py:
   - Change top_k from 10 to 30
   - Change max_hopfield_iters from 3 to 10
   - Change alpha from 0.9 to 0.75
   - Change energy_threshold from 0.3 to 0.15
   - Change max_hops from 3 to 4

2. Re-run evaluation:
   python WIKIQUOTE_500_COLAB.py

3. Compare results:
   python calculate_wikiquote_metrics_from_checkpoints.py

4. Fine-tune based on results:
   - If recall still low: increase top_k further (40-50)
   - If precision drops too much: increase energy_threshold slightly
   - If too slow: reduce max_hopfield_iters to 7-8
    """)

if __name__ == "__main__":
    print_optimization_guide()
