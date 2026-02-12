"""
Test evaluation with small sample to verify it works
"""
import sys
import traceback
from config import Config
from comprehensive_evaluation import run_hotpotqa_with_metrics

def test_small():
    """Test with 10 examples first"""
    print("="*70)
    print("TESTING EVALUATION WITH SMALL SAMPLE (10 examples)")
    print("="*70)
    print("This will verify the evaluation works before running full dataset\n")
    
    try:
        config = Config()
        
        print("Starting test evaluation...")
        results, elapsed_time = run_hotpotqa_with_metrics(
            config=config,
            num_examples=10,  # Small test
            alpha=0.9,
            output_dir="./results",
            checkpoint_interval=5,  # Checkpoint every 5 for testing
            use_repair=False,
            retrieval_only=True
        )
        
        print("\n" + "="*70)
        print("TEST SUCCESSFUL!")
        print("="*70)
        print(f"Processed: {results.get('num_examples', 0)} examples")
        print(f"Time: {elapsed_time/60:.2f} minutes")
        print(f"Time per example: {elapsed_time/results.get('num_examples', 1):.2f} seconds")
        print("\nMetrics:")
        if 'metrics' in results:
            for key, value in results['metrics'].items():
                print(f"  {key}: {value:.4f}")
        print("="*70)
        
        return True
        
    except Exception as e:
        print("\n" + "="*70)
        print("TEST FAILED!")
        print("="*70)
        print(f"Error: {str(e)}")
        print("\nTraceback:")
        traceback.print_exc()
        print("="*70)
        return False

if __name__ == "__main__":
    success = test_small()
    sys.exit(0 if success else 1)
