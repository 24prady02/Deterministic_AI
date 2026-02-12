"""Count WikiQuote evaluation progress"""
import os
import glob
import json
from datetime import datetime

def count_progress():
    """Count how many questions have been evaluated"""
    print("="*70)
    print("WIKIQUOTE EVALUATION PROGRESS COUNT")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check checkpoint files
    checkpoint_files = glob.glob("results/wikiquote_checkpoint_*.json")
    
    if checkpoint_files:
        # Get the latest checkpoint
        latest_checkpoint = max(checkpoint_files, key=os.path.getmtime)
        
        try:
            with open(latest_checkpoint, 'r') as f:
                data = json.load(f)
                checkpoint_num = data.get('checkpoint', 0)
                progress_pct = data.get('progress_pct', 0)
                elapsed = data.get('elapsed_minutes', 0)
                
                print(f"[LATEST CHECKPOINT]")
                print(f"  File: {os.path.basename(latest_checkpoint)}")
                print(f"  Questions evaluated: {checkpoint_num}/500")
                print(f"  Progress: {progress_pct:.1f}%")
                print(f"  Elapsed time: {elapsed:.1f} minutes")
                print(f"  Estimated remaining: {(500 - checkpoint_num) * (elapsed / checkpoint_num) if checkpoint_num > 0 else 0:.1f} minutes")
        except Exception as e:
            print(f"[ERROR] Could not read checkpoint: {e}")
    else:
        print("[CHECKPOINTS] No checkpoint files found yet")
        print("  (Checkpoints are saved every 100 questions)")
        print("  Evaluation may still be in progress or hasn't reached first checkpoint")
    
    # Check final results
    result_files = glob.glob("results/wikiquote_comprehensive_*.json")
    if result_files:
        latest_result = max(result_files, key=os.path.getmtime)
        try:
            with open(latest_result, 'r') as f:
                data = json.load(f)
                num_questions = data.get('num_examples', 0)
                metrics = data.get('metrics', {})
                
                print(f"\n[FINAL RESULTS]")
                print(f"  File: {os.path.basename(latest_result)}")
                print(f"  Total questions evaluated: {num_questions}")
                print(f"  Retrieval metrics:")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        print(f"    {key}: {value:.4f}")
                    else:
                        print(f"    {key}: {value}")
        except Exception as e:
            print(f"[ERROR] Could not read results: {e}")
    else:
        print(f"\n[FINAL RESULTS] Not yet available")
    
    print("\n" + "="*70)
    
    # Summary
    if checkpoint_files:
        with open(latest_checkpoint, 'r') as f:
            data = json.load(f)
            count = data.get('checkpoint', 0)
            print(f"SUMMARY: {count} questions evaluated so far")
    elif result_files:
        with open(latest_result, 'r') as f:
            data = json.load(f)
            count = data.get('num_examples', 0)
            print(f"SUMMARY: {count} questions evaluated (COMPLETE)")
    else:
        print("SUMMARY: Evaluation in progress (no checkpoints yet)")
    
    print("="*70)

if __name__ == "__main__":
    count_progress()
