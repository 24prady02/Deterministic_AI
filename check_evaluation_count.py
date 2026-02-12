"""Check exact count of evaluated questions"""
import os
import glob
import json
from datetime import datetime
import time

def check_count():
    """Check how many questions have been evaluated"""
    print("="*70)
    print("WIKIQUOTE EVALUATION COUNT")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check for final results
    result_files = glob.glob("results/wikiquote_comprehensive_*.json")
    if result_files:
        latest = max(result_files, key=os.path.getmtime)
        try:
            with open(latest, 'r') as f:
                data = json.load(f)
                num_questions = data.get('num_examples', 0)
                print(f"[FINAL RESULTS FOUND]")
                print(f"  File: {os.path.basename(latest)}")
                print(f"  Questions evaluated: {num_questions}")
                print(f"  Status: COMPLETE")
                
                if 'metrics' in data:
                    print(f"\n  Retrieval Metrics:")
                    for key, value in data['metrics'].items():
                        if isinstance(value, float):
                            print(f"    {key}: {value:.4f}")
                        else:
                            print(f"    {key}: {value}")
                
                if 'timing' in data:
                    timing = data['timing']
                    print(f"\n  Timing:")
                    print(f"    Total time: {timing.get('total_seconds', 0)/60:.2f} minutes")
                    print(f"    Time per question: {timing.get('avg_per_example', 0):.2f} seconds")
                
                print("\n" + "="*70)
                print(f"SUMMARY: {num_questions} questions evaluated (COMPLETE)")
                print("="*70)
                return
        except Exception as e:
            print(f"[ERROR] Could not read results: {e}")
    
    # Check checkpoint files
    checkpoint_files = glob.glob("results/wikiquote_checkpoint_*.json")
    if checkpoint_files:
        latest = max(checkpoint_files, key=os.path.getmtime)
        try:
            with open(latest, 'r') as f:
                data = json.load(f)
                checkpoint_num = data.get('checkpoint', 0)
                print(f"[CHECKPOINT FOUND]")
                print(f"  File: {os.path.basename(latest)}")
                print(f"  Questions evaluated: {checkpoint_num}")
                print(f"  Progress: {data.get('progress_pct', 0):.1f}%")
                print(f"  Elapsed: {data.get('elapsed_minutes', 0):.1f} minutes")
                print("\n" + "="*70)
                print(f"SUMMARY: {checkpoint_num} questions evaluated so far")
                print("="*70)
                return
        except Exception as e:
            print(f"[ERROR] Could not read checkpoint: {e}")
    
    # Check cache files (for WikiQuote, we might not have separate cache files)
    # But we can check if evaluation is still running
    print("[NO RESULTS FOUND YET]")
    print("  - No checkpoint files (checkpoints saved every 100 questions)")
    print("  - No final results file")
    print("  - Evaluation may still be in progress")
    print("\n" + "="*70)
    print("SUMMARY: 0 questions evaluated (or evaluation still running)")
    print("="*70)

if __name__ == "__main__":
    check_count()
