"""
Get current evaluation progress
"""
import os
import glob
import json
from datetime import datetime

def get_progress():
    """Get current progress from cache files and checkpoints"""
    print("="*70)
    print("CURRENT EVALUATION PROGRESS")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Count graph cache files (each represents one example processed)
    cache_dir = "cache"
    if os.path.exists(cache_dir):
        graph_files = [f for f in os.listdir(cache_dir) if f.startswith('graph_') and f.endswith('.pkl')]
        num_processed = len(graph_files)
        print(f"[HOTPOTQA] Graph cache files: {num_processed}")
        print(f"  Estimated examples processed: {num_processed}")
        print(f"  Progress: {num_processed}/1000 ({num_processed/10:.1f}%)")
        
        if num_processed < 100:
            print(f"  Status: Processing... (checkpoint will be saved at 100 examples)")
        elif num_processed >= 100:
            print(f"  Status: Should have checkpoint files (checking...)")
    else:
        print("[HOTPOTQA] Cache directory not found")
        num_processed = 0
    
    print()
    
    # Check for checkpoint files
    hotpotqa_checkpoints = glob.glob("results/hotpotqa_checkpoint_*.json")
    if hotpotqa_checkpoints:
        print(f"[HOTPOTQA] Found {len(hotpotqa_checkpoints)} checkpoint file(s):")
        for cp in sorted(hotpotqa_checkpoints):
            try:
                with open(cp, 'r') as f:
                    data = json.load(f)
                    checkpoint_num = data.get('checkpoint', 0)
                    progress = data.get('progress_pct', 0)
                    elapsed = data.get('elapsed_minutes', 0)
                    print(f"  - Checkpoint {checkpoint_num}: {progress:.1f}% complete, {elapsed:.1f} min elapsed")
            except:
                print(f"  - {os.path.basename(cp)}")
    else:
        print("[HOTPOTQA] No checkpoint files yet (checkpoints saved every 100 examples)")
    
    print()
    
    # Check for WikiQuote (runs after HotpotQA)
    wikiquote_checkpoints = glob.glob("results/wikiquote_checkpoint_*.json")
    if wikiquote_checkpoints:
        print(f"[WIKIQUOTE] Found {len(wikiquote_checkpoints)} checkpoint file(s)")
        for cp in sorted(wikiquote_checkpoints):
            try:
                with open(cp, 'r') as f:
                    data = json.load(f)
                    checkpoint_num = data.get('checkpoint', 0)
                    progress = data.get('progress_pct', 0)
                    print(f"  - Checkpoint {checkpoint_num}: {progress:.1f}% complete")
            except:
                print(f"  - {os.path.basename(cp)}")
    else:
        print("[WIKIQUOTE] Not started yet (runs after HotpotQA)")
    
    print()
    print("="*70)
    print(f"SUMMARY: Approximately {num_processed} examples processed so far")
    print("="*70)

if __name__ == "__main__":
    get_progress()
