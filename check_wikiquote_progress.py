"""Quick script to check WikiQuote evaluation progress"""
import json
import glob
import os
from datetime import datetime

def check_progress():
    """Check current evaluation progress"""
    print("="*70)
    print("WIKIQUOTE EVALUATION PROGRESS")
    print("="*70)
    
    # Find all checkpoints
    checkpoints = sorted(glob.glob('results/wikiquote_checkpoint_*.json'))
    
    if not checkpoints:
        print("\n[STATUS] No checkpoints found yet - evaluation may be starting...")
        print("Check if process is running:")
        print("  - Look for Python processes")
        print("  - Check results/ directory for new files")
        return
    
    # Load latest checkpoint
    latest = checkpoints[-1]
    print(f"\n[LATEST CHECKPOINT] {os.path.basename(latest)}")
    
    with open(latest, 'r') as f:
        data = json.load(f)
    
    checkpoint_num = data.get('checkpoint', 0)
    total_processed = data.get('total_processed', 0)
    progress_pct = data.get('progress_pct', 0)
    elapsed_min = data.get('elapsed_minutes', 0)
    avg_time = data.get('avg_time_per_question', 0)
    eta_min = data.get('estimated_remaining_minutes', 0)
    on_track = data.get('on_track_for_1hr', False)
    
    print(f"\nProgress: {total_processed}/500 ({progress_pct:.1f}%)")
    print(f"Elapsed: {elapsed_min:.1f} minutes")
    print(f"Average: {avg_time:.2f} seconds per question")
    print(f"ETA: {eta_min:.1f} minutes remaining")
    print(f"1-hour target: {'[OK] On track' if on_track else '[WARNING] May exceed'}")
    
    # Show all checkpoints
    print(f"\n[ALL CHECKPOINTS] {len(checkpoints)} found:")
    for cp in checkpoints[-5:]:  # Show last 5
        cp_name = os.path.basename(cp)
        with open(cp, 'r') as f:
            cp_data = json.load(f)
        cp_num = cp_data.get('checkpoint', 0)
        cp_time = cp_data.get('timestamp', '')
        print(f"  {cp_name}: {cp_num} questions at {cp_time}")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    check_progress()
