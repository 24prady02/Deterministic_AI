"""Check for any recent activity in evaluation"""
import os
import glob
from datetime import datetime
import time

def check_activity():
    """Check for any recent files or activity"""
    print("="*70)
    print("RECENT ACTIVITY CHECK")
    print("="*70)
    print(f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Check cache directory
    cache_dir = "cache"
    if os.path.exists(cache_dir):
        files = glob.glob(os.path.join(cache_dir, "graph_*.pkl"))
        if files:
            mtimes = [os.path.getmtime(f) for f in files]
            latest = max(mtimes)
            latest_dt = datetime.fromtimestamp(latest)
            age_minutes = (time.time() - latest) / 60
            
            print(f"Cache files: {len(files)}")
            print(f"Latest file: {latest_dt.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Age: {age_minutes:.1f} minutes ({age_minutes/60:.1f} hours)")
            
            if age_minutes > 30:
                print(f"\n[WARNING] No activity for {age_minutes:.1f} minutes")
                print(f"Evaluation appears to have stopped or not started")
            else:
                print(f"\n[OK] Recent activity detected")
    
    # Check results directory
    results_dir = "results"
    if os.path.exists(results_dir):
        checkpoint_files = glob.glob(os.path.join(results_dir, "hotpotqa_checkpoint_*.json"))
        result_files = glob.glob(os.path.join(results_dir, "hotpotqa_comprehensive_*.json"))
        
        print(f"\nCheckpoint files: {len(checkpoint_files)}")
        print(f"Result files: {len(result_files)}")
        
        if checkpoint_files:
            latest_cp = max(checkpoint_files, key=os.path.getmtime)
            cp_time = datetime.fromtimestamp(os.path.getmtime(latest_cp))
            print(f"Latest checkpoint: {os.path.basename(latest_cp)}")
            print(f"  Time: {cp_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "="*70)
    print("RECOMMENDATION:")
    print("="*70)
    print("If no recent activity, the evaluation may have encountered an error.")
    print("Check the terminal output or restart the evaluation.")
    print("="*70)

if __name__ == "__main__":
    check_activity()
