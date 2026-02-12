"""
Check if evaluation process is running
"""
import subprocess
import sys
import os

def check_process():
    """Check if evaluation process is running"""
    print("="*70)
    print("PROCESS STATUS CHECK")
    print("="*70)
    
    # Check for Python processes
    try:
        result = subprocess.run(
            ['tasklist', '/FI', 'IMAGENAME eq python.exe'],
            capture_output=True,
            text=True
        )
        
        if 'python.exe' in result.stdout:
            print("[RUNNING PROCESSES]")
            lines = result.stdout.strip().split('\n')
            python_lines = [l for l in lines if 'python.exe' in l]
            print(f"  Found {len(python_lines)} Python process(es):")
            for line in python_lines[1:]:  # Skip header
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 2:
                        pid = parts[1]
                        print(f"    - PID: {pid}")
        else:
            print("[RUNNING PROCESSES] No Python processes found")
            print("  Evaluation may have stopped or not started")
    except Exception as e:
        print(f"[RUNNING PROCESSES] Error checking: {e}")
    
    print()
    
    # Check for recent log files or output
    print("[FILES] Checking for recent activity...")
    cache_dir = "cache"
    if os.path.exists(cache_dir):
        import glob
        from datetime import datetime
        import time
        
        files = glob.glob(os.path.join(cache_dir, "graph_*.pkl"))
        if files:
            mtimes = [os.path.getmtime(f) for f in files]
            latest = max(mtimes)
            latest_dt = datetime.fromtimestamp(latest)
            age_minutes = (time.time() - latest) / 60
            
            print(f"  Latest cache file: {latest_dt.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"  Age: {age_minutes:.1f} minutes ago")
            
            if age_minutes > 10:
                print(f"  [WARNING] No activity for {age_minutes:.1f} minutes")
                print(f"  Evaluation appears to have stopped")
            else:
                print(f"  [OK] Recent activity detected")
        else:
            print(f"  No cache files found")
    
    print()
    print("="*70)
    print("RECOMMENDATION:")
    print("="*70)
    print("If no Python processes are running and no new cache files,")
    print("the evaluation may have stopped. Check for errors and restart.")
    print("="*70)

if __name__ == "__main__":
    check_process()
