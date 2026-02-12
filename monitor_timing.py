"""
Monitor evaluation timing in real-time
"""
import os
import glob
import time
from datetime import datetime

def monitor_timing():
    """Monitor timing of evaluation"""
    cache_dir = "cache"
    
    print("="*70)
    print("EVALUATION TIMING MONITOR")
    print("="*70)
    print(f"Monitoring started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Get initial state
    initial_files = set(glob.glob(os.path.join(cache_dir, "graph_*.pkl")))
    initial_count = len(initial_files)
    print(f"Initial cache files: {initial_count}")
    
    # Wait and check for new files
    print("\nMonitoring for new examples (checking every 10 seconds)...")
    print("Press Ctrl+C to stop monitoring\n")
    
    last_count = initial_count
    start_time = time.time()
    
    try:
        while True:
            time.sleep(10)  # Check every 10 seconds
            
            current_files = set(glob.glob(os.path.join(cache_dir, "graph_*.pkl")))
            current_count = len(current_files)
            
            if current_count > last_count:
                # New files detected
                new_files = current_files - initial_files
                elapsed = time.time() - start_time
                
                # Get timestamps of new files
                new_file_times = []
                for f in new_files:
                    mtime = os.path.getmtime(f)
                    new_file_times.append(mtime)
                
                if new_file_times:
                    new_file_times.sort()
                    first_new = new_file_times[0]
                    latest_new = new_file_times[-1]
                    
                    # Calculate timing
                    examples_processed = current_count - initial_count
                    time_per_example = elapsed / examples_processed if examples_processed > 0 else 0
                    
                    remaining = 1000 - current_count
                    estimated_remaining = remaining * time_per_example
                    estimated_total = elapsed + estimated_remaining
                    
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Update:")
                    print(f"  Examples processed: {examples_processed} (total: {current_count}/1000)")
                    print(f"  Time elapsed: {elapsed/60:.1f} minutes")
                    print(f"  Time per example: {time_per_example:.2f} seconds")
                    print(f"  Estimated remaining: {estimated_remaining/60:.1f} minutes")
                    print(f"  Estimated total time: {estimated_total/60:.1f} minutes ({estimated_total/3600:.2f} hours)")
                    
                    if estimated_total <= 7200:  # 2 hours
                        print(f"  Status: [ON TRACK] Will complete within 2 hours")
                    else:
                        print(f"  Status: [SLOW] May exceed 2 hours")
                    
                    last_count = current_count
            else:
                # No new files
                elapsed = time.time() - start_time
                if elapsed > 60:  # If no activity for 1 minute
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] No new examples in {elapsed:.0f} seconds...")
                    start_time = time.time()  # Reset timer
                    
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        print("="*70)

if __name__ == "__main__":
    monitor_timing()
