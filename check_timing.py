"""
Check timing information for processed examples
"""
import os
import glob
from datetime import datetime

def check_timing():
    """Check timing from cache file timestamps"""
    cache_dir = "cache"
    
    if not os.path.exists(cache_dir):
        print("Cache directory not found")
        return
    
    # Get all graph cache files with their timestamps
    graph_files = []
    for f in os.listdir(cache_dir):
        if f.startswith('graph_') and f.endswith('.pkl'):
            filepath = os.path.join(cache_dir, f)
            mtime = os.path.getmtime(filepath)
            graph_files.append((f, mtime))
    
    if not graph_files:
        print("No graph cache files found")
        return
    
    # Sort by modification time
    graph_files.sort(key=lambda x: x[1])
    
    # Get first and last file timestamps
    first_file, first_time = graph_files[0]
    last_file, last_time = graph_files[-1]
    
    first_dt = datetime.fromtimestamp(first_time)
    last_dt = datetime.fromtimestamp(last_time)
    
    total_time_seconds = last_time - first_time
    total_time_minutes = total_time_seconds / 60
    
    num_files = len(graph_files)
    avg_time_per_example = total_time_seconds / num_files if num_files > 1 else 0
    
    print("="*70)
    print("TIMING ANALYSIS")
    print("="*70)
    print(f"\nExamples processed: {num_files}")
    print(f"\nFirst example processed: {first_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Last example processed:  {last_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nTotal time elapsed: {total_time_seconds:.1f} seconds ({total_time_minutes:.2f} minutes)")
    
    if num_files > 1:
        print(f"Average time per example: {avg_time_per_example:.2f} seconds")
        print(f"\nEstimated time for remaining examples:")
        remaining = 1000 - num_files
        estimated_remaining_seconds = remaining * avg_time_per_example
        estimated_remaining_minutes = estimated_remaining_seconds / 60
        print(f"  Remaining: {remaining} examples")
        print(f"  Estimated time: {estimated_remaining_minutes:.1f} minutes ({estimated_remaining_minutes/60:.2f} hours)")
        print(f"  Total estimated time: {(total_time_seconds + estimated_remaining_seconds)/60:.1f} minutes")
    
    print("\n" + "="*70)
    
    # Show recent files
    print("\nRecent files (last 5):")
    for f, mtime in graph_files[-5:]:
        dt = datetime.fromtimestamp(mtime)
        print(f"  {f}: {dt.strftime('%H:%M:%S')}")

if __name__ == "__main__":
    check_timing()
