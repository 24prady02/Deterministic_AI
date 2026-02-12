"""
Analyze recent processing times to see if speed is improving
"""
import os
from datetime import datetime

def analyze_recent():
    """Analyze timing of recent examples"""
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
    
    print("="*70)
    print("RECENT PROCESSING TIME ANALYSIS")
    print("="*70)
    
    # Calculate time between consecutive files
    if len(graph_files) >= 2:
        print("\nTime between consecutive examples (last 10):")
        print("-"*70)
        recent = graph_files[-10:] if len(graph_files) >= 10 else graph_files
        
        times_between = []
        for i in range(1, len(recent)):
            time_diff = recent[i][1] - recent[i-1][1]
            times_between.append(time_diff)
            dt1 = datetime.fromtimestamp(recent[i-1][1])
            dt2 = datetime.fromtimestamp(recent[i][1])
            print(f"Example {i} to {i+1}: {time_diff:.1f}s ({dt1.strftime('%H:%M:%S')} -> {dt2.strftime('%H:%M:%S')})")
        
        if times_between:
            avg_recent = sum(times_between) / len(times_between)
            print(f"\nAverage time per example (recent): {avg_recent:.2f} seconds")
            print(f"Average time per example (recent): {avg_recent/60:.2f} minutes")
            
            # Project remaining time
            remaining = 1000 - len(graph_files)
            estimated_remaining = remaining * avg_recent
            print(f"\nProjected time for remaining {remaining} examples:")
            print(f"  {estimated_remaining/60:.1f} minutes ({estimated_remaining/3600:.2f} hours)")
            print(f"  Total time: {(estimated_remaining + sum(times_between))/60:.1f} minutes")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    analyze_recent()
