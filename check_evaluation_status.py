"""Check detailed evaluation status"""
import os
import json
import glob
import time
from datetime import datetime

def check_status():
    """Check current evaluation status"""
    print("="*70)
    print("WIKIQUOTE EVALUATION STATUS CHECK")
    print("="*70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check for Python process
    print("\n[1] Process Status:")
    try:
        import subprocess
        result = subprocess.run(['tasklist'], capture_output=True, text=True)
        python_count = result.stdout.count('python.exe')
        print(f"  Python processes: {python_count}")
        if python_count > 0:
            print("  [OK] Python process is running")
        else:
            print("  [WARNING] No Python process found")
    except:
        print("  [INFO] Could not check process status")
    
    # Check graph file
    print("\n[2] Graph File:")
    graph_file = 'results/wikiquote_graph.json'
    if os.path.exists(graph_file):
        size = os.path.getsize(graph_file)
        print(f"  [OK] Graph file exists: {size/1024:.1f} KB")
        try:
            with open(graph_file, 'r') as f:
                data = json.load(f)
            people_count = len(data.get('people_data', []))
            print(f"  [OK] Contains data for {people_count} people")
        except:
            print("  [INFO] Could not read graph data")
    else:
        print("  [WARNING] Graph file not found")
    
    # Check checkpoints
    print("\n[3] Checkpoints:")
    checkpoints = sorted(glob.glob('results/wikiquote_checkpoint_*.json'))
    if checkpoints:
        print(f"  [OK] Found {len(checkpoints)} checkpoint(s)")
        latest = checkpoints[-1]
        print(f"  Latest: {os.path.basename(latest)}")
        
        try:
            with open(latest, 'r') as f:
                cp_data = json.load(f)
            checkpoint_num = cp_data.get('checkpoint', 0)
            progress = cp_data.get('progress_pct', 0)
            elapsed = cp_data.get('elapsed_minutes', 0)
            eta = cp_data.get('estimated_remaining_minutes', 0)
            
            print(f"\n  Progress: {checkpoint_num}/500 ({progress:.1f}%)")
            print(f"  Elapsed: {elapsed:.1f} minutes")
            print(f"  ETA: {eta:.1f} minutes remaining")
            print(f"  On track: {'Yes' if cp_data.get('on_track_for_1hr', False) else 'No'}")
        except Exception as e:
            print(f"  [ERROR] Could not read checkpoint: {e}")
    else:
        print("  [INFO] No checkpoints yet")
        print("  Evaluation may still be in initial phase:")
        print("    - Scraping WikiQuote pages")
        print("    - Building knowledge graph")
        print("    - Encoding graph (2-5 minutes)")
        print("    - Processing first 20 questions")
    
    # Check final results
    print("\n[4] Final Results:")
    final_file = 'results/hopfield_execution_results.json'
    if os.path.exists(final_file):
        print(f"  [OK] Final results file exists")
        try:
            with open(final_file, 'r') as f:
                data = json.load(f)
            num_questions = data.get('metrics', {}).get('num_questions', 0)
            print(f"  Questions evaluated: {num_questions}")
        except:
            pass
    else:
        print("  [INFO] Final results not yet available")
    
    print("\n" + "="*70)
    print("RECOMMENDATION:")
    if checkpoints:
        print("  Evaluation is in progress. Check again in a few minutes.")
    else:
        print("  Evaluation is likely in initial phase (scraping/encoding).")
        print("  First checkpoint will appear after 20 questions are processed.")
    print("="*70)

if __name__ == "__main__":
    check_status()
