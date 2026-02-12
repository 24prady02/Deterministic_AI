"""
Start fresh evaluation with timing monitoring
"""
import subprocess
import sys
import time
from datetime import datetime

def start_evaluation():
    """Start fresh evaluation and monitor timing"""
    print("="*70)
    print("STARTING FRESH EVALUATION - RETRIEVAL-ONLY MODE")
    print("="*70)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print("Configuration:")
    print("  - HotpotQA: 1000 examples (retrieval-only)")
    print("  - WikiQuote: 500 questions (retrieval-only)")
    print("  - Alpha: 0.9")
    print("  - Checkpoint interval: 100 examples\n")
    
    print("Expected timing (retrieval-only mode):")
    print("  - HotpotQA: ~33-67 minutes (2-4 seconds per example)")
    print("  - WikiQuote: ~17-33 minutes (2-4 seconds per question)")
    print("  - Total: ~50-100 minutes (well under 2 hours)\n")
    
    print("Starting evaluation in background...")
    print("="*70)
    
    # Start the evaluation
    cmd = [
        sys.executable,
        "comprehensive_evaluation.py",
        "--hotpotqa_examples", "1000",
        "--wikiquote_questions", "500",
        "--alpha", "0.9",
        "--checkpoint_interval", "100"
    ]
    
    # Start in background
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    print(f"Evaluation started with PID: {process.pid}")
    print(f"\nMonitor progress with: python get_progress.py")
    print(f"Check detailed status with: python check_evaluation_status_detailed.py")
    print("\nEvaluation is running in background...")
    
    return process.pid

if __name__ == "__main__":
    pid = start_evaluation()
    print(f"\nProcess ID: {pid}")
    print("Evaluation started successfully!")
