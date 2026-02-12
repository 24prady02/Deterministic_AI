"""Stop running evaluation process"""
import subprocess
import sys
import os

def stop_python_processes():
    """Stop all Python processes"""
    print("="*70)
    print("STOPPING EVALUATION PROCESS")
    print("="*70)
    
    try:
        # Try Windows taskkill
        result = subprocess.run(
            ['taskkill', '/F', '/IM', 'python.exe'],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("[OK] Python processes terminated")
            print(result.stdout)
        else:
            if "not found" in result.stderr.lower():
                print("[INFO] No Python processes found to terminate")
            else:
                print(f"[WARNING] {result.stderr}")
                
    except Exception as e:
        print(f"[ERROR] Could not stop process: {e}")
    
    # Verify
    print("\n[VERIFICATION]")
    try:
        result = subprocess.run(['tasklist'], capture_output=True, text=True)
        python_count = result.stdout.count('python.exe')
        if python_count == 0:
            print("[OK] No Python processes running")
        else:
            print(f"[WARNING] Still found {python_count} Python process(es)")
    except:
        print("[INFO] Could not verify process status")
    
    print("\n" + "="*70)
    print("PROCESS STOPPED")
    print("="*70)

if __name__ == "__main__":
    stop_python_processes()
