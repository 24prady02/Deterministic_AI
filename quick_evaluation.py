"""
Quick Evaluation Script - Get Started Fast
This script helps you run evaluation step-by-step with clear instructions.
"""
import os
import sys
import subprocess

def check_dependencies():
    """Check if required packages are installed"""
    required = [
        'torch', 'numpy', 'transformers', 'datasets', 
        'networkx', 'sentence_transformers', 'faiss'
    ]
    missing = []
    
    for package in required:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print("❌ Missing dependencies:")
        for pkg in missing:
            print(f"   - {pkg}")
        print("\n📦 Install with: pip install -r requirements.txt")
        return False
    else:
        print("✅ All dependencies installed!")
        return True

def check_api_key():
    """Check if API key is set"""
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    if api_key:
        print(f"✅ API key found: {api_key[:10]}...")
        return True
    else:
        print("⚠️  No API key found")
        print("   Set with: export OPENAI_API_KEY='sk-your-key'")
        print("   Or use local LLM (lower quality, but free)")
        return False

def check_disk_space():
    """Check available disk space"""
    import shutil
    total, used, free = shutil.disk_usage(".")
    free_gb = free // (1024**3)
    
    if free_gb < 10:
        print(f"⚠️  Low disk space: {free_gb}GB available (need ~10GB)")
        return False
    else:
        print(f"✅ Disk space OK: {free_gb}GB available")
        return True

def run_quick_test():
    """Run a quick test with 10 examples"""
    print("\n" + "="*60)
    print("🚀 Running Quick Test (10 examples)")
    print("="*60)
    
    cmd = [
        sys.executable, "evaluate_hotpotqa.py",
        "--subset", "dev",
        "--max_examples", "10",
        "--alpha", "0.9",
        "--output_dir", "./results/quick_test"
    ]
    
    print(f"\nCommand: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        print("\n✅ Quick test completed!")
        print("📊 Check results in: ./results/quick_test/")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        return False

def main():
    print("="*60)
    print("📋 Pre-Flight Checklist for Evaluation")
    print("="*60)
    
    checks = {
        "Dependencies": check_dependencies(),
        "API Key": check_api_key(),
        "Disk Space": check_disk_space()
    }
    
    print("\n" + "="*60)
    print("📊 Summary")
    print("="*60)
    
    all_ok = all(checks.values())
    
    for name, status in checks.items():
        status_icon = "✅" if status else "⚠️"
        print(f"{status_icon} {name}")
    
    if not all_ok:
        print("\n⚠️  Some checks failed, but you can still proceed")
        print("   (API key is optional if using local LLM)")
    
    print("\n" + "="*60)
    print("🎯 Next Steps")
    print("="*60)
    
    if checks["Dependencies"]:
        print("\n1. ✅ Ready to run evaluation!")
        print("\n   Quick test (10 examples):")
        print("   python evaluate_hotpotqa.py --subset dev --max_examples 10")
        print("\n   Full evaluation (1000 examples):")
        print("   python evaluate_hotpotqa.py --subset dev --max_examples 1000 --compute_das --compare_baselines")
    else:
        print("\n1. ❌ Install dependencies first:")
        print("   pip install -r requirements.txt")
    
    if not checks["API Key"]:
        print("\n2. ⚠️  Set API key for answer generation:")
        print("   export OPENAI_API_KEY='sk-your-key-here'")
        print("   Or the code will use local LLM (lower quality)")
    
    print("\n" + "="*60)
    
    # Ask if user wants to run quick test
    if checks["Dependencies"]:
        response = input("\n❓ Run quick test now? (y/n): ").strip().lower()
        if response == 'y':
            run_quick_test()

if __name__ == "__main__":
    main()







