"""
Diagnose performance bottleneck in evaluation
"""
import time
import torch
from fast_evaluation_1000 import FastEvaluator
from config import Config
from src.data_loader import HotpotQADataLoader

def diagnose_bottleneck():
    """Run a single example and measure time for each step"""
    print("="*70)
    print("PERFORMANCE BOTTLENECK DIAGNOSIS")
    print("="*70)
    
    config = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load a single example
    print("\n[1] Loading example...")
    data_loader = HotpotQADataLoader(
        data_dir=config.data.data_dir,
        cache_dir=config.data.cache_dir
    )
    examples = data_loader.load_examples(
        split="fullwiki",
        subset="dev",
        max_examples=1
    )
    example = examples[0]
    print(f"✓ Loaded example with {len(example['paragraphs'])} paragraphs")
    
    # Initialize evaluator
    print("\n[2] Initializing evaluator...")
    start_init = time.time()
    evaluator = FastEvaluator(config, use_repair=False)
    init_time = time.time() - start_init
    print(f"✓ Initialized in {init_time:.2f}s")
    
    # Check generator model
    print(f"\n[3] Generator model info:")
    if evaluator.generator.llm_model is not None:
        print(f"  Model: {type(evaluator.generator.llm_model).__name__}")
        print(f"  Device: {next(evaluator.generator.llm_model.parameters()).device}")
        print(f"  Parameters: {sum(p.numel() for p in evaluator.generator.llm_model.parameters()):,}")
    else:
        print("  Using template-based generation (no LLM model)")
    
    # Run evaluation with detailed timing
    print("\n[4] Running evaluation with detailed timing...")
    print("-"*70)
    
    question = example['question']
    paragraphs = example['paragraphs']
    supporting_facts = example.get('supporting_facts')
    
    # Step 1: Encoding
    print("\nStep 1: Graph Encoding...")
    start = time.time()
    graph_data = evaluator.encoder.encode_graph_fast(
        paragraphs=paragraphs,
        supporting_facts=supporting_facts,
        max_hops=config.retrieval.max_hops
    )
    encode_time = time.time() - start
    print(f"  Time: {encode_time:.2f}s")
    print(f"  Nodes: {len(graph_data['node_list'])}")
    
    # Step 2: Retrieval
    print("\nStep 2: Retrieval...")
    start = time.time()
    retrieved_nodes, retrieval_metadata = evaluator.retriever.retrieve(question)
    retrieval_time = time.time() - start
    print(f"  Time: {retrieval_time:.2f}s")
    print(f"  Retrieved: {len(retrieved_nodes)} nodes")
    
    # Step 3: Generation
    print("\nStep 3: Generation...")
    start = time.time()
    answer, generation_metadata = evaluator.generator.generate(
        question=question,
        retrieved_node_indices=retrieved_nodes,
        node_list=graph_data['node_list'],
        paragraphs=paragraphs
    )
    generation_time = time.time() - start
    print(f"  Time: {generation_time:.2f}s")
    print(f"  Answer length: {len(answer)} chars")
    
    # Summary
    total_time = encode_time + retrieval_time + generation_time
    print("\n" + "="*70)
    print("TIMING BREAKDOWN")
    print("="*70)
    print(f"Encoding:    {encode_time:6.2f}s ({encode_time/total_time*100:5.1f}%)")
    print(f"Retrieval:   {retrieval_time:6.2f}s ({retrieval_time/total_time*100:5.1f}%)")
    print(f"Generation: {generation_time:6.2f}s ({generation_time/total_time*100:5.1f}%)")
    print(f"Total:       {total_time:6.2f}s")
    print("="*70)
    
    # Identify bottleneck
    print("\nBOTTLENECK ANALYSIS:")
    if generation_time > total_time * 0.5:
        print("  ⚠ GENERATION is the bottleneck (>50% of time)")
        print("  Recommendations:")
        print("    - Use a smaller/faster model (e.g., distilgpt2)")
        print("    - Reduce max_length for generation")
        print("    - Use greedy decoding instead of sampling")
        print("    - Consider using template-based generation for speed")
    elif encode_time > total_time * 0.5:
        print("  ⚠ ENCODING is the bottleneck (>50% of time)")
        print("  Recommendations:")
        print("    - Verify batch processing is working")
        print("    - Check if caching is effective")
        print("    - Consider reducing max_hops")
    elif retrieval_time > total_time * 0.5:
        print("  ⚠ RETRIEVAL is the bottleneck (>50% of time)")
        print("  Recommendations:")
        print("    - Reduce max_hopfield_iters")
        print("    - Reduce top_k")
    else:
        print("  ✓ Time is relatively balanced across steps")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    diagnose_bottleneck()
