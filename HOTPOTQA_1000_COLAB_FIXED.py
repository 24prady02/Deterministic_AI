"""
FIXED HOTPOTQA 1000 RETRIEVAL-ONLY EVALUATION
==============================================
This version fixes the recall drop issue by:
1. Creating fresh encoder/retriever per example (fixes state corruption)
2. Optimized hyperparameters (top_k=30, energy_threshold=0.15, etc.)
3. Optional: Remove annotation edges for fair evaluation
"""

# Key changes needed in execute_hopfield_retrieval_only():

def execute_hopfield_retrieval_only_FIXED(
    examples: List[Dict],
    alpha: float = 0.75,  # CHANGED: Lowered from 0.9
    device: str = "cuda",
    output_dir: str = "./results",
    use_annotation_edges: bool = False  # NEW: Option to disable annotation edges
) -> Tuple[List[Dict], Dict]:
    """Execute retrieval-only evaluation (FIXED VERSION)"""
    print("\n" + "="*60)
    print("EXECUTING HOPFIELD RETRIEVAL-ONLY EVALUATION (FIXED)")
    print("="*60)
    
    # NOTE: Encoder/Retriever created INSIDE loop to avoid state corruption
    
    results = []
    start_time = time.time()
    target_time = 7200
    checkpoint_interval = 100
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

    for i, example in enumerate(tqdm(examples, desc="Processing")):
        try:
            example_start = time.time()
            
            question = example['question']
            paragraphs = example['paragraphs']
            supporting_facts = example['supporting_facts']
            
            # ✅ FIX #1: Create fresh encoder/retriever for each example
            # This prevents state corruption from previous examples
            encoder = GraphHopfieldEncoder(device=device)
            retriever = DeterministicRetriever(
                encoder=encoder,
                alpha=alpha,
                top_k=30,  # ✅ FIX #2: Increased from 10
                max_hops=4,  # ✅ FIX #3: Increased from 3
                energy_threshold=0.15,  # ✅ FIX #4: Lowered from 0.5
                max_hopfield_iters=15,  # ✅ FIX #5: Increased from 10
                device=device
            )
            
            # ✅ FIX #6: Optionally remove annotation edges for fair evaluation
            graph_supporting_facts = supporting_facts if use_annotation_edges else None
            
            # Encode graph for this example
            graph_data = encoder.encode_graph(
                paragraphs=paragraphs,
                supporting_facts=graph_supporting_facts,  # May be None
                max_hops=4  # Match retriever max_hops
            )
            
            # Retrieve nodes
            retrieved_nodes, retrieval_metadata = retriever.retrieve(question)
            
            # ... rest of the code remains the same ...
            
        except Exception as e:
            print(f"\n  ⚠ Error processing example {i+1}: {e}")
            # ... error handling ...

# In main(), call with:
# results, summary = execute_hopfield_retrieval_only_FIXED(
#     examples=examples,
#     alpha=0.75,  # Optimized
#     device=device,
#     output_dir=OUTPUT_DIR,
#     use_annotation_edges=False  # Set to True if you want annotation edges (biased but higher recall)
# )
