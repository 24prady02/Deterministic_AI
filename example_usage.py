"""
Example usage of Deterministic AI Architecture
"""
from config import Config
from src.graph_encoder import GraphHopfieldEncoder
from src.retriever import DeterministicRetriever
from src.generator import ConsistencyRepairLayer
from src.data_loader import HotpotQADataLoader
from src.metrics import HotpotQAMetrics

def main():
    # Initialize configuration
    config = Config()
    config.retrieval.alpha = 0.9  # High determinism
    
    print("Initializing components...")
    
    # Initialize encoder
    encoder = GraphHopfieldEncoder(
        embedding_dim=config.model.embedding_dim,
        bert_model_name=config.model.bert_model_name
    )
    
    # Initialize retriever
    retriever = DeterministicRetriever(
        encoder=encoder,
        alpha=config.retrieval.alpha,
        top_k=config.retrieval.top_k,
        max_hops=config.retrieval.max_hops
    )
    
    # Initialize generator
    generator = ConsistencyRepairLayer(retriever=retriever)
    
    # Create example data (simulating HotpotQA format)
    example_paragraphs = [
        {
            'title': 'Barack Obama',
            'paragraph_id': 0,
            'text': 'Barack Obama was the 44th President of the United States. He was born in Hawaii.'
        },
        {
            'title': 'Hawaii',
            'paragraph_id': 0,
            'text': 'Hawaii is a state in the United States. It is located in the Pacific Ocean.'
        },
        {
            'title': 'United States',
            'paragraph_id': 0,
            'text': 'The United States is a country in North America. It has 50 states.'
        }
    ]
    
    supporting_facts = [('Barack Obama', 0), ('Hawaii', 0)]
    question = "Where was Barack Obama born?"
    gold_answer = "Hawaii"
    
    print("\nEncoding graph...")
    # Encode graph
    graph_data = encoder.encode_graph(
        paragraphs=example_paragraphs,
        supporting_facts=supporting_facts,
        max_hops=config.retrieval.max_hops
    )
    
    print(f"Graph encoded: {len(graph_data['node_list'])} nodes")
    
    print("\nRetrieving relevant paragraphs...")
    # Retrieve
    retrieved_nodes, retrieval_metadata = retriever.retrieve(question)
    print(f"Retrieved {len(retrieved_nodes)} nodes")
    print(f"Retrieval metadata: {retrieval_metadata}")
    
    print("\nGenerating answer...")
    # Generate answer
    answer, generation_metadata = generator.generate_with_repair(
        question=question,
        retrieved_node_indices=retrieved_nodes,
        node_list=graph_data['node_list'],
        paragraphs=example_paragraphs
    )
    
    print(f"\nQuestion: {question}")
    print(f"Generated Answer: {answer}")
    print(f"Gold Answer: {gold_answer}")
    
    # Evaluate
    em = HotpotQAMetrics.exact_match(answer, gold_answer)
    f1 = HotpotQAMetrics.token_f1(answer, gold_answer)
    
    print(f"\nExact Match: {em}")
    print(f"F1 Score: {f1:.3f}")
    print(f"Generation metadata: {generation_metadata}")

if __name__ == "__main__":
    main()



