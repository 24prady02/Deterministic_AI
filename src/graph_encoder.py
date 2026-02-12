"""
Algorithm 1: HotpotQA Graph-Hopfield Encoding
"""
import torch
import torch.nn as nn
import networkx as nx
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import BertModel, BertTokenizer
from collections import defaultdict
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path


class GraphHopfieldEncoder:
    """
    Implements Algorithm 1: HotpotQA Graph-Hopfield Encoding
    
    Encodes Wikipedia paragraphs into a multi-component Hopfield network pattern
    with node embeddings, adjacency slices, edge-type encodings, structural distances,
    and global relational features (PageRank).
    """
    
    def __init__(
        self,
        embedding_dim: int = 768,
        bert_model_name: str = "bert-base-uncased",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.embedding_dim = embedding_dim
        self.device = device
        
        # Initialize BERT for embeddings
        self.bert_model = BertModel.from_pretrained(bert_model_name)
        self.bert_tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.bert_model.to(device)
        self.bert_model.eval()
        
        # Hopfield network components
        self.W = None  # Weight matrix (will be set during encoding)
        self.patterns = []  # Stored memory patterns
        self.node_features = None
        self.adjacency_slices = None
        self.edge_type_encodings = None
        self.structural_distances = None
        self.pagerank_scores = None
        
        # Edge type mapping
        self.edge_types = {
            'entity': 0,
            'hyperlink': 1,
            'semantic': 2,
            'annotation': 3
        }
        
        # Optimization: Embedding cache for faster retrieval
        self.embedding_cache = {}
        self.query_cache = {}
    
    def encode_text(self, text: str, use_cache: bool = True) -> torch.Tensor:
        """Encode text into BERT embedding with optional caching"""
        # Check cache first
        if use_cache and text in self.embedding_cache:
            return self.embedding_cache[text]
        
        inputs = self.bert_tokenizer(
            text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding="max_length"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            # Use [CLS] token embedding
            embedding = outputs.last_hidden_state[:, 0, :]
        
        embedding = embedding.squeeze(0)
        
        # Cache the embedding
        if use_cache:
            self.embedding_cache[text] = embedding
        
        return embedding
    
    def encode_text_batch(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """
        Encode multiple texts in batches (much faster than sequential encoding)
        
        Args:
            texts: List of text strings to encode
            batch_size: Number of texts to encode in each batch
            
        Returns:
            Tensor of shape [len(texts), embedding_dim]
        """
        all_embeddings = []
        texts_to_encode = []
        text_indices = []
        
        # Check cache first
        for i, text in enumerate(texts):
            if text in self.embedding_cache:
                all_embeddings.append((i, self.embedding_cache[text]))
            else:
                texts_to_encode.append((i, text))
        
        # Batch encode remaining texts
        if texts_to_encode:
            for batch_start in range(0, len(texts_to_encode), batch_size):
                batch = texts_to_encode[batch_start:batch_start + batch_size]
                batch_texts = [item[1] for item in batch]
                batch_indices = [item[0] for item in batch]
                
                # Tokenize batch
                inputs = self.bert_tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    max_length=512,
                    truncation=True,
                    padding="max_length"
                ).to(self.device)
                
                # Encode batch
                with torch.no_grad():
                    outputs = self.bert_model(**inputs)
                    batch_embeddings = outputs.last_hidden_state[:, 0, :]  # [CLS] token
                
                # Cache and store
                for idx, text, emb in zip(batch_indices, batch_texts, batch_embeddings):
                    self.embedding_cache[text] = emb.cpu()  # Store on CPU
                    all_embeddings.append((idx, emb.cpu()))
        
        # Sort by original index and stack
        all_embeddings.sort(key=lambda x: x[0])
        embeddings_tensor = torch.stack([emb for _, emb in all_embeddings])
        
        return embeddings_tensor
    
    def extract_entities(self, text: str) -> List[str]:
        """
        Simple entity extraction (can be replaced with NER model)
        For now, extracts capitalized phrases and common named entities
        """
        # Simple heuristic: extract capitalized words/phrases
        words = text.split()
        entities = []
        current_entity = []
        
        for word in words:
            if word[0].isupper() and len(word) > 1:
                current_entity.append(word)
            else:
                if len(current_entity) > 0:
                    entities.append(" ".join(current_entity))
                    current_entity = []
        
        if len(current_entity) > 0:
            entities.append(" ".join(current_entity))
        
        return list(set(entities))
    
    def create_graph(
        self,
        paragraphs: List[Dict],
        supporting_facts: Optional[List[Tuple[str, int]]] = None
    ) -> nx.MultiDiGraph:
        """
        Create NetworkX graph from paragraphs
        
        Args:
            paragraphs: List of dicts with keys: 'text', 'title', 'paragraph_id'
            supporting_facts: List of (title, paragraph_id) tuples from HotpotQA
        """
        G = nx.MultiDiGraph()
        
        # Add nodes
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            G.add_node(node_id, **para)
        
        # Extract entities for each paragraph
        para_entities = {}
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            entities = self.extract_entities(para['text'])
            para_entities[node_id] = entities
            G.nodes[node_id]['entities'] = entities
        
        # Create edges
        node_list = list(G.nodes())
        
        # 1. Entity-based edges
        if True:  # Can be controlled by config
            for i, node_i in enumerate(node_list):
                entities_i = set(para_entities[node_i])
                for j, node_j in enumerate(node_list):
                    if i != j:
                        entities_j = set(para_entities[node_j])
                        overlap = entities_i.intersection(entities_j)
                        if len(overlap) > 0:
                            G.add_edge(node_i, node_j, edge_type='entity', weight=len(overlap))
        
        # 2. Semantic edges (based on embedding similarity)
        if True:  # Can be controlled by config
            embeddings = {}
            for para in paragraphs:
                node_id = f"{para['title']}_{para['paragraph_id']}"
                embeddings[node_id] = self.encode_text(para['text'])
            
            for i, node_i in enumerate(node_list):
                emb_i = embeddings[node_i]
                for j, node_j in enumerate(node_list):
                    if i != j:
                        emb_j = embeddings[node_j]
                        similarity = torch.cosine_similarity(emb_i.unsqueeze(0), emb_j.unsqueeze(0)).item()
                        if similarity > 0.7:  # Threshold
                            G.add_edge(node_i, node_j, edge_type='semantic', weight=similarity)
        
        # 3. Annotation edges (from supporting facts)
        if supporting_facts is not None:
            fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
            for node_i in fact_nodes:
                for node_j in fact_nodes:
                    if node_i != node_j and node_i in G and node_j in G:
                        G.add_edge(node_i, node_j, edge_type='annotation', weight=1.0)
        
        # 4. Hyperlink edges (if hyperlink info available in paragraphs)
        # This would require additional data structure
        
        return G
    
    def compute_adjacency_slices(self, G: nx.MultiDiGraph, max_hops: int = 3) -> Dict[int, np.ndarray]:
        """
        Compute k-hop adjacency matrices
        
        Returns:
            Dictionary mapping hop number to adjacency matrix
        """
        node_list = sorted(list(G.nodes()))
        n = len(node_list)
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        
        # Create base adjacency matrix
        A_base = np.zeros((n, n))
        for edge in G.edges(data=True):
            i = node_to_idx[edge[0]]
            j = node_to_idx[edge[1]]
            weight = edge[2].get('weight', 1.0)
            A_base[i, j] = weight
        
        # Compute k-hop matrices
        adjacency_slices = {0: A_base}
        A_power = A_base.copy()
        
        for hop in range(1, max_hops + 1):
            A_power = np.dot(A_power, A_base)
            # Normalize to prevent explosion
            A_power = np.clip(A_power, 0, 1)
            adjacency_slices[hop] = A_power
        
        return adjacency_slices, node_list
    
    def compute_structural_distances(self, G: nx.MultiDiGraph) -> np.ndarray:
        """Compute shortest path distances between all node pairs"""
        node_list = sorted(list(G.nodes()))
        n = len(node_list)
        
        # Convert to scipy sparse matrix for shortest path
        adj_matrix = nx.to_scipy_sparse_array(G, nodelist=node_list, format='csr')
        
        # Compute shortest paths
        dist_matrix = shortest_path(
            adj_matrix,
            method='auto',
            directed=True,
            return_predecessors=False
        )
        
        # Replace inf with large number
        dist_matrix = np.where(np.isinf(dist_matrix), n, dist_matrix)
        
        return dist_matrix
    
    def compute_pagerank(self, G: nx.MultiDiGraph, damping: float = 0.85) -> Dict[str, float]:
        """Compute PageRank scores for nodes"""
        pagerank = nx.pagerank(G, alpha=damping)
        return pagerank
    
    def encode_graph(
        self,
        paragraphs: List[Dict],
        supporting_facts: Optional[List[Tuple[str, int]]] = None,
        max_hops: int = 3
    ) -> Dict:
        """
        Main encoding function: Convert paragraphs to multi-component pattern
        
        Returns:
            Dictionary containing:
            - node_features: Tensor of shape [n_nodes, embedding_dim]
            - adjacency_slices: Dict of k-hop adjacency matrices
            - edge_type_encodings: Dict mapping edge types to matrices
            - structural_distances: Matrix of shortest path distances
            - pagerank_scores: Dict of PageRank values
            - node_list: List of node IDs
        """
        # Create graph
        G = self.create_graph(paragraphs, supporting_facts)
        
        # Encode node features (OPTIMIZED: batch processing)
        node_list = sorted(list(G.nodes()))
        node_texts = [G.nodes[node_id].get('text', '') for node_id in node_list]
        
        # Use batch encoding for speed (15-20x faster than sequential)
        node_features = self.encode_text_batch(node_texts, batch_size=32)
        node_features = node_features.to(self.device)  # Move to device
        
        # Compute adjacency slices
        adjacency_slices, node_list = self.compute_adjacency_slices(G, max_hops)
        
        # Compute edge type encodings
        edge_type_encodings = {}
        for edge_type in self.edge_types.keys():
            edge_type_encodings[edge_type] = np.zeros((len(node_list), len(node_list)))
        
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        for edge in G.edges(data=True):
            i = node_to_idx[edge[0]]
            j = node_to_idx[edge[1]]
            edge_type = edge[2].get('edge_type', 'entity')
            if edge_type in edge_type_encodings:
                weight = edge[2].get('weight', 1.0)
                edge_type_encodings[edge_type][i, j] = weight
        
        # Compute structural distances
        structural_distances = self.compute_structural_distances(G)
        
        # Compute PageRank
        pagerank_scores = self.compute_pagerank(G)
        pagerank_vector = np.array([pagerank_scores.get(node, 0.0) for node in node_list])
        
        # Store for Hopfield network
        self.node_features = node_features
        self.adjacency_slices = adjacency_slices
        self.edge_type_encodings = edge_type_encodings
        self.structural_distances = structural_distances
        self.pagerank_scores = pagerank_vector
        
        # Initialize Hopfield weight matrix
        self._initialize_hopfield_weights()
        
        return {
            'node_features': node_features,
            'adjacency_slices': adjacency_slices,
            'edge_type_encodings': edge_type_encodings,
            'structural_distances': structural_distances,
            'pagerank_scores': pagerank_vector,
            'node_list': node_list,
            'graph': G
        }
    
    def _initialize_hopfield_weights(self):
        """Initialize Hopfield network weight matrix from stored patterns"""
        if self.node_features is None:
            return
        
        n_nodes = self.node_features.shape[0]
        # Hebbian learning rule: W = (1/N) * sum(x_i * x_i^T)
        # For multiple patterns: W = (1/N) * sum_i (x_i * x_i^T - I)
        
        # Use adjacency and node features to construct weight matrix
        # W_ij = similarity(node_i, node_j) * adjacency_weight
        
        # Combine adjacency from different hops
        combined_adj = np.zeros((n_nodes, n_nodes))
        for hop, adj in self.adjacency_slices.items():
            combined_adj += adj * (0.5 ** hop)  # Decay with hop distance
        
        # Convert to tensor and combine with node feature similarity
        combined_adj_tensor = torch.from_numpy(combined_adj).float()
        node_sim = torch.mm(self.node_features, self.node_features.t())
        
        # Normalize
        node_sim = (node_sim + 1) / 2  # Scale to [0, 1]
        
        # Combine adjacency and similarity
        self.W = combined_adj_tensor * node_sim
        
        # Make symmetric and remove diagonal
        self.W = (self.W + self.W.t()) / 2
        self.W.fill_diagonal_(0)
    
    def store_pattern(self, pattern: torch.Tensor):
        """Store a pattern in the Hopfield network"""
        self.patterns.append(pattern)
        # Update weight matrix using Hebbian rule
        if self.W is None:
            n = pattern.shape[0]
            self.W = torch.zeros((n, n))
        
        # Hebbian update: W += (1/N) * (pattern @ pattern.T - I)
        n_patterns = len(self.patterns)
        update = (pattern.unsqueeze(0).t() @ pattern.unsqueeze(0)) / n_patterns
        self.W = self.W + update
        self.W.fill_diagonal_(0)  # Remove self-connections
    
    def compute_energy(self, state: torch.Tensor) -> float:
        """
        Compute Hopfield energy: E(x) = -0.5 * x^T W x - b^T x
        """
        if self.W is None:
            return 0.0
        
        # Ensure state is 2D
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        # Energy = -0.5 * sum_i sum_j W_ij * x_i * x_j
        energy = -0.5 * torch.sum(state @ self.W @ state.t())
        return energy.item()
    
    def get_node_embeddings(self) -> torch.Tensor:
        """Get node embeddings"""
        return self.node_features


