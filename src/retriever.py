"""
Algorithm 2: α-Controlled Multi-Hop Retrieval
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Set, Optional
from .graph_encoder import GraphHopfieldEncoder


class DeterministicRetriever:
    """
    Implements Algorithm 2: α-Controlled Multi-Hop Retrieval
    
    Uses Hopfield energy dynamics to retrieve relevant nodes from the graph,
    with α parameter controlling the balance between deterministic and probabilistic retrieval.
    """
    
    def __init__(
        self,
        encoder: GraphHopfieldEncoder,
        alpha: float = 0.9,
        top_k: int = 10,
        max_hops: int = 3,
        energy_threshold: float = 0.3,
        max_hopfield_iters: int = 3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.encoder = encoder
        self.alpha = alpha  # Determinism parameter [0, 1]
        self.top_k = top_k
        self.max_hops = max_hops
        self.energy_threshold = energy_threshold
        self.max_hopfield_iters = max_hopfield_iters
        self.device = device
    
    def encode_query(self, query: str) -> torch.Tensor:
        """Encode query using BERT with caching"""
        # Check cache first
        if query in self.encoder.query_cache:
            return self.encoder.query_cache[query]
        
        embedding = self.encoder.encode_text(query, use_cache=True)
        self.encoder.query_cache[query] = embedding
        return embedding
    
    def initial_retrieval(
        self,
        query_embedding: torch.Tensor,
        node_embeddings: torch.Tensor
    ) -> List[int]:
        """
        Step 1: Initial retrieval based on cosine similarity (α=0 behavior)
        
        Returns:
            List of top-k node indices
        """
        # Compute cosine similarity
        query_norm = F.normalize(query_embedding.unsqueeze(0), p=2, dim=1)
        node_norm = F.normalize(node_embeddings, p=2, dim=1)
        
        similarities = torch.mm(query_norm, node_norm.t()).squeeze(0)
        
        # Get top-k
        _, top_indices = torch.topk(similarities, k=min(self.top_k, len(similarities)))
        
        return top_indices.cpu().tolist()
    
    def deterministic_hopfield_update(
        self,
        query_embedding: torch.Tensor,
        initial_nodes: List[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """
        Deterministic Hopfield update (for α > 0.7)
        
        Uses energy minimization to expand retrieval set
        """
        retrieved_set = set(initial_nodes)
        n_nodes = node_embeddings.shape[0]
        
        # Initialize state vector (1 for retrieved nodes, 0 otherwise)
        state = torch.zeros(n_nodes, device=self.device)
        state[initial_nodes] = 1.0
        
        # Get weight matrix
        W = self.encoder.W
        if W is None:
            return retrieved_set
        
        W = W.to(self.device)
        
        # Hopfield update iterations
        for iteration in range(self.max_hopfield_iters):
            # Compute energy gradient for each node
            # Energy contribution: E_i = -sum_j W_ij * x_j - query_sim_i
            query_sim = torch.mm(
                F.normalize(query_embedding.unsqueeze(0), p=2, dim=1),
                F.normalize(node_embeddings, p=2, dim=1).t()
            ).squeeze(0)
            
            # Energy for each node
            energy_contributions = -(W @ state) - self.alpha * query_sim
            
            # Deterministic update: activate nodes with negative energy
            new_state = (energy_contributions < 0).float()
            
            # Combine with existing state (union)
            state = torch.clamp(state + new_state, 0, 1)
            
            # Update retrieved set
            active_nodes = torch.where(state > 0.5)[0].cpu().tolist()
            retrieved_set.update(active_nodes)
        
        return retrieved_set
    
    def probabilistic_retrieval(
        self,
        query_embedding: torch.Tensor,
        initial_nodes: List[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """
        Probabilistic retrieval using softmax over energy (for α <= 0.7)
        """
        retrieved_set = set(initial_nodes)
        n_nodes = node_embeddings.shape[0]
        
        # Get weight matrix
        W = self.encoder.W
        if W is None:
            return retrieved_set
        
        W = W.to(self.device)
        
        # Compute query similarity
        query_sim = torch.mm(
            F.normalize(query_embedding.unsqueeze(0), p=2, dim=1),
            F.normalize(node_embeddings, p=2, dim=1).t()
        ).squeeze(0)
        
        # Compute energy for all nodes
        state = torch.zeros(n_nodes, device=self.device)
        state[initial_nodes] = 1.0
        
        # Energy: E_i = -sum_j W_ij * x_j - query_sim_i
        energy_contributions = -(W @ state) - (1 - self.alpha) * query_sim
        
        # Convert energy to probabilities (lower energy = higher probability)
        # Use temperature = 1/alpha for softmax
        temperature = max(1.0 / self.alpha, 0.1) if self.alpha > 0 else 1.0
        probabilities = F.softmax(-energy_contributions / temperature, dim=0)
        
        # Sample additional nodes
        num_additional = min(self.top_k, n_nodes - len(retrieved_set))
        if num_additional > 0:
            # Set already retrieved nodes to 0 probability
            probabilities[list(retrieved_set)] = 0.0
            probabilities = probabilities / probabilities.sum()
            
            # Sample
            additional_indices = torch.multinomial(probabilities, num_additional).cpu().tolist()
            retrieved_set.update(additional_indices)
        
        return retrieved_set
    
    def contradiction_filtering(
        self,
        retrieved_nodes: Set[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """
        Step 4: Filter contradictory nodes using energy barriers
        
        For each node pair, if energy barrier is too high, mark as contradictory
        """
        if self.encoder.W is None:
            return retrieved_nodes
        
        W = self.encoder.W.to(self.device)
        filtered_set = set()
        node_list = list(retrieved_nodes)
        
        # Check pairs for contradictions
        node_energies = {}
        for node_idx in node_list:
            # Compute energy of this node in context
            state = torch.zeros(W.shape[0], device=self.device)
            state[node_idx] = 1.0
            energy = self.encoder.compute_energy(state)
            node_energies[node_idx] = energy
        
        # Sort by energy (higher energy = more consistent)
        sorted_nodes = sorted(node_list, key=lambda x: node_energies.get(x, 0), reverse=True)
        
        # Add nodes, checking for contradictions
        for node_i in sorted_nodes:
            is_contradictory = False
            
            for node_j in filtered_set:
                # Check energy barrier between nodes
                state = torch.zeros(W.shape[0], device=self.device)
                state[node_i] = 1.0
                state[node_j] = 1.0
                
                pair_energy = self.encoder.compute_energy(state)
                
                # If energy barrier is too high, they contradict
                if pair_energy > self.energy_threshold:
                    is_contradictory = True
                    break
            
            if not is_contradictory:
                filtered_set.add(node_i)
        
        return filtered_set
    
    def retrieve(
        self,
        query: str,
        max_hops: Optional[int] = None
    ) -> Tuple[Set[int], Dict]:
        """
        Main retrieval function
        
        Args:
            query: Query string
            max_hops: Maximum number of hops (overrides config)
        
        Returns:
            Tuple of (retrieved_node_indices, metadata_dict)
        """
        if max_hops is None:
            max_hops = self.max_hops
        
        # Step 1: Encode query
        query_embedding = self.encode_query(query)
        node_embeddings = self.encoder.get_node_embeddings()
        if node_embeddings is None:
            # Graph not encoded yet, return empty result
            return set(), {'error': 'Graph not encoded. Call encode_graph() first.'}
        node_embeddings = node_embeddings.to(self.device)
        
        # Step 2: Initial retrieval (α=0 behavior)
        initial_nodes = self.initial_retrieval(query_embedding, node_embeddings)
        
        # Step 3: Deterministic expansion (α-controlled)
        if self.alpha > 0.7:
            retrieved_nodes = self.deterministic_hopfield_update(
                query_embedding, initial_nodes, node_embeddings
            )
        else:
            retrieved_nodes = self.probabilistic_retrieval(
                query_embedding, initial_nodes, node_embeddings
            )
        
        # Step 4: Contradiction filtering
        filtered_nodes = self.contradiction_filtering(retrieved_nodes, node_embeddings)
        
        # Metadata
        metadata = {
            'initial_count': len(initial_nodes),
            'expanded_count': len(retrieved_nodes),
            'filtered_count': len(filtered_nodes),
            'alpha': self.alpha
        }
        
        return filtered_nodes, metadata
    
    def multi_hop_expansion(
        self,
        query: str,
        initial_nodes: List[int]
    ) -> Set[int]:
        """
        Multi-hop expansion using graph structure
        """
        retrieved_set = set(initial_nodes)
        
        if self.encoder.adjacency_slices is None:
            return retrieved_set
        
        # Expand using adjacency slices
        current_set = set(initial_nodes)
        
        for hop in range(1, self.max_hops + 1):
            if hop not in self.encoder.adjacency_slices:
                break
            
            adj = self.encoder.adjacency_slices[hop]
            next_set = set()
            
            for node_idx in current_set:
                # Get neighbors at this hop
                neighbors = np.where(adj[node_idx] > 0)[0]
                next_set.update(neighbors.tolist())
            
            retrieved_set.update(next_set)
            current_set = next_set
        
        return retrieved_set



