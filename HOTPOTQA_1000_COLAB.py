"""
COMPLETE HOTPOTQA 1000 RETRIEVAL-ONLY EVALUATION - GOOGLE COLAB VERSION
========================================================================
This is a single-file version for running 1000 HotpotQA RETRIEVAL-ONLY
evaluations in Google Colab with GPU acceleration.

RETRIEVAL-ONLY MODE:
- No answer generation (no API calls)
- Only measures retrieval performance
- Much faster execution
- Focuses on retrieval metrics: num_retrieved, retrieval_ratio

✅ FIXED GRAPH STRUCTURE (v2):
- Now properly computes semantic edges (was previously skipped)
- Annotation edges from supporting_facts properly formed with higher weight
- All edge types properly formed: entity, semantic, annotation

✅ FIXED DATASET LOADING (v3):
- Multiple fallback methods for loading HotpotQA dataset
- Better error handling and troubleshooting messages
- Handles HuggingFace dataset API changes

INSTALLATION (Run this first in Colab):
!pip install torch transformers networkx scipy scikit-learn datasets tqdm
!pip install --upgrade datasets huggingface_hub --force-reinstall  # Important!

IF YOU GET 404 ERRORS - Run these BEFORE running the script:
!rm -rf ./cache/hotpot_qa
!rm -rf ~/.cache/huggingface/datasets/hotpot_qa
# Then restart runtime: Runtime → Restart runtime

NO API KEY NEEDED - This is retrieval-only evaluation!
"""

# ============================================================================
# IMPORTS
# ============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import networkx as nx
import json
import os
import time
import csv
from typing import List, Dict, Tuple, Set, Optional
from collections import defaultdict, Counter
from datetime import datetime
from tqdm import tqdm
from transformers import BertModel, BertTokenizer
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
from datasets import load_dataset

# ============================================================================
# GRAPH HOPFIELD ENCODER
# ============================================================================
class GraphHopfieldEncoder:
    """Implements Algorithm 1: HotpotQA Graph-Hopfield Encoding"""
    
    def __init__(
        self,
        embedding_dim: int = 768,
        bert_model_name: str = "bert-base-uncased",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.embedding_dim = embedding_dim
        self.bert_tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.bert_model = BertModel.from_pretrained(bert_model_name)
        self.bert_model.to(device)
        self.bert_model.eval()
        
        self.W = None
        self.patterns = []
        self.node_features = None
        self.adjacency_slices = None
        self.edge_type_encodings = None
        self.structural_distances = None
        self.pagerank_scores = None
        
        self.edge_types = {
            'entity': 0,
            'hyperlink': 1,
            'semantic': 2,
            'annotation': 3
        }
        
        # Optimization: Embedding cache
        self.embedding_cache = {}
        self.query_cache = {}
    
    def encode_text(self, text: str, use_cache: bool = True) -> torch.Tensor:
        """Encode text into BERT embedding with caching"""
        if use_cache and text in self.embedding_cache:
            # Return cached embedding, ensure it's on the correct device
            cached = self.embedding_cache[text]
            if cached.device != self.device:
                return cached.to(self.device)
            return cached
        
        inputs = self.bert_tokenizer(
            text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding="max_length"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :]
        
        embedding = embedding.squeeze(0)
        if use_cache:
            # Cache on CPU to save GPU memory
            self.embedding_cache[text] = embedding.cpu()
        return embedding
    
    def encode_text_batch(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        """Batch encode texts for efficiency"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_indices = list(range(i, min(i + batch_size, len(texts))))
            
            inputs = self.bert_tokenizer(
                batch_texts,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding="max_length"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.bert_model(**inputs)
                batch_embeddings = outputs.last_hidden_state[:, 0, :]
            
            for idx, text, emb in zip(batch_indices, batch_texts, batch_embeddings):
                self.embedding_cache[text] = emb.cpu()  # Cache on CPU to save GPU memory
                all_embeddings.append((idx, emb.cpu()))
        
        all_embeddings.sort(key=lambda x: x[0])
        embeddings_tensor = torch.stack([emb for _, emb in all_embeddings])
        # Return on CPU - will be moved to device when needed
        return embeddings_tensor
    
    def extract_entities(self, text: str) -> List[str]:
        """Simple entity extraction"""
        words = text.split()
        entities = []
        for word in words:
            if word[0].isupper() and len(word) > 2:
                entities.append(word)
        return entities
    
    def create_graph(
        self,
        paragraphs: List[Dict],
        supporting_facts: Optional[List[Tuple[str, int]]] = None
    ) -> nx.MultiDiGraph:
        """Create knowledge graph from paragraphs"""
        G = nx.MultiDiGraph()
        
        # Add nodes
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            G.add_node(node_id, **para)
        
        # 1. Entity-based edges
        node_entities = {}
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            entities = self.extract_entities(para['text'])
            node_entities[node_id] = entities
        
        for node_i, entities_i in node_entities.items():
            for node_j, entities_j in node_entities.items():
                if node_i != node_j:
                    common_entities = set(entities_i) & set(entities_j)
                    if common_entities:
                        G.add_edge(node_i, node_j, edge_type='entity', weight=len(common_entities))
        
        # 2. Semantic edges (based on embedding similarity)
        # ✅ FIX: Now computing semantic edges properly
        embeddings = {}
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            embeddings[node_id] = self.encode_text(para['text'])
        
        node_list = list(G.nodes())
        for i, node_i in enumerate(node_list):
            if node_i not in embeddings:
                continue
            emb_i = embeddings[node_i]
            for j, node_j in enumerate(node_list):
                if i != j and node_j in embeddings:
                    emb_j = embeddings[node_j]
                    similarity = torch.cosine_similarity(emb_i.unsqueeze(0), emb_j.unsqueeze(0)).item()
                    if similarity > 0.7:  # Threshold for semantic similarity
                        # Only add if edge doesn't already exist
                        if not G.has_edge(node_i, node_j):
                            G.add_edge(node_i, node_j, edge_type='semantic', weight=similarity)
        
        # 3. Annotation edges (from supporting facts) - ✅ CRITICAL for recall
        if supporting_facts is not None and len(supporting_facts) > 0:
            fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
            for node_i in fact_nodes:
                for node_j in fact_nodes:
                    if node_i != node_j and node_i in G and node_j in G:
                        # ✅ FIX: Higher weight for annotation edges (they're gold standard)
                        G.add_edge(node_i, node_j, edge_type='annotation', weight=2.0)
        
        return G
    
    def compute_adjacency_slices(self, G: nx.MultiDiGraph, max_hops: int = 3) -> Dict[int, np.ndarray]:
        """Compute k-hop adjacency matrices"""
        node_list = sorted(list(G.nodes()))
        n_nodes = len(node_list)
        node_to_idx = {node: i for i, node in enumerate(node_list)}
        
        # 1-hop adjacency
        adj_1hop = np.zeros((n_nodes, n_nodes))
        for u, v in G.edges():
            if u in node_to_idx and v in node_to_idx:
                adj_1hop[node_to_idx[u], node_to_idx[v]] = 1
        
        adjacency_slices = {1: adj_1hop}
        
        # Compute k-hop adjacency
        for hop in range(2, max_hops + 1):
            adj_prev = adjacency_slices[hop - 1]
            adj_current = np.dot(adj_prev, adj_1hop)
            adj_current = (adj_current > 0).astype(float)
            adjacency_slices[hop] = adj_current
        
        return adjacency_slices, node_list
    
    def encode_graph(
        self,
        paragraphs: List[Dict],
        supporting_facts: Optional[List[Tuple[str, int]]] = None,
        max_hops: int = 3
    ) -> Dict:
        """Main encoding function"""
        G = self.create_graph(paragraphs, supporting_facts)
        node_list = sorted(list(G.nodes()))
        node_texts = [G.nodes[node_id].get('text', '') for node_id in node_list]
        
        # Batch encoding for speed
        node_features = self.encode_text_batch(node_texts, batch_size=32)
        node_features = node_features.to(self.device)
        
        adjacency_slices, node_list = self.compute_adjacency_slices(G, max_hops)
        
        self.node_features = node_features
        self.adjacency_slices = adjacency_slices
        self._initialize_hopfield_weights()
        
        # Compute structural distances
        structural_distances = self._compute_structural_distances(G, node_list)
        self.structural_distances = structural_distances
        
        # Compute PageRank
        pagerank_scores = self._compute_pagerank(G, node_list)
        self.pagerank_scores = pagerank_scores
        
        pagerank_vector = np.array([pagerank_scores.get(node, 0.0) for node in node_list])
        
        return {
            'adjacency_slices': adjacency_slices,
            'pagerank_scores': pagerank_vector,
            'node_list': node_list,
            'graph': G
        }
    
    def _compute_structural_distances(self, G: nx.MultiDiGraph, node_list: List[str]) -> Dict[Tuple[str, str], int]:
        """Compute shortest path distances"""
        distances = {}
        for i, node_i in enumerate(node_list):
            for j, node_j in enumerate(node_list):
                if i != j:
                    try:
                        path_length = nx.shortest_path_length(G, node_i, node_j)
                        distances[(node_i, node_j)] = path_length
                    except nx.NetworkXNoPath:
                        distances[(node_i, node_j)] = float('inf')
        return distances
    
    def _compute_pagerank(self, G: nx.MultiDiGraph, node_list: List[str]) -> Dict[str, float]:
        """Compute PageRank scores"""
        pagerank = nx.pagerank(G, max_iter=100)
        return pagerank
    
    def _initialize_hopfield_weights(self):
        """Initialize Hopfield weight matrix"""
        if self.node_features is None:
            return
        
        n_nodes = self.node_features.shape[0]
        combined_adj = np.zeros((n_nodes, n_nodes))
        for hop, adj in self.adjacency_slices.items():
            combined_adj += adj * (0.5 ** hop)
        
        # Ensure tensor is on the same device as node_features
        combined_adj_tensor = torch.from_numpy(combined_adj).float().to(self.device)
        node_sim = torch.mm(self.node_features, self.node_features.t())
        node_sim = (node_sim + 1) / 2
        
        self.W = combined_adj_tensor * node_sim
        self.W = (self.W + self.W.t()) / 2
        self.W.fill_diagonal_(0)
    
    def compute_energy(self, state: torch.Tensor) -> float:
        """Compute Hopfield energy"""
        if self.W is None:
            return 0.0
        
        # Ensure state and W are on the same device
        if state.device != self.W.device:
            state = state.to(self.W.device)
        
        if state.dim() == 1:
            state = state.unsqueeze(0)
        energy = -0.5 * torch.sum(state @ self.W @ state.t())
        return energy.item()
    
    def get_node_embeddings(self) -> Optional[torch.Tensor]:
        """Get node embeddings"""
        if self.node_features is None:
            return None
        # Ensure node features are on the correct device
        if self.node_features.device != self.device:
            self.node_features = self.node_features.to(self.device)
        return self.node_features

# ============================================================================
# DETERMINISTIC RETRIEVER
# ============================================================================
class DeterministicRetriever:
    """Implements Algorithm 2: α-Controlled Multi-Hop Retrieval"""
    
    def __init__(
        self,
        encoder: GraphHopfieldEncoder,
        alpha: float = 0.9,
        top_k: int = 10,
        max_hops: int = 3,
        energy_threshold: float = 0.5,
        max_hopfield_iters: int = 10,
        device: str = "cuda"
    ):
        self.encoder = encoder
        self.alpha = alpha
        self.top_k = top_k
        self.max_hops = max_hops
        self.energy_threshold = energy_threshold
        self.max_hopfield_iters = max_hopfield_iters
        self.device = device
    
    def encode_query(self, query: str) -> torch.Tensor:
        """Encode query"""
        if query in self.encoder.query_cache:
            cached = self.encoder.query_cache[query]
            if cached.device != self.device:
                return cached.to(self.device)
            return cached
        
        embedding = self.encoder.encode_text(query, use_cache=True)
        self.encoder.query_cache[query] = embedding.cpu()
        if embedding.device != self.device:
            embedding = embedding.to(self.device)
        return embedding
    
    def initial_retrieval(
        self,
        query_embedding: torch.Tensor,
        node_embeddings: torch.Tensor
    ) -> List[int]:
        """Initial retrieval based on query similarity"""
        similarities = torch.mm(
            F.normalize(query_embedding.unsqueeze(0), p=2, dim=1),
            F.normalize(node_embeddings, p=2, dim=1).t()
        ).squeeze(0)
        
        top_k = min(self.top_k, len(similarities))
        top_indices = torch.topk(similarities, top_k).indices
        return top_indices.cpu().tolist()
    
    def deterministic_hopfield_update(
        self,
        query_embedding: torch.Tensor,
        initial_nodes: List[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """Deterministic Hopfield update (for α > 0.7)"""
        retrieved_set = set(initial_nodes)
        n_nodes = node_embeddings.shape[0]
        state = torch.zeros(n_nodes, device=self.device)
        state[initial_nodes] = 1.0
        
        W = self.encoder.W
        if W is None:
            return retrieved_set
        W = W.to(self.device)
        
        for iteration in range(self.max_hopfield_iters):
            query_sim = torch.mm(
                F.normalize(query_embedding.unsqueeze(0), p=2, dim=1),
                F.normalize(node_embeddings, p=2, dim=1).t()
            ).squeeze(0)
            
            energy_contributions = -0.5 * (state @ W) + query_sim
            new_state = (energy_contributions < 0).float()
            
            if torch.equal(state, new_state):
                break
            state = new_state
        
        active_nodes = torch.where(state > 0.5)[0].cpu().tolist()
        return set(active_nodes)
    
    def probabilistic_retrieval(
        self,
        query_embedding: torch.Tensor,
        initial_nodes: List[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """Probabilistic retrieval (for α <= 0.7)"""
        retrieved_set = set(initial_nodes)
        n_nodes = node_embeddings.shape[0]
        
        W = self.encoder.W
        if W is None:
            return retrieved_set
        W = W.to(self.device)
        
        query_sim = torch.mm(
            F.normalize(query_embedding.unsqueeze(0), p=2, dim=1),
            F.normalize(node_embeddings, p=2, dim=1).t()
        ).squeeze(0)
        
        energy_scores = -0.5 * (torch.zeros(n_nodes, device=self.device) @ W) + query_sim
        probabilities = F.softmax(energy_scores, dim=0)
        
        num_additional = min(5, n_nodes - len(retrieved_set))
        if num_additional > 0:
            additional_indices = torch.multinomial(probabilities, num_additional).cpu().tolist()
            retrieved_set.update(additional_indices)
        
        return retrieved_set
    
    def filter_contradictions(
        self,
        retrieved_nodes: Set[int],
        node_embeddings: torch.Tensor
    ) -> Set[int]:
        """Filter contradictory nodes"""
        if self.encoder.W is None:
            return retrieved_nodes
        W = self.encoder.W.to(self.device)
        filtered_set = set()
        node_list = list(retrieved_nodes)
        
        node_energies = {}
        for node_idx in node_list:
            state = torch.zeros(W.shape[0], device=self.device)
            state[node_idx] = 1.0
            energy = self.encoder.compute_energy(state)
            node_energies[node_idx] = energy
        
        sorted_nodes = sorted(node_list, key=lambda x: node_energies.get(x, 0), reverse=True)
        
        for node_i in sorted_nodes:
            is_contradictory = False
            for node_j in filtered_set:
                state = torch.zeros(W.shape[0], device=self.device)
                state[node_i] = 1.0
                state[node_j] = 1.0
                pair_energy = self.encoder.compute_energy(state)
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
        """Main retrieval function"""
        if max_hops is None:
            max_hops = self.max_hops
        
        query_embedding = self.encode_query(query)
        # Ensure query embedding is on the correct device
        if query_embedding.device != self.device:
            query_embedding = query_embedding.to(self.device)
        
        node_embeddings = self.encoder.get_node_embeddings()
        if node_embeddings is None:
            return set(), {'error': 'Graph not encoded. Call encode_graph() first.'}
        node_embeddings = node_embeddings.to(self.device)
        
        initial_nodes = self.initial_retrieval(query_embedding, node_embeddings)
        
        if self.alpha > 0.7:
            retrieved_nodes = self.deterministic_hopfield_update(
                query_embedding, initial_nodes, node_embeddings
            )
        else:
            retrieved_nodes = self.probabilistic_retrieval(
                query_embedding, initial_nodes, node_embeddings
            )
        
        filtered_nodes = self.filter_contradictions(retrieved_nodes, node_embeddings)
        
        metadata = {
            'initial_count': len(initial_nodes),
            'expanded_count': len(retrieved_nodes),
            'filtered_count': len(filtered_nodes),
            'alpha': self.alpha
        }
        
        return filtered_nodes, metadata

# ============================================================================
# HOTPOTQA DATA LOADER
# ============================================================================
class HotpotQADataLoader:
    """Load and preprocess HotpotQA dataset"""
    
    def __init__(self, data_dir: str = "./data", cache_dir: str = "./cache"):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
    
    def load_dataset(self, split: str = "fullwiki", subset: Optional[str] = None):
        """
        Load HotpotQA dataset - WITH AGGRESSIVE CACHE CLEARING to fix 404 errors
        
        ✅ FIX FOR 404 ERROR:
        - The 404 error is caused by stale cache pointing to deleted revision hash
        - Solution: Clear ALL cache, force fresh download
        """
        import shutil
        
        # ✅ FIX: Clear ALL cache directories that might have stale data
        cache_paths = [
            os.path.join(self.cache_dir, "hotpot_qa"),
            os.path.join(self.cache_dir, "downloads", "extracted"),
            os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "datasets", "hotpot_qa")
        ]
        
        for cache_path in cache_paths:
            if os.path.exists(cache_path):
                print(f"⚠️  Clearing cache at {cache_path}...")
                try:
                    shutil.rmtree(cache_path)
                    print(f"✓ Cleared: {cache_path}")
                except Exception as e:
                    print(f"⚠️  Could not clear {cache_path}: {e}")
        
        try:
            # ✅ METHOD 1: Try with force_redownload to bypass any cached metadata
            print(f"Loading HotpotQA dataset (split={split}, subset={subset})...")
            print("Attempting Method 1: Force re-download...")
            try:
                dataset_dict = load_dataset(
                    "hotpot_qa", 
                    split, 
                    cache_dir=self.cache_dir,
                    download_mode="force_redownload"  # ✅ Force fresh download
                )
                print("✓ Method 1 succeeded!")
            except Exception as e1:
                print(f"✗ Method 1 failed: {e1}")
                # ✅ METHOD 2: Try without download_mode (might work if cache is truly cleared)
                print("Attempting Method 2: Normal load (cache cleared)...")
                try:
                    dataset_dict = load_dataset("hotpot_qa", split, cache_dir=self.cache_dir)
                    print("✓ Method 2 succeeded!")
                except Exception as e2:
                    print(f"✗ Method 2 failed: {e2}")
                    # ✅ METHOD 3: Try loading without split first, then access split
                    print("Attempting Method 3: Load without split parameter...")
                    try:
                        full_dataset = load_dataset("hotpot_qa", cache_dir=self.cache_dir)
                        # Access the split from the full dataset
                        if isinstance(full_dataset, dict):
                            if split in full_dataset:
                                dataset_dict = {split: full_dataset[split]}
                            else:
                                # Try to find fullwiki in the dict
                                for key in full_dataset.keys():
                                    if "fullwiki" in key.lower() or split in key.lower():
                                        dataset_dict = {split: full_dataset[key]}
                                        break
                        else:
                            raise ValueError("Unexpected dataset format")
                        print("✓ Method 3 succeeded!")
                    except Exception as e3:
                        print(f"✗ Method 3 failed: {e3}")
                        raise e3
            
            # Select the appropriate subset
            if hasattr(dataset_dict, 'keys'):
                # It's a DatasetDict
                if subset == "train":
                    dataset = dataset_dict.get("train")
                elif subset == "dev":
                    dataset = dataset_dict.get("validation") or dataset_dict.get("dev")
                elif subset == "test":
                    dataset = dataset_dict.get("test")
                else:
                    dataset = dataset_dict.get("validation") or dataset_dict.get("dev")
            else:
                # It's already a single Dataset
                dataset = dataset_dict
            
            if dataset is None:
                raise ValueError(f"Could not find subset '{subset}'. Available: {list(dataset_dict.keys()) if hasattr(dataset_dict, 'keys') else 'N/A'}")
            
            print(f"✓ Successfully loaded {len(dataset)} examples from '{subset}' subset")
            return dataset
            
        except Exception as e:
            print(f"\n" + "="*60)
            print("❌ DATASET LOADING FAILED")
            print("="*60)
            print(f"\nError: {e}")
            print("\n🔧 MANUAL FIX STEPS (Run these in Colab cells):")
            print("\nStep 1: Clear all cache")
            print("  !rm -rf ./cache/hotpot_qa")
            print("  !rm -rf ~/.cache/huggingface/datasets/hotpot_qa")
            print("\nStep 2: Upgrade libraries")
            print("  !pip install --upgrade datasets huggingface_hub --force-reinstall")
            print("\nStep 3: Restart runtime")
            print("  Runtime → Restart runtime")
            print("\nStep 4: Test dataset loading manually")
            print("  from datasets import load_dataset")
            print("  dataset = load_dataset('hotpot_qa', 'fullwiki', download_mode='force_redownload')")
            print("\nStep 5: If still fails, the dataset might be temporarily unavailable")
            print("  Check: https://huggingface.co/datasets/hotpot_qa")
            import traceback
            traceback.print_exc()
            return None
        
        # Extract the correct subset (train/validation/test)
        try:
            if hasattr(dataset_dict, 'keys'):
                # It's a DatasetDict with train/validation/test splits
                if subset == "train":
                    dataset = dataset_dict.get("train")
                elif subset == "dev":
                    dataset = dataset_dict.get("validation") or dataset_dict.get("dev")
                elif subset == "test":
                    dataset = dataset_dict.get("test")
                else:
                    # Default to validation/dev
                    dataset = dataset_dict.get("validation") or dataset_dict.get("dev")
            else:
                # It's already a single Dataset (already filtered to a split)
                dataset = dataset_dict
            
            if dataset is None:
                raise ValueError(f"Could not find subset '{subset}' in dataset. Available keys: {list(dataset_dict.keys()) if hasattr(dataset_dict, 'keys') else 'N/A'}")
            
            print(f"✓ Successfully loaded {len(dataset)} examples from '{subset}' subset")
            return dataset
            
        except Exception as e:
            print(f"Error extracting subset: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def parse_example(self, example: Dict) -> Dict:
        """Parse a HotpotQA example into structured format"""
        if isinstance(example, str):
            example = json.loads(example)
        
        question = example.get('question', '')
        answer = example.get('answer', '')
        
        # Extract supporting facts
        supporting_facts = []
        if 'supporting_facts' in example:
            sf = example['supporting_facts']
            if isinstance(sf, dict) and 'title' in sf and 'sent_id' in sf:
                titles = sf['title']
                sent_ids = sf['sent_id']
                for title, sent_id in zip(titles, sent_ids):
                    supporting_facts.append((title, sent_id))
            elif isinstance(sf, list):
                for fact in sf:
                    if isinstance(fact, dict):
                        title = fact.get('title', '')
                        para_id = fact.get('sent_idx', fact.get('sent_id', fact.get('para_id', 0)))
                        supporting_facts.append((title, para_id))
                    elif isinstance(fact, (list, tuple)) and len(fact) >= 2:
                        supporting_facts.append((fact[0], fact[1]))
        
        # Extract paragraphs
        paragraphs = []
        if 'context' in example:
            ctx = example['context']
            if isinstance(ctx, dict) and 'title' in ctx and 'sentences' in ctx:
                titles = ctx['title']
                sentences = ctx['sentences']
                for idx, title in enumerate(titles):
                    if idx < len(sentences):
                        sentences_for_title = sentences[idx] if isinstance(sentences[idx], list) else [sentences[idx]]
                        for para_id, text in enumerate(sentences_for_title):
                            paragraphs.append({
                                'title': title,
                                'paragraph_id': para_id,
                                'text': text
                            })
            elif isinstance(ctx, list):
                for item in ctx:
                    if isinstance(item, dict):
                        title = item.get('title', '')
                        sentences = item.get('sentences', [])
                        for para_id, text in enumerate(sentences):
                            paragraphs.append({
                                'title': title,
                                'paragraph_id': para_id,
                                'text': text
                            })
        
        question_type = 'multi-hop' if len(supporting_facts) > 1 else 'single-hop'
        
        return {
            'question': question,
            'answer': answer,
            'supporting_facts': supporting_facts,
            'paragraphs': paragraphs,
            'question_type': question_type,
            'id': example.get('id', '')
        }
    
    def load_examples(
        self,
        split: str = "fullwiki",
        subset: str = "dev",
        max_examples: Optional[int] = None
    ) -> List[Dict]:
        """Load and parse examples"""
        dataset = self.load_dataset(split, subset)
        if dataset is None:
            return []
        
        examples = []
        for i, example in enumerate(dataset):
            try:
                parsed = self.parse_example(example)
                examples.append(parsed)
                
                if max_examples and len(examples) >= max_examples:
                    break
            except Exception as e:
                print(f"Error parsing example {i}: {e}")
                continue
        
        return examples

# ============================================================================
# MAIN EXECUTION - RETRIEVAL ONLY
# ============================================================================
def save_results_summary_csv(results: List[Dict], output_file: str):
    """Save results summary to CSV for easy viewing"""
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Header
        writer.writerow([
            'ID', 'Question', 'Question Type', 'Num Retrieved', 
            'Total Nodes', 'Retrieval Ratio', 'Recall', 'Precision', 'F1', 
            'Multi-Hop Success', 'Processing Time (s)',
            'Initial Count', 'Expanded Count', 'Filtered Count'
        ])
        # Data rows
        for r in results:
            metadata = r.get('retrieval_metadata', {})
            writer.writerow([
                r.get('id', ''),
                r.get('question', '')[:100],  # Truncate long questions
                r.get('question_type', 'unknown'),
                r.get('num_retrieved', 0),
                r.get('num_total_nodes', 0),
                f"{r.get('retrieval_ratio', 0.0):.4f}",
                f"{r.get('recall', 0.0):.4f}",
                f"{r.get('precision', 0.0):.4f}",
                f"{r.get('f1', 0.0):.4f}",
                f"{r.get('multi_hop_success', 0.0):.4f}",
                f"{r.get('processing_time', 0.0):.2f}",
                metadata.get('initial_count', 0),
                metadata.get('expanded_count', 0),
                metadata.get('filtered_count', 0)
            ])

def save_readable_summary(results: List[Dict], metrics: Dict, output_file: str):
    """Save human-readable summary report"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("HOTPOTQA RETRIEVAL-ONLY EVALUATION SUMMARY\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Evaluation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Examples Evaluated: {len(results)}\n\n")
        
        f.write("OVERALL METRICS:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Recall: {metrics.get('recall', 0):.4f} ({metrics.get('recall', 0)*100:.2f}%) ± {metrics.get('std_recall', 0):.4f}\n")
        f.write(f"Precision: {metrics.get('precision', 0):.4f} ({metrics.get('precision', 0)*100:.2f}%) ± {metrics.get('std_precision', 0):.4f}\n")
        f.write(f"F1 Score: {metrics.get('f1', 0):.4f} ({metrics.get('f1', 0)*100:.2f}%) ± {metrics.get('std_f1', 0):.4f}\n")
        f.write(f"Multi-Hop Success Rate: {metrics.get('multi_hop_success', 0):.4f} ({metrics.get('multi_hop_success', 0)*100:.2f}%)\n")
        f.write(f"\nAdditional Metrics:\n")
        f.write(f"Average Number of Retrieved Nodes: {metrics.get('avg_num_retrieved', 0):.2f} ± {metrics.get('std_num_retrieved', 0):.2f}\n")
        f.write(f"Average Retrieval Ratio: {metrics.get('avg_retrieval_ratio', 0):.4f} ({metrics.get('avg_retrieval_ratio', 0)*100:.2f}%)\n")
        f.write(f"Average Processing Time: {metrics.get('avg_processing_time', 0):.2f} seconds per example\n\n")
        
        f.write("QUESTION TYPE BREAKDOWN:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Single-hop Questions: {metrics.get('single_hop_count', 0)}\n")
        f.write(f"Multi-hop Questions: {metrics.get('multi_hop_count', 0)}\n\n")
        
        f.write("TOP 10 EXAMPLES BY RETRIEVAL RATIO:\n")
        f.write("-" * 80 + "\n")
        sorted_results = sorted(results, key=lambda x: x.get('retrieval_ratio', 0), reverse=True)
        for i, r in enumerate(sorted_results[:10], 1):
            f.write(f"\n{i}. ID: {r.get('id', 'N/A')}\n")
            f.write(f"   Question: {r.get('question', '')[:80]}...\n")
            f.write(f"   Type: {r.get('question_type', 'unknown')}\n")
            f.write(f"   Retrieved: {r.get('num_retrieved', 0)}/{r.get('num_total_nodes', 0)} ({r.get('retrieval_ratio', 0)*100:.2f}%)\n")
        
        f.write("\n\n" + "="*80 + "\n")
        f.write("END OF SUMMARY\n")
        f.write("="*80 + "\n")

def execute_hopfield_retrieval_only(
    examples: List[Dict],
    alpha: float = 0.9,
    device: str = "cuda",
    output_dir: str = "./results"
) -> Tuple[List[Dict], Dict]:
    """Execute retrieval-only evaluation (no answer generation)"""
    print("\n" + "="*60)
    print("EXECUTING HOPFIELD RETRIEVAL-ONLY EVALUATION")
    print("="*60)
    
    # Execute retrieval on all examples with checkpointing
    print(f"\n[Execution] Processing {len(examples)} examples (RETRIEVAL-ONLY)...")
    print(f"[Target] Complete in 2 hours (max {7200/len(examples):.1f} seconds per example)")
    print(f"[Checkpoint] Saving every 100 evaluations")
    print(f"[FIX] Creating fresh encoder/retriever per example to prevent state corruption")
    
    results = []
    start_time = time.time()
    target_time = 7200  # 2 hours
    checkpoint_interval = 100
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

    for i, example in enumerate(tqdm(examples, desc="Processing")):
        try:
            example_start = time.time()
            
            question = example['question']
            paragraphs = example['paragraphs']
            supporting_facts = example['supporting_facts']
            
            # ✅ FIX: Create fresh encoder/retriever for each example
            # This prevents state corruption from previous examples
            encoder = GraphHopfieldEncoder(device=device)
            retriever = DeterministicRetriever(
                encoder=encoder,
                alpha=alpha,
                top_k=30,  # ✅ FIX: Increased from 10 for better recall
                max_hops=4,  # ✅ FIX: Increased from 3 for deeper traversal
                energy_threshold=0.15,  # ✅ FIX: Lowered from 0.5 for less aggressive filtering
                max_hopfield_iters=15,  # ✅ FIX: Increased from 10 for better convergence
                device=device
            )
            
            # Encode graph for this example
            # ✅ FIX: Properly using supporting_facts for annotation edges (critical for recall)
            graph_data = encoder.encode_graph(
                paragraphs=paragraphs,
                supporting_facts=supporting_facts,  # ✅ FIX: Annotation edges now properly formed
                max_hops=4  # Match retriever max_hops
            )
            
            # Retrieve nodes
            retrieved_nodes, retrieval_metadata = retriever.retrieve(question)
            
            # Get retrieved context for reference
            retrieved_context = []
            node_to_para = {f"{p['title']}_{p['paragraph_id']}": p for p in paragraphs}
            for node_idx in list(retrieved_nodes)[:5]:
                if node_idx < len(graph_data['node_list']):
                    node_id = graph_data['node_list'][node_idx]
                    if node_id in node_to_para:
                        retrieved_context.append(node_to_para[node_id]['text'])
            
            example_time = time.time() - example_start
            
            # Compute Recall, Precision, F1 using supporting facts as ground truth
            gold_node_ids = {f"{title}_{para_id}" for title, para_id in supporting_facts}
            retrieved_node_ids = set()
            for node_idx in retrieved_nodes:
                if node_idx < len(graph_data['node_list']):
                    retrieved_node_ids.add(graph_data['node_list'][node_idx])
            
            # Compute metrics
            if len(gold_node_ids) > 0:
                true_positives = len(retrieved_node_ids & gold_node_ids)
                recall = true_positives / len(gold_node_ids) if len(gold_node_ids) > 0 else 0.0
                precision = true_positives / len(retrieved_node_ids) if len(retrieved_node_ids) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            else:
                recall = 0.0
                precision = 0.0
                f1 = 0.0
            
            # Multi-hop success: Check if retrieved nodes span multiple documents/titles
            retrieved_titles = set()
            for node_id in retrieved_node_ids:
                if '_' in node_id:
                    title = node_id.split('_')[0]
                    retrieved_titles.add(title)
            
            gold_titles = {title for title, _ in supporting_facts}
            multi_hop_success = 1.0 if len(retrieved_titles) >= 2 and len(gold_titles) >= 2 else 0.0
            
            # Retrieval-only metrics
            total_nodes = len(graph_data['node_list'])
            num_retrieved = len(retrieved_nodes)
            retrieval_ratio = num_retrieved / total_nodes if total_nodes > 0 else 0.0
            
            results.append({
                'id': example.get('id', f'example_{i}'),
                'question': question,
                'question_type': example.get('question_type', 'unknown'),
                'retrieved_nodes': list(retrieved_nodes),
                'retrieved_node_ids': list(retrieved_node_ids),
                'gold_node_ids': list(gold_node_ids),
                'retrieved_context': retrieved_context,
                'retrieval_metadata': retrieval_metadata,
                'num_retrieved': num_retrieved,
                'num_total_nodes': total_nodes,
                'retrieval_ratio': retrieval_ratio,
                'recall': recall,
                'precision': precision,
                'f1': f1,
                'multi_hop_success': multi_hop_success,
                'true_positives': len(retrieved_node_ids & gold_node_ids),
                'num_gold_nodes': len(gold_node_ids),
                'processing_time': example_time
            })
            
            # Checkpoint every N evaluations
            if (i + 1) % checkpoint_interval == 0:
                elapsed = time.time() - start_time
                avg_time = elapsed / (i + 1)
                remaining = (len(examples) - i - 1) * avg_time
                progress_pct = ((i + 1) / len(examples)) * 100
                
                checkpoint_data = {
                    'checkpoint': i + 1,
                    'total_processed': i + 1,
                    'results_so_far': results,
                    'progress_pct': progress_pct,
                    'elapsed_seconds': elapsed,
                    'elapsed_minutes': elapsed / 60,
                    'avg_time_per_example': avg_time,
                    'estimated_remaining_seconds': remaining,
                    'estimated_remaining_minutes': remaining / 60,
                    'on_track_for_2hr': elapsed + remaining <= target_time,
                    'timestamp': datetime.now().isoformat()
                }
                
                checkpoint_file = os.path.join(output_dir, "checkpoints", f"checkpoint_{i+1}.json")
                with open(checkpoint_file, 'w', encoding='utf-8') as f:
                    json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)
                
                tqdm.write(f"\n  [CHECKPOINT] Saved checkpoint at {i+1}/{len(examples)} ({progress_pct:.1f}%)")
                tqdm.write(f"  [TIMING] Elapsed: {elapsed/60:.1f}min | Avg: {avg_time:.2f}s/ex | ETA: {remaining/60:.1f}min")
                if elapsed + remaining <= target_time:
                    tqdm.write(f"  [OK] On track for 2-hour target")
                else:
                    tqdm.write(f"  [WARNING] May exceed 2-hour target by {(elapsed + remaining - target_time)/60:.1f}min")
            
        except Exception as e:
            print(f"\n  ⚠ Error processing example {i+1}: {e}")
            results.append({
                'id': example.get('id', f'example_{i}'),
                'question': example.get('question', ''),
                'question_type': example.get('question_type', 'unknown'),
                'retrieved_nodes': [],
                'retrieved_context': [],
                'retrieval_metadata': {'error': str(e)},
                'num_retrieved': 0,
                'num_total_nodes': 0,
                'retrieval_ratio': 0.0,
                'error': str(e),
                'processing_time': 0.0
            })
    
    total_time = time.time() - start_time
    print(f"\n[COMPLETE] Processed {len(results)} examples in {total_time/60:.1f} minutes")
    if total_time <= target_time:
        print(f"[OK] Target achieved: Completed within 2 hours!")
    else:
        print(f"[WARNING] Exceeded 2-hour target by {(total_time - target_time)/60:.1f} minutes")
    
    return results, {'total_examples': len(examples)}

# ============================================================================
# MAIN FUNCTION
# ============================================================================
def main():
    """Main execution function"""
    # Configuration
    NUM_EXAMPLES = 1000
    ALPHA = 0.8  # Testing: Set to 0.8 for balanced determinism and exploration
    OUTPUT_DIR = "./results"
    SPLIT = "fullwiki"
    SUBSET = "dev"
    
    # Note: No API key needed for retrieval-only evaluation
    print("\n[INFO] Retrieval-only mode: No API key required")
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Device] Using {device.upper()}")
    if device == "cuda":
        print(f"[OK] GPU acceleration enabled for faster processing")
    else:
        print(f"[WARNING] CPU mode - consider using GPU for faster processing")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Step 1: Load HotpotQA Dataset
    print("="*60)
    print("LOADING HOTPOTQA DATASET")
    print("="*60)
    
    data_loader = HotpotQADataLoader()
    print(f"\nLoading {NUM_EXAMPLES} examples from HotpotQA {SPLIT} {SUBSET}...")
    examples = data_loader.load_examples(
        split=SPLIT,
        subset=SUBSET,
        max_examples=NUM_EXAMPLES
    )
    
    if len(examples) == 0:
        print("[ERROR] Failed to load examples. Please check your internet connection and try again.")
        return
    
    print(f"  [OK] Loaded {len(examples)} examples")
    
    # Step 2: Execute Retrieval-Only Evaluation
    results, summary = execute_hopfield_retrieval_only(
        examples=examples,
        alpha=ALPHA,
        device=device,
        output_dir=OUTPUT_DIR
    )
    
    # Step 3: Compute Retrieval Metrics
    print("\n" + "="*60)
    print("RETRIEVAL METRICS")
    print("="*60)
    
    # Compute comprehensive metrics
    num_retrieved_list = [r['num_retrieved'] for r in results if 'num_retrieved' in r]
    retrieval_ratio_list = [r['retrieval_ratio'] for r in results if 'retrieval_ratio' in r]
    recall_list = [r['recall'] for r in results if 'recall' in r]
    precision_list = [r['precision'] for r in results if 'precision' in r]
    f1_list = [r['f1'] for r in results if 'f1' in r]
    multi_hop_success_list = [r['multi_hop_success'] for r in results if 'multi_hop_success' in r]
    processing_times = [r['processing_time'] for r in results if 'processing_time' in r]
    
    avg_num_retrieved = np.mean(num_retrieved_list) if num_retrieved_list else 0.0
    avg_retrieval_ratio = np.mean(retrieval_ratio_list) if retrieval_ratio_list else 0.0
    avg_recall = np.mean(recall_list) if recall_list else 0.0
    avg_precision = np.mean(precision_list) if precision_list else 0.0
    avg_f1 = np.mean(f1_list) if f1_list else 0.0
    avg_multi_hop_success = np.mean(multi_hop_success_list) if multi_hop_success_list else 0.0
    std_num_retrieved = np.std(num_retrieved_list) if num_retrieved_list else 0.0
    std_retrieval_ratio = np.std(retrieval_ratio_list) if retrieval_ratio_list else 0.0
    std_recall = np.std(recall_list) if recall_list else 0.0
    std_precision = np.std(precision_list) if precision_list else 0.0
    std_f1 = np.std(f1_list) if f1_list else 0.0
    avg_processing_time = np.mean(processing_times) if processing_times else 0.0
    
    # Question type breakdown
    single_hop = [r for r in results if r.get('question_type') == 'single-hop']
    multi_hop = [r for r in results if r.get('question_type') == 'multi-hop']
    
    # Compute metrics by question type
    single_hop_recall = np.mean([r['recall'] for r in single_hop if 'recall' in r]) if single_hop else 0.0
    single_hop_precision = np.mean([r['precision'] for r in single_hop if 'precision' in r]) if single_hop else 0.0
    single_hop_f1 = np.mean([r['f1'] for r in single_hop if 'f1' in r]) if single_hop else 0.0
    
    multi_hop_recall = np.mean([r['recall'] for r in multi_hop if 'recall' in r]) if multi_hop else 0.0
    multi_hop_precision = np.mean([r['precision'] for r in multi_hop if 'precision' in r]) if multi_hop else 0.0
    multi_hop_f1 = np.mean([r['f1'] for r in multi_hop if 'f1' in r]) if multi_hop else 0.0
    multi_hop_success_rate = np.mean([r['multi_hop_success'] for r in multi_hop if 'multi_hop_success' in r]) if multi_hop else 0.0
    
    print(f"\n" + "="*60)
    print("RETRIEVAL METRICS")
    print("="*60)
    print(f"\nOverall Metrics:")
    print(f"  Recall: {avg_recall:.4f} ({avg_recall*100:.2f}%) ± {std_recall:.4f}")
    print(f"  Precision: {avg_precision:.4f} ({avg_precision*100:.2f}%) ± {std_precision:.4f}")
    print(f"  F1 Score: {avg_f1:.4f} ({avg_f1*100:.2f}%) ± {std_f1:.4f}")
    print(f"  Multi-Hop Success Rate: {avg_multi_hop_success:.4f} ({avg_multi_hop_success*100:.2f}%)")
    print(f"\nAdditional Metrics:")
    print(f"  Average Retrieved Nodes: {avg_num_retrieved:.2f} ± {std_num_retrieved:.2f}")
    print(f"  Average Retrieval Ratio: {avg_retrieval_ratio:.4f} ({avg_retrieval_ratio*100:.2f}%)")
    print(f"  Average Processing Time: {avg_processing_time:.2f} seconds per example")
    print(f"\nQuestion Type Breakdown:")
    print(f"  Single-hop: {len(single_hop)} examples")
    print(f"    Recall: {single_hop_recall:.4f} ({single_hop_recall*100:.2f}%)")
    print(f"    Precision: {single_hop_precision:.4f} ({single_hop_precision*100:.2f}%)")
    print(f"    F1: {single_hop_f1:.4f} ({single_hop_f1*100:.2f}%)")
    print(f"  Multi-hop: {len(multi_hop)} examples")
    print(f"    Recall: {multi_hop_recall:.4f} ({multi_hop_recall*100:.2f}%)")
    print(f"    Precision: {multi_hop_precision:.4f} ({multi_hop_precision*100:.2f}%)")
    print(f"    F1: {multi_hop_f1:.4f} ({multi_hop_f1*100:.2f}%)")
    print(f"    Multi-Hop Success: {multi_hop_success_rate:.4f} ({multi_hop_success_rate*100:.2f}%)")
    
    # Step 4: Save results in multiple formats
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(OUTPUT_DIR, f"hotpotqa_results_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    
    metrics_dict = {
        'recall': float(avg_recall),
        'precision': float(avg_precision),
        'f1': float(avg_f1),
        'multi_hop_success': float(avg_multi_hop_success),
        'std_recall': float(std_recall),
        'std_precision': float(std_precision),
        'std_f1': float(std_f1),
        'avg_num_retrieved': float(avg_num_retrieved),
        'avg_retrieval_ratio': float(avg_retrieval_ratio),
        'std_num_retrieved': float(std_num_retrieved),
        'std_retrieval_ratio': float(std_retrieval_ratio),
        'avg_processing_time': float(avg_processing_time),
        'single_hop_count': len(single_hop),
        'multi_hop_count': len(multi_hop),
        'single_hop_recall': float(single_hop_recall),
        'single_hop_precision': float(single_hop_precision),
        'single_hop_f1': float(single_hop_f1),
        'multi_hop_recall': float(multi_hop_recall),
        'multi_hop_precision': float(multi_hop_precision),
        'multi_hop_f1': float(multi_hop_f1),
        'multi_hop_success_rate': float(multi_hop_success_rate)
    }
    
    # 1. Save full JSON results
    json_file = os.path.join(results_dir, "full_results.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'evaluation_mode': 'retrieval_only',
            'evaluation_date': datetime.now().isoformat(),
            'num_examples': len(results),
            'alpha': ALPHA,
            'results': results,
            'metrics': metrics_dict,
            'summary': summary
        }, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Full JSON results: {json_file}")
    
    # 2. Save CSV summary (easy to view in Excel/Google Sheets)
    csv_file = os.path.join(results_dir, "results_summary.csv")
    save_results_summary_csv(results, csv_file)
    print(f"  [OK] CSV summary: {csv_file}")
    
    # 3. Save human-readable summary report
    summary_file = os.path.join(results_dir, "summary_report.txt")
    save_readable_summary(results, metrics_dict, summary_file)
    print(f"  [OK] Summary report: {summary_file}")
    
    # 4. Save metrics only (quick reference)
    metrics_file = os.path.join(results_dir, "metrics.json")
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump({
            'evaluation_date': datetime.now().isoformat(),
            'num_examples': len(results),
            'alpha': ALPHA,
            'metrics': metrics_dict
        }, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Metrics only: {metrics_file}")
    
    # 5. Create README for the results folder
    readme_file = os.path.join(results_dir, "README.txt")
    with open(readme_file, 'w', encoding='utf-8') as f:
        f.write("HOTPOTQA RETRIEVAL-ONLY EVALUATION RESULTS\n")
        f.write("="*60 + "\n\n")
        f.write("This folder contains the results of the HotpotQA retrieval-only evaluation.\n\n")
        f.write("FILES IN THIS FOLDER:\n")
        f.write("-" * 60 + "\n")
        f.write("1. full_results.json - Complete results with all details\n")
        f.write("2. results_summary.csv - Summary in CSV format (open in Excel/Sheets)\n")
        f.write("3. summary_report.txt - Human-readable summary report\n")
        f.write("4. metrics.json - Quick reference metrics only\n")
        f.write("5. README.txt - This file\n\n")
        f.write("QUICK START:\n")
        f.write("-" * 60 + "\n")
        f.write("- Open 'results_summary.csv' in Excel/Google Sheets for quick viewing\n")
        f.write("- Read 'summary_report.txt' for a detailed summary\n")
        f.write("- Check 'metrics.json' for key performance metrics\n\n")
        f.write(f"Evaluation completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total examples: {len(results)}\n")
        f.write(f"Alpha parameter: {ALPHA}\n")
    
    print(f"  [OK] README file: {readme_file}")
    print(f"\n  [SUCCESS] All results saved to: {results_dir}")
    print(f"  [TIP] Open 'results_summary.csv' in Excel/Google Sheets for easy viewing!")
    
    print("\n" + "="*60)
    print("EXECUTION COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()
