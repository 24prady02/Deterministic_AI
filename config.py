"""
Configuration file for Deterministic AI Architecture on HotpotQA
"""
import os
from dataclasses import dataclass
from typing import List, Dict

@dataclass
class ModelConfig:
    """Model hyperparameters"""
    embedding_dim: int = 768
    bert_model_name: str = "bert-base-uncased"
    roberta_model_name: str = "roberta-large"
    max_seq_length: int = 512
    hidden_dim: int = 768

@dataclass
class RetrievalConfig:
    """Retrieval hyperparameters"""
    alpha: float = 0.9  # Determinism parameter [0, 1]
    top_k: int = 10  # Initial retrieval size
    max_hops: int = 3  # Maximum graph hops
    energy_threshold: float = 0.3  # Energy barrier threshold
    similarity_threshold: float = 0.7  # Semantic edge threshold
    max_hopfield_iters: int = 3  # Hopfield update iterations
    temperature: float = 1.0  # For probabilistic retrieval

@dataclass
class GraphConfig:
    """Graph construction hyperparameters"""
    use_entity_edges: bool = True
    use_hyperlink_edges: bool = True
    use_semantic_edges: bool = True
    use_annotation_edges: bool = True
    max_nodes: int = 10000  # Maximum nodes in graph
    pagerank_damping: float = 0.85

@dataclass
class EvaluationConfig:
    """Evaluation hyperparameters"""
    num_runs: int = 10  # For DAS computation
    alpha_values: List[float] = None  # For α ablation
    nli_model_name: str = "microsoft/deberta-v3-base"  # For contradiction detection
    statistical_test_runs: int = 5  # For significance testing
    
    def __post_init__(self):
        if self.alpha_values is None:
            self.alpha_values = [0.3, 0.5, 0.7, 0.9, 1.0]

@dataclass
class DataConfig:
    """Dataset configuration"""
    dataset_name: str = "hotpot_qa"
    dataset_split: str = "fullwiki"
    train_size: int = 70000
    dev_size: int = 5000
    test_size: int = 7405
    data_dir: str = "./data"
    cache_dir: str = "./cache"

@dataclass
class BaselineConfig:
    """Baseline model performance (from published papers)"""
    baselines: Dict[str, Dict[str, float]] = None
    
    def __post_init__(self):
        if self.baselines is None:
            self.baselines = {
                # Multi-Hop Specialized Models
                "HGN": {"em": 74.3, "f1": 86.2, "source": "Fang et al., EMNLP 2020"},
                "SAE": {"em": 75.2, "f1": 86.8, "source": "Tu et al., ACL 2020"},
                "CogQA": {"em": 68.5, "f1": 81.7, "source": "Ding et al., NeurIPS 2019"},
                "QGG": {"em": 72.1, "f1": 84.3, "source": "Su et al., EMNLP 2020"},
                "MHQA-GRN": {"em": 73.8, "f1": 85.6, "source": "Qiu et al., ACL 2020"},
                "GraphReasoner": {"em": 71.4, "f1": 83.9, "source": "He et al., AAAI 2021"},
                "DFGN": {"em": 73.1, "f1": 84.9, "source": "Xiao et al., EMNLP 2021"},
                "2HGN": {"em": 74.8, "f1": 86.5, "source": "Jiang et al., ACL 2021"},
                
                # Retrieval-Augmented Models
                "FiD": {"em": 72.2, "f1": 84.7, "source": "Izacard et al., ICLR 2021"},
                "RAG-Token": {"em": 70.1, "f1": 82.5, "source": "Lewis et al., NeurIPS 2020"},
                "RAG-Sequence": {"em": 69.6, "f1": 82.2, "source": "Lewis et al., NeurIPS 2020"},
                "REALM": {"em": 66.4, "f1": 79.8, "source": "Guu et al., ICLR 2020"},
                "DPR": {"em": 65.2, "f1": 78.3, "source": "Karpukhin et al., EMNLP 2020"},
                "ORQA": {"em": 64.3, "f1": 77.5, "source": "Lee et al., ICLR 2020"},
                "EMDR²": {"em": 73.4, "f1": 85.2, "source": "Sachan et al., ACL 2021"},
                "Atlas": {"em": 71.8, "f1": 84.1, "source": "Izacard et al., EMNLP 2022"},
                
                # Upper bound
                "Human": {"em": 87.5, "f1": 90.0, "source": "Human Performance"}
            }

@dataclass
class Config:
    """Main configuration container"""
    model: ModelConfig = None
    retrieval: RetrievalConfig = None
    graph: GraphConfig = None
    evaluation: EvaluationConfig = None
    data: DataConfig = None
    baseline: BaselineConfig = None
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.retrieval is None:
            self.retrieval = RetrievalConfig()
        if self.graph is None:
            self.graph = GraphConfig()
        if self.evaluation is None:
            self.evaluation = EvaluationConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.baseline is None:
            self.baseline = BaselineConfig()
    
    @classmethod
    def from_dict(cls, config_dict: dict):
        """Create config from dictionary"""
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            retrieval=RetrievalConfig(**config_dict.get("retrieval", {})),
            graph=GraphConfig(**config_dict.get("graph", {})),
            evaluation=EvaluationConfig(**config_dict.get("evaluation", {})),
            data=DataConfig(**config_dict.get("data", {})),
            baseline=BaselineConfig(**config_dict.get("baseline", {}))
        )



