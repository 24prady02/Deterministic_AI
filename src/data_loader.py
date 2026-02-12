"""
HotpotQA Dataset Loader and Preprocessing
"""
import json
import os
from typing import List, Dict, Tuple, Optional
from datasets import load_dataset
import networkx as nx
import numpy as np


class HotpotQADataLoader:
    """Load and preprocess HotpotQA dataset"""
    
    def __init__(self, data_dir: str = "./data", cache_dir: str = "./cache"):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
    
    def load_dataset(self, split: str = "fullwiki", subset: Optional[str] = None):
        """
        Load HotpotQA dataset
        
        Args:
            split: "fullwiki" or "distractor"
            subset: "train", "dev", or "test"
        """
        try:
            # Load the full dataset (returns train/validation/test splits)
            dataset_dict = load_dataset("hotpot_qa", split, cache_dir=self.cache_dir)
            
            # Select the appropriate split
            if subset == "train":
                dataset = dataset_dict["train"]
            elif subset == "dev":
                dataset = dataset_dict["validation"]
            elif subset == "test":
                dataset = dataset_dict["test"]
            else:
                # Default to validation if subset not specified
                dataset = dataset_dict["validation"]
            
            return dataset
        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Please install datasets library: pip install datasets")
            import traceback
            traceback.print_exc()
            return None
    
    def parse_example(self, example: Dict) -> Dict:
        """
        Parse a HotpotQA example into structured format
        
        Returns:
            Dictionary with:
            - question: str
            - answer: str
            - supporting_facts: List[Tuple[title, para_id]]
            - paragraphs: List[Dict with 'title', 'paragraph_id', 'text']
            - question_type: 'single-hop' or 'multi-hop'
        """
        # Handle both dict and string formats
        if isinstance(example, str):
            import json
            example = json.loads(example)
        
        question = example.get('question', '')
        answer = example.get('answer', '')
        
        # Extract supporting facts
        supporting_facts = []
        if 'supporting_facts' in example:
            sf = example['supporting_facts']
            # HotpotQA format: supporting_facts is a dict with 'title' (list) and 'sent_id' (list)
            if isinstance(sf, dict) and 'title' in sf and 'sent_id' in sf:
                titles = sf['title']
                sent_ids = sf['sent_id']
                for title, sent_id in zip(titles, sent_ids):
                    supporting_facts.append((title, sent_id))
            # Alternative format: list of dicts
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
            # HotpotQA format: context is a dict with 'title' (list) and 'sentences' (list)
            if isinstance(ctx, dict) and 'title' in ctx and 'sentences' in ctx:
                titles = ctx['title']
                sentences = ctx['sentences']
                # Match titles with sentences by index
                for idx, title in enumerate(titles):
                    if idx < len(sentences):
                        sentences_for_title = sentences[idx] if isinstance(sentences[idx], list) else [sentences[idx]]
                        for para_id, text in enumerate(sentences_for_title):
                            paragraphs.append({
                                'title': title,
                                'paragraph_id': para_id,
                                'text': text
                            })
            # Alternative format: list of dicts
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
        
        # Determine question type (simplified: multi-hop if >1 supporting fact)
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
        """
        Load and parse examples
        
        Args:
            split: Dataset split
            subset: "train", "dev", or "test"
            max_examples: Maximum number of examples to load (for testing)
        
        Returns:
            List of parsed examples
        """
        dataset = self.load_dataset(split, subset)
        if dataset is None:
            return []
        
        examples = []
        for i, example in enumerate(dataset):
            try:
                # Debug: print first example structure
                if i == 0:
                    print(f"Debug: First example keys: {example.keys() if isinstance(example, dict) else type(example)}")
                    if isinstance(example, dict) and 'supporting_facts' in example:
                        print(f"Debug: Supporting facts type: {type(example['supporting_facts'])}, first item: {example['supporting_facts'][0] if example['supporting_facts'] else 'empty'}")
                
                parsed = self.parse_example(example)
                examples.append(parsed)
                
                if max_examples and len(examples) >= max_examples:
                    break
            except Exception as e:
                print(f"Error parsing example {i}: {e}")
                print(f"Example type: {type(example)}")
                if isinstance(example, dict):
                    print(f"Example keys: {example.keys()}")
                import traceback
                traceback.print_exc()
                # Skip this example and continue
                continue
        
        return examples
    
    def save_examples(self, examples: List[Dict], filepath: str):
        """Save examples to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(examples, f, indent=2)
    
    def load_examples_from_file(self, filepath: str) -> List[Dict]:
        """Load examples from JSON file"""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def create_graph_from_example(self, example: Dict) -> nx.MultiDiGraph:
        """
        Create NetworkX graph from a single example
        
        This is a helper function that can be used for visualization
        """
        G = nx.MultiDiGraph()
        
        paragraphs = example['paragraphs']
        supporting_facts = example['supporting_facts']
        
        # Add nodes
        for para in paragraphs:
            node_id = f"{para['title']}_{para['paragraph_id']}"
            G.add_node(node_id, **para)
        
        # Add edges based on supporting facts
        fact_nodes = {f"{title}_{para_id}" for title, para_id in supporting_facts}
        for node_i in fact_nodes:
            for node_j in fact_nodes:
                if node_i != node_j and node_i in G and node_j in G:
                    G.add_edge(node_i, node_j, edge_type='annotation', weight=1.0)
        
        return G
    
    def get_statistics(self, examples: List[Dict]) -> Dict:
        """Get dataset statistics"""
        total_examples = len(examples)
        multi_hop_count = sum(1 for ex in examples if ex['question_type'] == 'multi-hop')
        single_hop_count = total_examples - multi_hop_count
        
        avg_paragraphs = np.mean([len(ex['paragraphs']) for ex in examples])
        avg_supporting_facts = np.mean([len(ex['supporting_facts']) for ex in examples])
        
        return {
            'total_examples': total_examples,
            'multi_hop_count': multi_hop_count,
            'single_hop_count': single_hop_count,
            'avg_paragraphs_per_example': avg_paragraphs,
            'avg_supporting_facts': avg_supporting_facts
        }

