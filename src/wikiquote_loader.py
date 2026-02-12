"""
WikiQuote Dataset Loader for RAG Comparison Testing
"""
import json
import os
from typing import List, Dict, Optional
from datasets import load_dataset
import requests
from tqdm import tqdm


class WikiQuoteLoader:
    """Load WikiQuote dataset for RAG testing"""
    
    def __init__(self, data_dir: str = "./data", cache_dir: str = "./cache"):
        self.data_dir = data_dir
        self.cache_dir = cache_dir
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)
    
    def load_wikiquote_dataset(self, max_quotes: Optional[int] = None) -> List[Dict]:
        """
        Load WikiQuote dataset
        
        Returns:
            List of dicts with 'quote', 'author', 'title' (source), 'text' (context)
        """
        try:
            # Try loading from HuggingFace datasets
            dataset = load_dataset("wikiquote", cache_dir=self.cache_dir)
            
            examples = []
            for split in ['train', 'validation']:
                if split in dataset:
                    for example in dataset[split]:
                        examples.append({
                            'quote': example.get('quote', ''),
                            'author': example.get('author', ''),
                            'title': example.get('title', ''),
                            'text': example.get('quote', '')  # Use quote as context
                        })
                        
                        if max_quotes and len(examples) >= max_quotes:
                            break
                    
                    if max_quotes and len(examples) >= max_quotes:
                        break
            
            return examples[:max_quotes] if max_quotes else examples
        
        except Exception as e:
            print(f"Could not load from HuggingFace: {e}")
            print("Creating synthetic WikiQuote-like dataset...")
            return self._create_synthetic_dataset(max_quotes or 1000)
    
    def _create_synthetic_dataset(self, num_examples: int = 1000) -> List[Dict]:
        """Create synthetic WikiQuote-like dataset for testing"""
        quotes_data = [
            {
                'quote': 'The only way to do great work is to love what you do.',
                'author': 'Steve Jobs',
                'title': 'Steve Jobs Biography',
                'text': 'Steve Jobs, co-founder of Apple Inc., once said: "The only way to do great work is to love what you do." This philosophy guided his approach to innovation and design.'
            },
            {
                'quote': 'Innovation distinguishes between a leader and a follower.',
                'author': 'Steve Jobs',
                'title': 'Apple Innovation',
                'text': 'Steve Jobs emphasized that innovation distinguishes between a leader and a follower. This principle was central to Apple\'s product development strategy.'
            },
            {
                'quote': 'The future belongs to those who believe in the beauty of their dreams.',
                'author': 'Eleanor Roosevelt',
                'title': 'Eleanor Roosevelt Quotes',
                'text': 'Eleanor Roosevelt, former First Lady, believed that the future belongs to those who believe in the beauty of their dreams. She was a strong advocate for human rights.'
            },
            {
                'quote': 'It is during our darkest moments that we must focus to see the light.',
                'author': 'Aristotle',
                'title': 'Aristotle Philosophy',
                'text': 'Aristotle, the ancient Greek philosopher, taught that it is during our darkest moments that we must focus to see the light. This reflects his views on resilience and wisdom.'
            },
            {
                'quote': 'The only impossible journey is the one you never begin.',
                'author': 'Tony Robbins',
                'title': 'Motivational Quotes',
                'text': 'Tony Robbins, motivational speaker, states that the only impossible journey is the one you never begin. This emphasizes the importance of taking action.'
            }
        ]
        
        # Expand with variations
        examples = []
        for i in range(num_examples):
            base = quotes_data[i % len(quotes_data)]
            examples.append({
                'quote': base['quote'],
                'author': base['author'],
                'title': base['title'],
                'text': base['text'],
                'id': f"wikiquote_{i}"
            })
        
        return examples
    
    def create_qa_pairs(self, quotes: List[Dict]) -> List[Dict]:
        """
        Create question-answer pairs from WikiQuote data
        
        Generates questions like:
        - "Who said [quote]?"
        - "What did [author] say about [topic]?"
        """
        qa_pairs = []
        
        for quote_data in quotes:
            quote = quote_data['quote']
            author = quote_data['author']
            title = quote_data.get('title', '')
            text = quote_data.get('text', quote)
            
            # Question type 1: Who said this quote?
            qa_pairs.append({
                'question': f'Who said "{quote}"?',
                'answer': author,
                'context': [text],
                'quote': quote,
                'type': 'author_identification'
            })
            
            # Question type 2: What did [author] say?
            if author:
                qa_pairs.append({
                    'question': f'What did {author} say?',
                    'answer': quote,
                    'context': [text],
                    'author': author,
                    'type': 'quote_retrieval'
                })
            
            # Question type 3: What is a quote about [topic]?
            # Extract key words from quote
            words = quote.split()
            if len(words) > 3:
                topic = words[2]  # Simple heuristic
                qa_pairs.append({
                    'question': f'What is a quote about {topic}?',
                    'answer': quote,
                    'context': [text],
                    'topic': topic,
                    'type': 'topic_based'
                })
        
        return qa_pairs
    
    def prepare_rag_documents(self, quotes: List[Dict]) -> List[str]:
        """
        Prepare documents for RAG indexing
        
        Returns:
            List of document strings (contexts)
        """
        documents = []
        for quote_data in quotes:
            # Combine quote, author, and context
            doc = f"{quote_data.get('text', '')} Author: {quote_data.get('author', 'Unknown')}. Source: {quote_data.get('title', 'Unknown')}."
            documents.append(doc)
        
        return documents
    
    def save_dataset(self, data: List[Dict], filepath: str):
        """Save dataset to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def load_dataset_from_file(self, filepath: str) -> List[Dict]:
        """Load dataset from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

