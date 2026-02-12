"""
API-based Answer Generation
Supports OpenAI, Anthropic, and other LLM APIs
"""
import os
import openai
from typing import List, Dict, Optional
import time


class APIGenerator:
    """Generate answers using API (OpenAI, Anthropic, etc.)"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_type: str = "openai",  # "openai" or "anthropic"
        model_name: str = "gpt-3.5-turbo",
        device: str = "cuda" if __import__('torch').cuda.is_available() else "cpu"
    ):
        self.api_type = api_type
        self.model_name = model_name
        self.device = device
        
        # Set API key
        if api_key:
            self.api_key = api_key
        else:
            self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
        
        if api_type == "openai":
            if self.api_key:
                openai.api_key = self.api_key
            else:
                print("Warning: No OpenAI API key found. Set OPENAI_API_KEY environment variable.")
        elif api_type == "anthropic":
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else None
            except ImportError:
                print("Warning: anthropic package not installed. Install with: pip install anthropic")
                self.client = None
    
    def generate(
        self,
        query: str,
        context: List[str],
        max_tokens: int = 200,
        temperature: float = 0.7
    ) -> str:
        """
        Generate answer using API
        
        Args:
            query: Question
            context: List of retrieved context documents
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Generated answer
        """
        # Prepare context
        context_text = "\n\n".join([f"Context {i+1}: {doc}" for i, doc in enumerate(context[:5])])
        
        if self.api_type == "openai":
            return self._generate_openai(query, context_text, max_tokens, temperature)
        elif self.api_type == "anthropic":
            return self._generate_anthropic(query, context_text, max_tokens, temperature)
        else:
            raise ValueError(f"Unsupported API type: {self.api_type}. Must provide valid API key.")
    
    def _generate_openai(self, query: str, context: str, max_tokens: int, temperature: float) -> str:
        """Generate using OpenAI API"""
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass --api_key")
        
        try:
            prompt = f"""You are a helpful assistant. Answer the question based only on the provided context.

Context:
{context}

Question: {query}

Answer:"""
            
            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            print(f"OpenAI API error: {e}")
            return f"[Error: {str(e)}]"
    
    def _generate_anthropic(self, query: str, context: str, max_tokens: int, temperature: float) -> str:
        """Generate using Anthropic API"""
        if not self.client:
            raise ValueError("Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable or pass --api_key")
        
        try:
            prompt = f"""You are a helpful assistant. Answer the question based only on the provided context.

Context:
{context}

Question: {query}

Answer:"""
            
            message = self.client.messages.create(
                model=self.model_name if "claude" in self.model_name else "claude-3-sonnet-20240229",
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            return message.content[0].text.strip()
        
        except Exception as e:
            print(f"Anthropic API error: {e}")
            return f"[Error: {str(e)}]"
    
    def generate_with_hopfield_context(
        self,
        query: str,
        retrieved_nodes: List[int],
        node_list: List[str],
        paragraphs: List[Dict],
        graph_data: Dict
    ) -> str:
        """
        Generate answer using Hopfield-retrieved context
        
        Args:
            query: Question
            retrieved_nodes: Node indices from Hopfield retrieval
            node_list: List of node IDs
            paragraphs: Paragraph data
            graph_data: Graph encoding data
        
        Returns:
            Generated answer
        """
        # Prepare context from retrieved nodes
        context_docs = []
        node_to_para = {f"{p['title']}_{p['paragraph_id']}": p for p in paragraphs}
        
        for node_idx in retrieved_nodes:
            if node_idx < len(node_list):
                node_id = node_list[node_idx]
                if node_id in node_to_para:
                    para = node_to_para[node_id]
                    context_docs.append(para['text'])
        
        # Add graph structure info if available
        if graph_data and 'pagerank_scores' in graph_data:
            # Include high PageRank nodes
            pagerank = graph_data['pagerank_scores']
            top_nodes = sorted(range(len(pagerank)), key=lambda i: pagerank[i], reverse=True)[:3]
            for idx in top_nodes:
                if idx < len(node_list):
                    node_id = node_list[idx]
                    if node_id in node_to_para:
                        para = node_to_para[node_id]
                        if para['text'] not in context_docs:
                            context_docs.append(para['text'])
        
        return self.generate(query, context_docs)

