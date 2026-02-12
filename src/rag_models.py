"""
Multiple RAG (Retrieval-Augmented Generation) Implementations
for comparison with Deterministic Graph-Hopfield approach
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from transformers import (
    AutoModel, AutoTokenizer, 
    DPRContextEncoder, DPRQuestionEncoder,
    RagTokenizer, RagTokenForGeneration, RagSequenceForGeneration,
    AutoModelForSeq2SeqLM
)
from sentence_transformers import SentenceTransformer
import faiss
from collections import defaultdict


class BaseRAG:
    """Base class for RAG implementations"""
    
    def __init__(self, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.device = device
        self.retriever = None
        self.generator = None
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        """Build retrieval index from documents"""
        raise NotImplementedError
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve top-k documents for query"""
        raise NotImplementedError
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """Generate answer from query and retrieved documents"""
        raise NotImplementedError
    
    def answer(self, query: str, top_k: int = 10) -> Tuple[str, List[str]]:
        """Complete RAG pipeline: retrieve + generate"""
        retrieved_docs = self.retrieve(query, top_k)
        doc_texts = [doc for doc, score in retrieved_docs]
        answer = self.generate(query, doc_texts)
        return answer, doc_texts


class DenseRAG(BaseRAG):
    """
    Dense Passage Retrieval (DPR) based RAG
    Uses separate encoders for questions and contexts
    """
    
    def __init__(
        self,
        question_encoder_name: str = "facebook/dpr-question_encoder-single-nq-base",
        context_encoder_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
        generator_name: str = "gpt2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(device)
        
        try:
            self.question_encoder = DPRQuestionEncoder.from_pretrained(question_encoder_name)
            self.context_encoder = DPRContextEncoder.from_pretrained(context_encoder_name)
            self.question_tokenizer = AutoTokenizer.from_pretrained(question_encoder_name)
            self.context_tokenizer = AutoTokenizer.from_pretrained(context_encoder_name)
            
            self.question_encoder.to(device)
            self.context_encoder.to(device)
            self.question_encoder.eval()
            self.context_encoder.eval()
        except Exception as e:
            print(f"Warning: Could not load DPR models. Using SentenceTransformer fallback: {e}")
            self.question_encoder = None
            self.context_encoder = None
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        
        # Generator
        try:
            self.generator_tokenizer = AutoTokenizer.from_pretrained(generator_name)
            self.generator = AutoModelForSeq2SeqLM.from_pretrained(generator_name)
            if self.generator_tokenizer.pad_token is None:
                self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token
            self.generator.to(device)
            self.generator.eval()
        except Exception as e:
            print(f"Warning: Could not load generator. Using template-based: {e}")
            self.generator = None
        
        self.index = None
        self.documents = []
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        """Build FAISS index from document embeddings"""
        self.documents = documents
        
        if embeddings is not None:
            doc_embeddings = embeddings.cpu().numpy()
        else:
            # Encode documents
            if self.context_encoder is not None:
                doc_embeddings = []
                for doc in documents:
                    inputs = self.context_tokenizer(
                        doc, return_tensors="pt", max_length=512, 
                        truncation=True, padding=True
                    ).to(self.device)
                    with torch.no_grad():
                        embedding = self.context_encoder(**inputs).pooler_output
                    doc_embeddings.append(embedding.cpu().numpy())
                doc_embeddings = np.vstack(doc_embeddings)
            else:
                # Fallback to sentence transformer
                doc_embeddings = self.sentence_model.encode(documents, show_progress_bar=False)
        
        # Build FAISS index
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        # Normalize for cosine similarity
        faiss.normalize_L2(doc_embeddings)
        self.index.add(doc_embeddings.astype('float32'))
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve using DPR question encoder"""
        if self.index is None:
            return []
        
        # Encode query
        if self.question_encoder is not None:
            inputs = self.question_tokenizer(
                query, return_tensors="pt", max_length=512,
                truncation=True, padding=True
            ).to(self.device)
            with torch.no_grad():
                query_embedding = self.question_encoder(**inputs).pooler_output
            query_embedding = query_embedding.cpu().numpy()
        else:
            query_embedding = self.sentence_model.encode([query], show_progress_bar=False)
        
        # Normalize
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for i, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """Generate answer using retrieved context"""
        if self.generator is None:
            # Template-based fallback
            context = " ".join(retrieved_docs[:3])  # Use top 3
            return f"Based on the context: {context[:200]}..."
        
        # Prepare input
        context = " ".join(retrieved_docs[:5])  # Use top 5
        prompt = f"Question: {query}\nContext: {context}\nAnswer:"
        
        inputs = self.generator_tokenizer(
            prompt, return_tensors="pt", max_length=512,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.generator.generate(
                **inputs,
                max_length=200,
                num_return_sequences=1,
                temperature=0.7
            )
        
        answer = self.generator_tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract answer part
        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()
        
        return answer


class RAGToken(BaseRAG):
    """
    RAG-Token: Token-level retrieval and generation
    Uses RAG model from HuggingFace
    """
    
    def __init__(
        self,
        model_name: str = "facebook/rag-token-nq",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(device)
        
        try:
            self.tokenizer = RagTokenizer.from_pretrained(model_name)
            self.model = RagTokenForGeneration.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load RAG-Token model: {e}")
            self.model = None
            self.tokenizer = None
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        """RAG models use their own retriever"""
        # RAG models have built-in retriever, but we can override
        self.documents = documents
        # In practice, RAG models use their own knowledge source
        pass
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """RAG models handle retrieval internally"""
        # Return placeholder - actual retrieval is in generate()
        return [(doc, 1.0) for doc in self.documents[:top_k]]
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """Generate using RAG-Token model"""
        if self.model is None:
            return " ".join(retrieved_docs[:2])
        
        # RAG models expect specific input format
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                num_return_sequences=1
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer


class RAGSequence(BaseRAG):
    """
    RAG-Sequence: Sequence-level retrieval and generation
    """
    
    def __init__(
        self,
        model_name: str = "facebook/rag-sequence-nq",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(device)
        
        try:
            self.tokenizer = RagTokenizer.from_pretrained(model_name)
            self.model = RagSequenceForGeneration.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load RAG-Sequence model: {e}")
            self.model = None
            self.tokenizer = None
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        self.documents = documents
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        return [(doc, 1.0) for doc in self.documents[:top_k]]
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        if self.model is None:
            return " ".join(retrieved_docs[:2])
        
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                num_return_sequences=1
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer


class FiDRAG(BaseRAG):
    """
    Fusion-in-Decoder (FiD) RAG
    Encodes each retrieved document separately, then fuses in decoder
    """
    
    def __init__(
        self,
        model_name: str = "t5-base",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(device)
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self.model.to(device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load FiD model: {e}")
            self.model = None
            self.tokenizer = None
        
        # Use sentence transformer for retrieval
        self.retriever_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
        self.index = None
        self.documents = []
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        """Build retrieval index"""
        self.documents = documents
        
        if embeddings is not None:
            doc_embeddings = embeddings.cpu().numpy()
        else:
            doc_embeddings = self.retriever_model.encode(documents, show_progress_bar=False)
        
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(doc_embeddings)
        self.index.add(doc_embeddings.astype('float32'))
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve documents"""
        if self.index is None:
            return []
        
        query_embedding = self.retriever_model.encode([query], show_progress_bar=False)
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """FiD: Encode each doc separately, then fuse in decoder"""
        if self.model is None:
            return " ".join(retrieved_docs[:2])
        
        # FiD encodes each document separately
        # For simplicity, we concatenate with special tokens
        context_parts = []
        for i, doc in enumerate(retrieved_docs[:10]):  # Top 10
            context_parts.append(f"Document {i+1}: {doc}")
        
        context = "\n".join(context_parts)
        prompt = f"Question: {query}\nContext:\n{context}\nAnswer:"
        
        inputs = self.tokenizer(
            prompt, return_tensors="pt", max_length=1024,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                num_return_sequences=1,
                temperature=0.7
            )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()
        
        return answer


class SimpleDenseRAG(BaseRAG):
    """
    Simple dense RAG using sentence transformers
    Good baseline for comparison
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        generator_name: str = "gpt2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(device)
        
        self.retriever_model = SentenceTransformer(model_name, device=device)
        
        try:
            self.generator_tokenizer = AutoTokenizer.from_pretrained(generator_name)
            self.generator = AutoModelForSeq2SeqLM.from_pretrained(generator_name)
            if self.generator_tokenizer.pad_token is None:
                self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token
            self.generator.to(device)
            self.generator.eval()
        except Exception as e:
            print(f"Warning: Using template-based generation: {e}")
            self.generator = None
        
        self.index = None
        self.documents = []
    
    def build_index(self, documents: List[str], embeddings: Optional[torch.Tensor] = None):
        """Build FAISS index"""
        self.documents = documents
        
        if embeddings is not None:
            doc_embeddings = embeddings.cpu().numpy()
        else:
            doc_embeddings = self.retriever_model.encode(documents, show_progress_bar=False)
        
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        faiss.normalize_L2(doc_embeddings)
        self.index.add(doc_embeddings.astype('float32'))
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve using cosine similarity"""
        if self.index is None:
            return []
        
        query_embedding = self.retriever_model.encode([query], show_progress_bar=False)
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def generate(self, query: str, retrieved_docs: List[str]) -> str:
        """Generate answer"""
        if self.generator is None:
            context = " ".join(retrieved_docs[:3])
            return f"Based on: {context[:150]}..."
        
        context = " ".join(retrieved_docs[:5])
        prompt = f"Question: {query}\nContext: {context}\nAnswer:"
        
        inputs = self.generator_tokenizer(
            prompt, return_tensors="pt", max_length=512,
            truncation=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.generator.generate(
                **inputs,
                max_length=200,
                num_return_sequences=1,
                temperature=0.7
            )
        
        answer = self.generator_tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "Answer:" in answer:
            answer = answer.split("Answer:")[-1].strip()
        
        return answer

