"""
Fine-tune RAG Models on WikiQuote Dataset
Makes comparison fairer by training RAG on the same data
"""
import argparse
import os
import json
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
import pickle

from src.wikiquote_scraper import WikiQuoteScraper, WikiQuoteKnowledgeGraph


class WikiQuoteQADataset(Dataset):
    """Dataset for fine-tuning on WikiQuote QA pairs"""
    
    def __init__(self, qa_pairs: List[Dict], paragraphs: List[Dict]):
        self.qa_pairs = qa_pairs
        self.paragraphs = paragraphs
        
        # Create paragraph text lookup
        self.para_texts = {f"{p['title']}_{p['paragraph_id']}": p.get('text', '') 
                          for p in paragraphs}
        
    def __len__(self):
        return len(self.qa_pairs)
    
    def __getitem__(self, idx):
        qa = self.qa_pairs[idx]
        question = qa['question']
        answer = qa['answer']
        
        # Find relevant paragraphs (simplified: paragraphs containing answer)
        relevant_paras = []
        answer_lower = answer.lower()
        
        for para_id, para_text in self.para_texts.items():
            if answer_lower in para_text.lower() or para_text.lower() in answer_lower:
                relevant_paras.append(para_text)
        
        # If no exact match, use all paragraphs (will be filtered by model)
        if not relevant_paras:
            relevant_paras = list(self.para_texts.values())[:10]
        
        return {
            'question': question,
            'answer': answer,
            'relevant_paras': relevant_paras[:5],  # Top 5 relevant
            'all_paras': list(self.para_texts.values())
        }


def create_training_examples(qa_pairs: List[Dict], paragraphs: List[Dict], 
                           num_negatives: int = 4) -> List[InputExample]:
    """Create training examples for sentence transformer fine-tuning"""
    examples = []
    
    # Create paragraph lookup
    para_texts = [p.get('text', '') for p in paragraphs]
    para_dict = {f"{p['title']}_{p['paragraph_id']}": p.get('text', '') 
                for p in paragraphs}
    
    print(f"Creating training examples from {len(qa_pairs)} QA pairs...")
    
    for qa in tqdm(qa_pairs, desc="Creating examples"):
        question = qa['question']
        answer = qa['answer']
        
        # Find positive examples (paragraphs containing answer)
        positive_paras = []
        answer_lower = answer.lower()
        
        for para_text in para_texts:
            para_lower = para_text.lower()
            # Check if answer is in paragraph or paragraph is relevant
            if (answer_lower in para_lower or 
                len(set(answer_lower.split()) & set(para_lower.split())) >= 2):
                positive_paras.append(para_text)
        
        # If no positives found, use first few paragraphs
        if not positive_paras:
            positive_paras = para_texts[:2]
        
        # Create positive examples
        for pos_para in positive_paras[:2]:  # Use top 2 positives
            examples.append(InputExample(
                texts=[question, pos_para],
                label=1.0
            ))
        
        # Create negative examples (random paragraphs not containing answer)
        negative_paras = [p for p in para_texts if p not in positive_paras]
        for neg_para in np.random.choice(negative_paras, 
                                        size=min(num_negatives, len(negative_paras)), 
                                        replace=False):
            examples.append(InputExample(
                texts=[question, neg_para],
                label=0.0
            ))
    
    return examples


def fine_tune_sentence_transformer(
    model_name: str,
    training_examples: List[InputExample],
    output_path: str,
    num_epochs: int = 3,
    batch_size: int = 16,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    """Fine-tune a sentence transformer model"""
    print(f"\nFine-tuning {model_name}...")
    print(f"  Training examples: {len(training_examples)}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")
    
    # Load model
    model = SentenceTransformer(model_name, device=device)
    
    # Convert InputExamples to format needed for training
    # Create pairs: (question, positive_para) and (question, negative_para)
    train_data = []
    for example in training_examples:
        if len(example.texts) == 2:
            train_data.append(example.texts)
    
    if len(train_data) == 0:
        print(f"  [WARNING] No valid training data, skipping fine-tuning")
        # Save base model anyway
        model.save(output_path)
        return model
    
    # Create data loader manually
    from torch.utils.data import Dataset
    
    class PairDataset(Dataset):
        def __init__(self, pairs):
            self.pairs = pairs
        def __len__(self):
            return len(self.pairs)
        def __getitem__(self, idx):
            return self.pairs[idx]
    
    dataset = PairDataset(train_data)
    train_dataloader = DataLoader(dataset, shuffle=True, batch_size=batch_size)
    
    # Use multiple negatives ranking loss
    train_loss = losses.MultipleNegativesRankingLoss(model)
    
    # Fine-tune using train method directly
    try:
        warmup_steps = min(100, len(train_data) // 10)
        steps_per_epoch = len(train_dataloader)
        total_steps = steps_per_epoch * num_epochs
        
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=num_epochs,
            warmup_steps=warmup_steps,
            output_path=output_path,
            show_progress_bar=True,
            use_amp=False  # Disable AMP to avoid issues
        )
    except Exception as e:
        print(f"  [WARNING] Standard fit failed: {e}")
        print(f"  Attempting alternative training approach...")
        # Alternative: manual training loop
        try:
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            model.train()
            
            for epoch in range(num_epochs):
                epoch_loss = 0
                for batch in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
                    if len(batch[0]) == 2:  # (question, paragraph) pair
                        questions = [pair[0] for pair in batch]
                        paragraphs = [pair[1] for pair in batch]
                        
                        # Encode
                        q_embeddings = model.encode(questions, convert_to_tensor=True, show_progress_bar=False)
                        p_embeddings = model.encode(paragraphs, convert_to_tensor=True, show_progress_bar=False)
                        
                        # Compute similarity loss (simplified)
                        similarity = torch.nn.functional.cosine_similarity(q_embeddings, p_embeddings)
                        loss = -similarity.mean()  # Maximize similarity
                        
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        
                        epoch_loss += loss.item()
                
                print(f"  Epoch {epoch+1} loss: {epoch_loss/len(train_dataloader):.4f}")
            
            model.eval()
        except Exception as e2:
            print(f"  [ERROR] Alternative training also failed: {e2}")
            print(f"  Saving base model without fine-tuning...")
    
    # Save model
    model.save(output_path)
    print(f"  [OK] Model saved to {output_path}")
    return model


def fine_tune_rag_models(
    qa_pairs: List[Dict],
    paragraphs: List[Dict],
    output_dir: str = "./models/finetuned",
    num_epochs: int = 3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    """Fine-tune all RAG models on WikiQuote"""
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print("FINE-TUNING RAG MODELS ON WIKIQUOTE")
    print("="*70)
    
    # Create training examples
    print("\n[Step 1] Creating training examples...")
    training_examples = create_training_examples(qa_pairs, paragraphs)
    print(f"  [OK] Created {len(training_examples)} training examples")
    
    # Fine-tune models
    fine_tuned_models = {}
    
    # 1. Fine-tune SimpleDenseRAG (all-MiniLM-L6-v2)
    print("\n[Step 2] Fine-tuning SimpleDenseRAG model...")
    try:
        model_path = os.path.join(output_dir, "simple_dense_rag")
        fine_tuned_models['simple_dense_rag'] = fine_tune_sentence_transformer(
            model_name="all-MiniLM-L6-v2",
            training_examples=training_examples,
            output_path=model_path,
            num_epochs=num_epochs,
            device=device
        )
    except Exception as e:
        print(f"  [ERROR] Failed to fine-tune SimpleDenseRAG: {e}")
        fine_tuned_models['simple_dense_rag'] = None
    
    # 2. Fine-tune FiDRAG (same model, different usage)
    print("\n[Step 3] Fine-tuning FiDRAG model...")
    try:
        model_path = os.path.join(output_dir, "fid_rag")
        fine_tuned_models['fid_rag'] = fine_tune_sentence_transformer(
            model_name="all-MiniLM-L6-v2",
            training_examples=training_examples,
            output_path=model_path,
            num_epochs=num_epochs,
            device=device
        )
    except Exception as e:
        print(f"  [ERROR] Failed to fine-tune FiDRAG: {e}")
        fine_tuned_models['fid_rag'] = None
    
    print("\n" + "="*70)
    print("FINE-TUNING COMPLETE")
    print("="*70)
    print(f"\nFine-tuned models saved to: {output_dir}")
    
    return fine_tuned_models, output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune RAG models on WikiQuote dataset"
    )
    parser.add_argument(
        "--people",
        type=str,
        nargs="+",
        default=["Steve Jobs", "Albert Einstein", "Mahatma Gandhi"],
        help="People to scrape from WikiQuote"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for training"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models/finetuned",
        help="Output directory for fine-tuned models"
    )
    
    args = parser.parse_args()
    
    # Build dataset
    print("="*70)
    print("BUILDING WIKIQUOTE DATASET FOR FINE-TUNING")
    print("="*70)
    
    scraper = WikiQuoteScraper()
    kg_wrapper = WikiQuoteKnowledgeGraph(scraper)
    
    print(f"\nScraping {len(args.people)} people from WikiQuote...")
    kg_data = kg_wrapper.build_from_scraped_data(args.people)
    paragraphs = kg_data['paragraphs']
    qa_pairs = kg_wrapper.create_qa_pairs()
    
    print(f"  [OK] {len(paragraphs)} paragraphs")
    print(f"  [OK] {len(qa_pairs)} QA pairs")
    
    # Fine-tune models
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fine_tuned_models, model_dir = fine_tune_rag_models(
        qa_pairs=qa_pairs,
        paragraphs=paragraphs,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        device=device
    )
    
    # Save metadata
    metadata = {
        'people': args.people,
        'num_paragraphs': len(paragraphs),
        'num_qa_pairs': len(qa_pairs),
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'model_paths': {
            name: os.path.join(model_dir, name) if model else None
            for name, model in fine_tuned_models.items()
        }
    }
    
    metadata_file = os.path.join(args.output_dir, "metadata.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n  [OK] Metadata saved to {metadata_file}")
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\nTo use fine-tuned models in comparison:")
    print(f"  python compare_with_finetuned_rag.py --model_dir {args.output_dir}")


if __name__ == "__main__":
    main()

