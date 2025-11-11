"""
Fine-tuning script for encoder-decoder and instruction models
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup
)
from datasets import load_dataset
from tqdm import tqdm
import os
import json


class SummarizationDataset(Dataset):
    """Dataset for summarization fine-tuning"""
    def __init__(self, data, tokenizer, max_src_len=1024, max_tgt_len=128, instruction_mode=False):
        self.data = data
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.instruction_mode = instruction_mode
        
        if instruction_mode:
            self.instruction = "Summarize the following news article in one sentence:\n\n"
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Prepare input
        if self.instruction_mode:
            input_text = self.instruction + item['document']
        else:
            input_text = item['document']
        
        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_src_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Tokenize target
        targets = self.tokenizer(
            item['summary'],
            max_length=self.max_tgt_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Replace padding token id with -100 for loss calculation
        labels = targets['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0)
        }


class FineTuner:
    """Fine-tuning trainer for seq2seq models"""
    def __init__(
        self,
        model_name: str,
        train_dataset: Dataset,
        val_dataset: Dataset,
        batch_size: int = 4,
        learning_rate: float = 5e-5,
        num_epochs: int = 3,
        warmup_steps: int = 500,
        save_dir: str = './finetuned_model',
        device: str = 'cuda'
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load model and tokenizer
        print(f'Loading model: {model_name}')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        
        # Datasets and loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2
        )
        
        # Optimizer and scheduler
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(self.train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        self.num_epochs = num_epochs
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': []
        }
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward pass
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / len(self.train_loader)
    
    def validate(self) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self):
        """Train for multiple epochs"""
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            print(f'\nEpoch {epoch + 1}/{self.num_epochs}')
            
            # Train
            train_loss = self.train_epoch(epoch + 1)
            self.history['train_loss'].append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.history['val_loss'].append(val_loss)
            
            print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model('best_model')
                print(f'Saved best model with val loss: {best_val_loss:.4f}')
        
        # Save final model
        self.save_model('final_model')
        
        # Save history
        with open(os.path.join(self.save_dir, 'history.json'), 'w') as f:
            json.dump(self.history, f)
        
        print(f'\nTraining complete! Models saved to {self.save_dir}')
    
    def save_model(self, name: str):
        """Save model and tokenizer"""
        save_path = os.path.join(self.save_dir, name)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)


def finetune_encoder_decoder(
    model_name: str = 'google/pegasus-large',
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    num_epochs: int = 3
):
    """
    Fine-tune an encoder-decoder model on XSum
    
    Args:
        model_name: Hugging Face model name (pegasus-large, t5-large, t5-base, etc.)
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
    """
    print(f'Fine-tuning {model_name} on XSum dataset')
    
    # Load dataset
    print('Loading dataset...')
    dataset = load_dataset('EdinburghNLP/xsum')
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create datasets
    train_dataset = SummarizationDataset(
        dataset['train'],
        tokenizer,
        instruction_mode=False
    )
    
    val_dataset = SummarizationDataset(
        dataset['validation'],
        tokenizer,
        instruction_mode=False
    )
    
    # Create trainer
    trainer = FineTuner(
        model_name=model_name,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        save_dir=f'./finetuned_{model_name.replace("/", "_")}'
    )
    
    # Train
    trainer.train()


def finetune_instruction_model(
    model_name: str = 'meta-llama/Llama-3.2-1B-Instruct',
    batch_size: int = 4,
    learning_rate: float = 5e-5,
    num_epochs: int = 3
):
    """
    Fine-tune an instruction model on XSum
    
    Args:
        model_name: Hugging Face model name (Llama, Qwen, etc.)
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
    """
    print(f'Instruction-tuning {model_name} on XSum dataset')
    
    # Load dataset
    print('Loading dataset...')
    dataset = load_dataset('EdinburghNLP/xsum')
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create datasets with instruction mode
    train_dataset = SummarizationDataset(
        dataset['train'],
        tokenizer,
        instruction_mode=True
    )
    
    val_dataset = SummarizationDataset(
        dataset['validation'],
        tokenizer,
        instruction_mode=True
    )
    
    # Create trainer
    trainer = FineTuner(
        model_name=model_name,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        save_dir=f'./instruction_tuned_{model_name.replace("/", "_")}'
    )
    
    # Train
    trainer.train()


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tune models on XSum')
    parser.add_argument('--model_type', type=str, choices=['encoder_decoder', 'instruction'],
                        default='encoder_decoder', help='Type of model to fine-tune')
    parser.add_argument('--model_name', type=str, default='google/pegasus-large',
                        help='Hugging Face model name')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--num_epochs', type=int, default=3, help='Number of epochs')
    
    args = parser.parse_args()
    
    if args.model_type == 'encoder_decoder':
        finetune_encoder_decoder(
            model_name=args.model_name,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            num_epochs=args.num_epochs
        )
    else:
        finetune_instruction_model(
            model_name=args.model_name,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            num_epochs=args.num_epochs
        )
