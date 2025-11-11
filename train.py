"""
Training script for MoE Summarization Model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np
from model import MoESummarizationModel
from typing import Dict, List
import json
import os


class XSumDataset(Dataset):
    """Dataset wrapper for XSum"""
    def __init__(self, data, tokenizer, max_src_len=512, max_tgt_len=128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize source
        src_encoding = self.tokenizer(
            item['document'],
            max_length=self.max_src_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        # Tokenize target
        tgt_encoding = self.tokenizer(
            item['summary'],
            max_length=self.max_tgt_len,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'src_ids': src_encoding['input_ids'].squeeze(0),
            'src_mask': src_encoding['attention_mask'].squeeze(0),
            'tgt_ids': tgt_encoding['input_ids'].squeeze(0),
            'tgt_mask': tgt_encoding['attention_mask'].squeeze(0)
        }


class Trainer:
    """Trainer for MoE Summarization Model"""
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        device: torch.device,
        load_balancer_weight: float = 0.01,
        save_dir: str = './checkpoints'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.load_balancer_weight = load_balancer_weight
        self.save_dir = save_dir
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # 0 is padding
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'expert_usage': []
        }
        
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_lm_loss = 0
        total_aux_loss = 0
        total_expert_counts = None
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch in pbar:
            src_ids = batch['src_ids'].to(self.device)
            tgt_ids = batch['tgt_ids'].to(self.device)
            
            # Shift target for teacher forcing
            tgt_input = tgt_ids[:, :-1]
            tgt_output = tgt_ids[:, 1:]
            
            # Create causal mask for decoder
            tgt_len = tgt_input.shape[1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(self.device)
            
            # Forward pass
            logits, encoder_aux_info = self.model(src_ids, tgt_input, tgt_mask=tgt_mask)
            
            # Language modeling loss
            lm_loss = self.criterion(
                logits.reshape(-1, logits.shape[-1]),
                tgt_output.reshape(-1)
            )
            
            # Auxiliary loss (load balancing)
            aux_loss = 0
            for layer_aux in encoder_aux_info:
                if 'load_balancer_loss' in layer_aux:
                    aux_loss += layer_aux['load_balancer_loss']
                elif 'expert_counts' in layer_aux:
                    # Compute load balancing loss manually
                    expert_counts = layer_aux['expert_counts']
                    total_tokens = expert_counts.sum()
                    if total_tokens > 0:
                        expert_fractions = expert_counts / total_tokens
                        uniform = torch.ones_like(expert_fractions) / len(expert_counts)
                        aux_loss += nn.functional.mse_loss(expert_fractions, uniform)
            
            aux_loss = aux_loss * self.load_balancer_weight
            
            # Total loss
            loss = lm_loss + aux_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Track statistics
            total_loss += loss.item()
            total_lm_loss += lm_loss.item()
            total_aux_loss += aux_loss.item()
            
            # Track expert usage
            if encoder_aux_info:
                for layer_aux in encoder_aux_info:
                    if 'expert_counts' in layer_aux:
                        counts = layer_aux['expert_counts'].cpu().numpy()
                        if total_expert_counts is None:
                            total_expert_counts = counts
                        else:
                            total_expert_counts += counts
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lm': f'{lm_loss.item():.4f}',
                'aux': f'{aux_loss.item():.4f}'
            })
        
        n_batches = len(self.train_loader)
        return {
            'loss': total_loss / n_batches,
            'lm_loss': total_lm_loss / n_batches,
            'aux_loss': total_aux_loss / n_batches,
            'expert_counts': total_expert_counts
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                src_ids = batch['src_ids'].to(self.device)
                tgt_ids = batch['tgt_ids'].to(self.device)
                
                tgt_input = tgt_ids[:, :-1]
                tgt_output = tgt_ids[:, 1:]
                
                tgt_len = tgt_input.shape[1]
                tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(self.device)
                
                logits, _ = self.model(src_ids, tgt_input, tgt_mask=tgt_mask)
                
                loss = self.criterion(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt_output.reshape(-1)
                )
                
                total_loss += loss.item()
        
        return {'loss': total_loss / len(self.val_loader)}
    
    def train(self, num_epochs: int):
        """Train for multiple epochs"""
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f'\nEpoch {epoch + 1}/{num_epochs}')
            
            # Train
            train_stats = self.train_epoch(epoch + 1)
            self.history['train_loss'].append(train_stats['loss'])
            
            if train_stats['expert_counts'] is not None:
                self.history['expert_usage'].append(train_stats['expert_counts'].tolist())
            
            # Validate
            val_stats = self.validate()
            self.history['val_loss'].append(val_stats['loss'])
            
            print(f"Train Loss: {train_stats['loss']:.4f}, Val Loss: {val_stats['loss']:.4f}")
            
            # Save best model
            if val_stats['loss'] < best_val_loss:
                best_val_loss = val_stats['loss']
                self.save_checkpoint(epoch, 'best_model.pt')
                print(f"Saved best model with val loss: {best_val_loss:.4f}")
            
            # Save checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, f'checkpoint_epoch_{epoch+1}.pt')
        
        # Save training history
        with open(os.path.join(self.save_dir, 'history.json'), 'w') as f:
            json.dump(self.history, f)
    
    def save_checkpoint(self, epoch: int, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, os.path.join(self.save_dir, filename))


def main():
    """Main training function"""
    # Hyperparameters
    config = {
        'vocab_size': 50000,
        'd_model': 512,
        'nhead': 8,
        'num_encoder_layers': 6,
        'num_decoder_layers': 6,
        'num_experts': 8,
        'top_k': 2,
        'max_seq_len': 512,
        'dropout': 0.1,
        'routing_type': 'top_k',  # 'top_k', 'hash', or 'token_choice'
        'batch_size': 8,
        'learning_rate': 5e-5,
        'num_epochs': 10,
        'max_src_len': 512,
        'max_tgt_len': 128,
        'load_balancer_weight': 0.01
    }
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load tokenizer
    print('Loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained('facebook/bart-large-xsum')
    config['vocab_size'] = len(tokenizer)
    
    # Load dataset
    print('Loading dataset...')
    dataset = load_dataset('EdinburghNLP/xsum')
    
    # Create datasets
    train_dataset = XSumDataset(
        dataset['train'],
        tokenizer,
        max_src_len=config['max_src_len'],
        max_tgt_len=config['max_tgt_len']
    )
    
    val_dataset = XSumDataset(
        dataset['validation'],
        tokenizer,
        max_src_len=config['max_src_len'],
        max_tgt_len=config['max_tgt_len']
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2
    )
    
    # Create model
    print('Creating model...')
    model = MoESummarizationModel(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        nhead=config['nhead'],
        num_encoder_layers=config['num_encoder_layers'],
        num_decoder_layers=config['num_decoder_layers'],
        num_experts=config['num_experts'],
        top_k=config['top_k'],
        max_seq_len=config['max_seq_len'],
        dropout=config['dropout'],
        routing_type=config['routing_type']
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'])
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        load_balancer_weight=config['load_balancer_weight']
    )
    
    # Train
    print('Starting training...')
    trainer.train(config['num_epochs'])
    
    print('Training complete!')


if __name__ == '__main__':
    main()
