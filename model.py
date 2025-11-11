"""
Transformer-based Summarization Models with MoE
"""
import torch
import torch.nn as nn
from moe_layer import SparseMoELayer, HashRoutingMoE, TokenChoiceRoutingMoE


class TransformerEncoderWithMoE(nn.Module):
    """
    Transformer Encoder with Sparse MoE layers replacing FFN
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        num_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        routing_type: str = "top_k"
    ):
        super().__init__()
        
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.layers = nn.ModuleList([
            TransformerEncoderLayerWithMoE(
                d_model=d_model,
                nhead=nhead,
                num_experts=num_experts,
                top_k=top_k,
                dropout=dropout,
                routing_type=routing_type
            ) for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> tuple:
        """
        Args:
            src: Source sequences (batch_size, seq_len)
            src_mask: Attention mask
            
        Returns:
            output: Encoded representations
            aux_losses: Auxiliary losses from MoE layers
        """
        batch_size, seq_len = src.shape
        
        # Embeddings
        positions = torch.arange(seq_len, device=src.device).unsqueeze(0).expand(batch_size, -1)
        x = self.embedding(src) + self.pos_embedding(positions)
        x = self.dropout(x)
        
        # Collect auxiliary info
        all_aux_info = []
        
        # Process through layers
        for layer in self.layers:
            x, aux_info = layer(x, src_mask)
            all_aux_info.append(aux_info)
        
        x = self.norm(x)
        
        return x, all_aux_info


class TransformerEncoderLayerWithMoE(nn.Module):
    """
    Single Transformer Encoder layer with MoE replacing FFN
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_experts: int,
        top_k: int,
        dropout: float = 0.1,
        routing_type: str = "top_k"
    ):
        super().__init__()
        
        # Multi-head attention
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # MoE layer (replaces FFN)
        if routing_type == "top_k":
            self.moe = SparseMoELayer(d_model, d_model, num_experts, top_k)
        elif routing_type == "hash":
            self.moe = HashRoutingMoE(d_model, d_model, num_experts)
        elif routing_type == "token_choice":
            self.moe = TokenChoiceRoutingMoE(d_model, d_model, num_experts, top_k)
        else:
            raise ValueError(f"Unknown routing type: {routing_type}")
        
        # Layer norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> tuple:
        """
        Args:
            src: Input tensor (batch_size, seq_len, d_model)
            src_mask: Attention mask
            
        Returns:
            output: Processed tensor
            aux_info: Auxiliary information from MoE
        """
        # Self-attention with residual
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask)
        src = src + self.dropout(src2)
        src = self.norm1(src)
        
        # MoE with residual
        src2, aux_info = self.moe(src)
        src = src + self.dropout(src2)
        src = self.norm2(src)
        
        return src, aux_info


class MoESummarizationModel(nn.Module):
    """
    Complete Encoder-Decoder model for summarization with MoE
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        num_experts: int = 8,
        top_k: int = 2,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        routing_type: str = "top_k"
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # Encoder with MoE
        self.encoder = TransformerEncoderWithMoE(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            num_experts=num_experts,
            top_k=top_k,
            max_seq_len=max_seq_len,
            dropout=dropout,
            routing_type=routing_type
        )
        
        # Standard decoder (or could also use MoE)
        self.decoder_embedding = nn.Embedding(vocab_size, d_model)
        self.decoder_pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4*d_model,
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
        memory_mask: torch.Tensor = None
    ) -> tuple:
        """
        Args:
            src: Source sequences (batch_size, src_len)
            tgt: Target sequences (batch_size, tgt_len)
            src_mask: Source attention mask
            tgt_mask: Target attention mask
            memory_mask: Cross-attention mask
            
        Returns:
            logits: Output logits (batch_size, tgt_len, vocab_size)
            aux_info: Auxiliary information from MoE layers
        """
        # Encode
        memory, encoder_aux_info = self.encoder(src, src_mask)
        
        # Decode
        batch_size, tgt_len = tgt.shape
        positions = torch.arange(tgt_len, device=tgt.device).unsqueeze(0).expand(batch_size, -1)
        tgt_embed = self.decoder_embedding(tgt) + self.decoder_pos_embedding(positions)
        tgt_embed = self.dropout(tgt_embed)
        
        output = self.decoder(
            tgt_embed,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=memory_mask
        )
        
        # Project to vocabulary
        logits = self.output_projection(output)
        
        return logits, encoder_aux_info
    
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 100,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Generate summary autoregressively
        
        Args:
            src: Source sequences (batch_size, src_len)
            max_len: Maximum generation length
            bos_token_id: Beginning of sequence token
            eos_token_id: End of sequence token
            temperature: Sampling temperature
            
        Returns:
            Generated sequences (batch_size, max_len)
        """
        self.eval()
        batch_size = src.shape[0]
        device = src.device
        
        # Encode once
        with torch.no_grad():
            memory, _ = self.encoder(src)
        
        # Initialize with BOS token
        tgt = torch.full((batch_size, 1), bos_token_id, dtype=torch.long, device=device)
        
        for _ in range(max_len - 1):
            # Create causal mask
            tgt_len = tgt.shape[1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(device)
            
            # Forward pass
            with torch.no_grad():
                positions = torch.arange(tgt_len, device=device).unsqueeze(0).expand(batch_size, -1)
                tgt_embed = self.decoder_embedding(tgt) + self.decoder_pos_embedding(positions)
                output = self.decoder(tgt_embed, memory, tgt_mask=tgt_mask)
                logits = self.output_projection(output[:, -1, :])
                
                # Sample next token
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)
            
            # Append to sequence
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # Check if all sequences have generated EOS
            if (next_token == eos_token_id).all():
                break
        
        return tgt


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create causal (autoregressive) mask
    
    Args:
        seq_len: Sequence length
        device: Device to create mask on
        
    Returns:
        Causal mask of shape (seq_len, seq_len)
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask
