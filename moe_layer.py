"""
Sparse Mixture-of-Experts (MoE) Layer Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SparseMoELayer(nn.Module):
    """
    Sparse Mixture of Experts Layer
    
    Args:
        input_dim: Input dimension
        output_dim: Output dimension
        num_experts: Number of expert networks
        top_k: Number of experts to route to
        hidden_dim: Hidden dimension for expert FFN
    """
    def __init__(self, input_dim: int, output_dim: int, num_experts: int, top_k: int, hidden_dim: int = None):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        if hidden_dim is None:
            hidden_dim = 4 * input_dim
        
        # Router/Gate network
        self.gate = nn.Linear(input_dim, num_experts)
        
        # Expert networks (Feed-Forward Networks)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass through MoE layer
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            output: Output tensor of shape (batch_size, seq_len, output_dim)
            aux_info: Dictionary with routing information
        """
        batch_size, seq_len, input_dim = x.shape
        
        # Flatten for easier processing
        x_flat = x.view(-1, input_dim)  # (batch_size * seq_len, input_dim)
        
        # Compute gating scores
        gate_logits = self.gate(x_flat)  # (batch_size * seq_len, num_experts)
        gate_scores = F.softmax(gate_logits, dim=-1)
        
        # Select top-k experts
        top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
        
        # Normalize top-k scores
        top_k_scores = top_k_scores / top_k_scores.sum(dim=-1, keepdim=True)
        
        # Initialize output
        output = torch.zeros(x_flat.shape[0], self.output_dim, device=x.device, dtype=x.dtype)
        
        # Process each expert
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        
        for i in range(self.num_experts):
            # Find which tokens are routed to this expert
            expert_mask = (top_k_indices == i).any(dim=-1)
            
            if expert_mask.any():
                expert_input = x_flat[expert_mask]
                expert_output = self.experts[i](expert_input)
                
                # Get the weights for this expert
                expert_positions = (top_k_indices == i).float()
                expert_weights = (expert_positions * top_k_scores).sum(dim=-1)[expert_mask]
                
                # Add weighted expert output
                output[expert_mask] += expert_weights.unsqueeze(-1) * expert_output
                expert_counts[i] = expert_mask.sum().item()
        
        # Reshape output
        output = output.view(batch_size, seq_len, self.output_dim)
        
        # Auxiliary information for analysis
        aux_info = {
            'gate_scores': gate_scores.view(batch_size, seq_len, self.num_experts),
            'top_k_indices': top_k_indices.view(batch_size, seq_len, self.top_k),
            'top_k_scores': top_k_scores.view(batch_size, seq_len, self.top_k),
            'expert_counts': expert_counts
        }
        
        return output, aux_info


class HashRoutingMoE(nn.Module):
    """
    MoE Layer with Hash-based Routing
    Routes tokens to experts based on hash function
    """
    def __init__(self, input_dim: int, output_dim: int, num_experts: int, hidden_dim: int = None):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        if hidden_dim is None:
            hidden_dim = 4 * input_dim
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
        ])
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass with hash routing
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            output: Output tensor
            aux_info: Routing information
        """
        batch_size, seq_len, input_dim = x.shape
        
        # Simple hash routing: use position to determine expert
        expert_indices = torch.arange(seq_len, device=x.device) % self.num_experts
        expert_indices = expert_indices.unsqueeze(0).expand(batch_size, -1)
        
        # Initialize output
        output = torch.zeros(batch_size, seq_len, self.output_dim, device=x.device, dtype=x.dtype)
        
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        
        # Route to experts
        for i in range(self.num_experts):
            mask = (expert_indices == i)
            if mask.any():
                # Get tokens for this expert
                expert_input = x[mask]
                expert_output = self.experts[i](expert_input)
                output[mask] = expert_output
                expert_counts[i] = mask.sum().item()
        
        aux_info = {
            'expert_indices': expert_indices,
            'expert_counts': expert_counts
        }
        
        return output, aux_info


class TokenChoiceRoutingMoE(nn.Module):
    """
    MoE Layer with Token Choice Routing
    Each token chooses its top-k experts
    """
    def __init__(self, input_dim: int, output_dim: int, num_experts: int, top_k: int, hidden_dim: int = None):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        if hidden_dim is None:
            hidden_dim = 4 * input_dim
        
        # Router
        self.gate = nn.Linear(input_dim, num_experts)
        
        # Experts
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, output_dim)
            ) for _ in range(num_experts)
        ])
        
        # Load balancer
        self.load_balancer_loss_weight = 0.01
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Forward pass with token choice routing
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            output: Output tensor
            aux_info: Routing information including load balancer loss
        """
        batch_size, seq_len, input_dim = x.shape
        x_flat = x.view(-1, input_dim)
        
        # Gate scores
        gate_logits = self.gate(x_flat)
        gate_scores = F.softmax(gate_logits, dim=-1)
        
        # Top-k selection
        top_k_scores, top_k_indices = torch.topk(gate_scores, self.top_k, dim=-1)
        top_k_scores = top_k_scores / top_k_scores.sum(dim=-1, keepdim=True)
        
        # Process experts
        output = torch.zeros(x_flat.shape[0], self.output_dim, device=x.device, dtype=x.dtype)
        expert_counts = torch.zeros(self.num_experts, device=x.device)
        
        for i in range(self.num_experts):
            expert_mask = (top_k_indices == i).any(dim=-1)
            
            if expert_mask.any():
                expert_input = x_flat[expert_mask]
                expert_output = self.experts[i](expert_input)
                
                expert_positions = (top_k_indices == i).float()
                expert_weights = (expert_positions * top_k_scores).sum(dim=-1)[expert_mask]
                
                output[expert_mask] += expert_weights.unsqueeze(-1) * expert_output
                expert_counts[i] = expert_mask.sum().item()
        
        output = output.view(batch_size, seq_len, self.output_dim)
        
        # Load balancer auxiliary loss
        # Encourages uniform distribution of tokens across experts
        expert_usage = expert_counts / expert_counts.sum()
        uniform_distribution = torch.ones_like(expert_usage) / self.num_experts
        load_balancer_loss = F.mse_loss(expert_usage, uniform_distribution)
        
        aux_info = {
            'gate_scores': gate_scores.view(batch_size, seq_len, self.num_experts),
            'top_k_indices': top_k_indices.view(batch_size, seq_len, self.top_k),
            'top_k_scores': top_k_scores.view(batch_size, seq_len, self.top_k),
            'expert_counts': expert_counts,
            'load_balancer_loss': load_balancer_loss
        }
        
        return output, aux_info


class LoadBalancer:
    """
    Load Balancer for MoE training
    Implements auxiliary loss to encourage balanced expert usage
    """
    def __init__(self, num_experts: int, weight: float = 0.01):
        self.num_experts = num_experts
        self.weight = weight
        
    def compute_loss(self, expert_counts: torch.Tensor, total_tokens: int) -> torch.Tensor:
        """
        Compute load balancing loss
        
        Args:
            expert_counts: Tensor of shape (num_experts,) with token counts per expert
            total_tokens: Total number of tokens
            
        Returns:
            Load balancing loss
        """
        # Normalize counts to get fractions
        expert_fractions = expert_counts / total_tokens
        
        # Target uniform distribution
        uniform = torch.ones_like(expert_fractions) / self.num_experts
        
        # MSE loss to encourage uniformity
        loss = F.mse_loss(expert_fractions, uniform)
        
        return self.weight * loss
