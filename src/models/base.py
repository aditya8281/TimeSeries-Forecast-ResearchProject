"""Shared base components for forecasting models."""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization that works with any input size."""
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


class ResidualBlock(nn.Module):
    """Residual block with optional layer norm and dropout."""
    
    def __init__(
        self,
        hidden_size: int,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
        activation: str = "gelu",
    ):
        super().__init__()
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.norm1 = LayerNorm(hidden_size)
            self.norm2 = LayerNorm(hidden_size)
        
        self.linear1 = nn.Linear(hidden_size, hidden_size * 4)
        self.linear2 = nn.Linear(hidden_size * 4, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.activation = get_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.use_layer_norm:
            x = self.norm1(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return residual + x


class AttentionBlock(nn.Module):
    """Self-attention block for sequence modeling."""
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"
        
        self.use_layer_norm = use_layer_norm
        if use_layer_norm:
            self.norm = LayerNorm(hidden_size)
        
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, hidden_size)"""
        batch_size, seq_len, _ = x.shape
        
        if self.use_layer_norm:
            x = self.norm(x)
        
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq_len, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (batch, heads, seq_len, head_dim)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (batch, heads, seq_len, seq_len)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
        out = self.proj(out)
        out = self.dropout(out)
        
        return x + out


class OutputHead(nn.Module):
    """Flexible output head for forecasting."""
    
    def __init__(
        self,
        hidden_size: int,
        input_size: int,
        forecast_horizon: int,
        head_type: str = "mlp",
        num_layers: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.input_size = input_size
        self.head_type = head_type
        
        if head_type == "linear":
            self.head = nn.Linear(hidden_size, input_size * forecast_horizon)
        elif head_type == "mlp":
            layers = []
            in_dim = hidden_size
            for i in range(num_layers - 1):
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(get_activation(activation))
                layers.append(nn.Dropout(dropout))
                in_dim = hidden_dim
            layers.append(nn.Linear(in_dim, input_size * forecast_horizon))
            self.head = nn.Sequential(*layers)
        elif head_type == "residual":
            layers = []
            in_dim = hidden_size
            for i in range(num_layers):
                layers.append(ResidualBlock(in_dim if i == 0 else hidden_dim, dropout, True, activation))
            layers.append(nn.Linear(hidden_dim, input_size * forecast_horizon))
            self.head = nn.Sequential(*layers)
        else:
            raise ValueError(f"Unknown head type: {head_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, hidden_size) -> (batch, forecast_horizon, input_size)"""
        batch_size = x.size(0)
        out = self.head(x)  # (batch, forecast_horizon * input_size)
        out = out.view(batch_size, self.forecast_horizon, self.input_size)
        return out


def get_activation(name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}")
    return activations[name]()