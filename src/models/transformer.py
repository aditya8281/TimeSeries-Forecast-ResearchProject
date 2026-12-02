"""Transformer forecasting model with modern improvements."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.config import ModelConfig
from src.models.lstm import LayerNorm, ResidualBlock, OutputHead, get_activation


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer with learnable option."""

    def __init__(self, d_model: int, max_len: int = 5000, learnable: bool = False):
        super().__init__()
        self.learnable = learnable
        if learnable:
            self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        else:
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            pe = pe.unsqueeze(0)  # (1, max_len, d_model)
            self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input."""
        seq_len = x.size(1)
        if self.learnable:
            return x + self.pe[:, :seq_len, :]
        return x + self.pe[:, :seq_len, :]


class TransformerEncoderBlock(nn.Module):
    """Enhanced Transformer encoder block with pre-norm and residual connections."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        pre_norm: bool = True,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        if self.pre_norm:
            # Pre-norm architecture (more stable)
            residual = x
            x = self.norm1(x)
            x, _ = self.self_attn(x, x, x, attn_mask=mask, need_weights=False)
            x = self.dropout(x)
            x = residual + x
            
            residual = x
            x = self.norm2(x)
            x = self.ffn(x)
            x = residual + x
        else:
            # Post-norm architecture (original)
            residual = x
            x, _ = self.self_attn(x, x, x, attn_mask=mask, need_weights=False)
            x = self.dropout(x)
            x = self.norm1(residual + x)
            
            residual = x
            x = self.ffn(x)
            x = self.dropout(x)
            x = self.norm2(residual + x)
        
        return x


class TransformerDecoderBlock(nn.Module):
    """Transformer decoder block for autoregressive forecasting."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        pre_norm: bool = True,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm3 = LayerNorm(d_model)
        
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """tgt: (batch, tgt_seq_len, d_model), memory: (batch, src_seq_len, d_model)"""
        if self.pre_norm:
            # Self-attention
            residual = tgt
            tgt = self.norm1(tgt)
            tgt, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, need_weights=False)
            tgt = self.dropout(tgt)
            tgt = residual + tgt
            
            # Cross-attention
            residual = tgt
            tgt = self.norm2(tgt)
            tgt, _ = self.cross_attn(tgt, memory, memory, attn_mask=memory_mask, need_weights=False)
            tgt = self.dropout(tgt)
            tgt = residual + tgt
            
            # FFN
            residual = tgt
            tgt = self.norm3(tgt)
            tgt = self.ffn(tgt)
            tgt = residual + tgt
        else:
            # Post-norm
            residual = tgt
            tgt, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, need_weights=False)
            tgt = self.dropout(tgt)
            tgt = self.norm1(residual + tgt)
            
            residual = tgt
            tgt, _ = self.cross_attn(tgt, memory, memory, attn_mask=memory_mask, need_weights=False)
            tgt = self.dropout(tgt)
            tgt = self.norm2(residual + tgt)
            
            residual = tgt
            tgt = self.ffn(tgt)
            tgt = self.dropout(tgt)
            tgt = self.norm3(residual + tgt)
        
        return tgt


class TransformerForecaster(nn.Module):
    """Enhanced Transformer-based time-series forecaster with encoder-decoder architecture."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.input_size = config.input_size
        self.hidden_size = config.hidden_size
        self.forecast_horizon = config.forecast_horizon
        self.use_decoder = config.use_transformer_decoder
        self.use_layer_norm = config.use_layer_norm

        # Input projection
        self.input_proj = nn.Linear(config.input_size, config.hidden_size)
        if config.use_layer_norm:
            self.input_norm = LayerNorm(config.hidden_size)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(
            config.hidden_size, 
            learnable=getattr(config, 'learnable_pos_enc', False)
        )

        # Transformer Encoder
        encoder_layers = nn.ModuleList([
            TransformerEncoderBlock(
                d_model=config.hidden_size,
                nhead=config.nhead,
                dim_feedforward=config.dim_feedforward,
                dropout=config.transformer_dropout,
                activation=config.activation,
                pre_norm=True,
            )
            for _ in range(config.transformer_layers)
        ])
        self.transformer_encoder = nn.Sequential(*encoder_layers)

        # Optional: Transformer Decoder for autoregressive forecasting
        if self.use_decoder:
            decoder_layers = nn.ModuleList([
                TransformerDecoderBlock(
                    d_model=config.hidden_size,
                    nhead=config.nhead,
                    dim_feedforward=config.dim_feedforward,
                    dropout=config.transformer_dropout,
                    activation=config.activation,
                    pre_norm=True,
                )
                for _ in range(config.transformer_layers)
            ])
            self.transformer_decoder = nn.Sequential(*decoder_layers)
            
            # Decoder input embedding (start token + positional)
            self.decoder_input_proj = nn.Linear(config.input_size, config.hidden_size)
            self.decoder_pos_encoding = PositionalEncoding(config.hidden_size, learnable=True)

        # Output projection
        if self.use_decoder:
            self.output_proj = nn.Linear(config.hidden_size, config.input_size)
        else:
            # Use flexible output head for non-decoder mode
            self.output_head = OutputHead(
                hidden_size=config.hidden_size,
                input_size=config.input_size,
                forecast_horizon=config.forecast_horizon,
                head_type=config.output_head_type,
                num_layers=config.output_head_layers,
                hidden_dim=config.output_head_hidden,
                dropout=config.dropout,
                activation=config.activation,
            )

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Generate causal mask for decoder self-attention."""
        mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch, forecast_horizon, input_size)
        """
        batch_size, seq_len, _ = x.shape

        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, hidden_size)
        if self.use_layer_norm:
            x = self.input_norm(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Transformer Encoder
        for layer in self.transformer_encoder:
            x = layer(x)  # (batch, seq_len, hidden_size)

        if self.use_decoder:
            # Autoregressive decoding
            decoder_input = x[:, -1:, :]  # Start with last encoder token (batch, 1, hidden_size)
            outputs = []

            for step in range(self.forecast_horizon):
                # Add positional encoding to decoder input
                tgt = self.decoder_pos_encoding(decoder_input)
                
                # Causal mask for autoregressive generation
                tgt_mask = self._generate_square_subsequent_mask(
                    decoder_input.size(1), x.device
                )
                
                # Transformer Decoder
                for layer in self.transformer_decoder:
                    tgt = layer(tgt, x, tgt_mask=tgt_mask)
                
                # Predict next step
                next_step = self.output_proj(tgt[:, -1:, :])  # (batch, 1, input_size)
                outputs.append(next_step)
                
                # Prepare next decoder input
                next_step_proj = self.decoder_input_proj(next_step)
                decoder_input = torch.cat([decoder_input, next_step_proj], dim=1)

            out = torch.cat(outputs, dim=1)  # (batch, forecast_horizon, input_size)
        else:
            # Simple mode: take last token and project
            last_token = x[:, -1, :]  # (batch, hidden_size)
            last_token = self.dropout(last_token)
            out = self.output_head(last_token)  # (batch, forecast_horizon, input_size)

        return out