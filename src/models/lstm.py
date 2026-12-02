"""LSTM forecasting model with modern improvements."""

import torch
import torch.nn as nn

from src.models.config import ModelConfig
from src.models.base import LayerNorm, ResidualBlock, AttentionBlock, OutputHead, get_activation


class LSTMForecaster(nn.Module):
    """Enhanced LSTM-based time-series forecaster with modern improvements."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.input_size = config.input_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_layers
        self.forecast_horizon = config.forecast_horizon
        self.bidirectional = config.bidirectional
        self.use_layer_norm = config.use_layer_norm
        self.use_residual = config.use_residual
        self.use_attention = config.attention_type != "none"

        # Input projection
        self.input_proj = nn.Linear(config.input_size, config.hidden_size)
        if config.use_layer_norm:
            self.input_norm = LayerNorm(config.hidden_size)

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0,
            batch_first=True,
            bidirectional=config.bidirectional,
        )
        
        lstm_output_size = config.hidden_size * (2 if config.bidirectional else 1)
        
        # Post-LSTM normalization
        if config.use_layer_norm:
            self.lstm_norm = LayerNorm(lstm_output_size)

        # Attention block (optional)
        if self.use_attention:
            self.attention = AttentionBlock(
                lstm_output_size,
                num_heads=min(8, config.nhead),
                dropout=config.dropout,
                use_layer_norm=config.use_layer_norm,
            )

        # Residual blocks (optional)
        if config.use_residual:
            self.residual_blocks = nn.ModuleList([
                ResidualBlock(
                    lstm_output_size,
                    dropout=config.dropout,
                    use_layer_norm=config.use_layer_norm,
                    activation=config.activation,
                )
                for _ in range(2)
            ])

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

        # Output head
        self.output_head = OutputHead(
            hidden_size=lstm_output_size,
            input_size=config.input_size,
            forecast_horizon=config.forecast_horizon,
            head_type=config.output_head_type,
            num_layers=config.output_head_layers,
            hidden_dim=config.output_head_hidden,
            dropout=config.dropout,
            activation=config.activation,
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier/He initialization."""
        for name, param in self.named_parameters():
            if "weight" in name:
                if param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.uniform_(param, -0.1, 0.1)
            elif "bias" in name:
                nn.init.zeros_(param)
        
        # Special initialization for LSTM forget gate bias (set to 1)
        for name, param in self.lstm.named_parameters():
            if "bias_ih" in name or "bias_hh" in name:
                n = param.size(0)
                start, end = n // 4, n // 2
                param.data[start:end].fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, sequence_length, input_size)

        Returns:
            Output tensor of shape (batch, forecast_horizon, input_size)
        """
        batch_size = x.size(0)

        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, hidden_size)
        if self.use_layer_norm:
            x = self.input_norm(x)

        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_size * dirs)

        # Post-LSTM normalization
        if self.use_layer_norm:
            lstm_out = self.lstm_norm(lstm_out)

        # Attention (optional)
        if self.use_attention:
            lstm_out = self.attention(lstm_out)

        # Take the last hidden state
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden_size * dirs)

        # Residual blocks (optional)
        if self.use_residual:
            for block in self.residual_blocks:
                last_hidden = block(last_hidden)

        # Apply dropout
        last_hidden = self.dropout(last_hidden)

        # Output head
        out = self.output_head(last_hidden)  # (batch, forecast_horizon, input_size)

        return out