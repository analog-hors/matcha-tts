import torch, torch.nn as nn, torch.nn.functional as F

from .mha import MultiheadAttention
from .snake_beta import SnakeBeta
from ..shared.channel_layer_norm import ChannelLayerNorm

class TransformerBlock(nn.Module):
    in_channels: int
    head_channels: int
    hidden_channels: int
    num_heads: int
    p_dropout: float

    norm1: ChannelLayerNorm
    attn: MultiheadAttention
    norm2: ChannelLayerNorm
    conv1: nn.Conv1d
    snake: SnakeBeta
    conv2: nn.Conv1d

    def __init__(
        self,
        in_channels: int,
        head_channels: int,
        hidden_channels: int,
        num_heads: int,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.head_channels = head_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.p_dropout = p_dropout

        self.norm1 = ChannelLayerNorm(in_channels)
        self.attn = MultiheadAttention(in_channels, in_channels, head_channels, num_heads, p_dropout)
        self.norm2 = ChannelLayerNorm(in_channels)
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, 1)
        self.snake = SnakeBeta(hidden_channels)
        self.conv2 = nn.Conv1d(hidden_channels, in_channels, 1)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
            - mask: `(batch, 1, seq_len)`
        
        Returned shapes:
            - output: `(batch, in_channels, seq_len)`
        """

        # Apply self-attention.
        # residual: (batch, in_channels, seq_len)
        # output: (batch, head_channels * num_heads, seq_len)
        residual = seq
        seq = self.norm1(seq * mask)
        seq = self.attn(seq, seq, seq, mask)
        seq = seq + residual

        # Process attention context.
        # residual: (batch, in_channels, seq_len)
        # output: (batch, in_channels, seq_len)
        residual = seq
        seq = self.norm2(seq * mask)
        seq = self.conv1(seq)
        seq = self.snake(seq)
        seq = F.dropout(seq, self.p_dropout, self.training)
        seq = self.conv2(seq)
        seq = seq + residual
        
        return seq
