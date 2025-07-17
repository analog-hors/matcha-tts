import torch, torch.nn as nn, torch.nn.functional as F

from .resnet_block import ResnetBlock
from .transformer_block import TransformerBlock

class ResnetTransformerBlock(nn.Module):
    in_channels: int
    head_channels: int
    hidden_channels: int
    out_channels: int
    time_dim: int
    num_groups: int
    num_heads: int
    p_dropout: float

    r_block: ResnetBlock
    t_block: TransformerBlock

    def __init__(
        self,
        in_channels: int,
        head_channels: int,
        hidden_channels: int,
        out_channels: int,
        time_dim: int,
        num_groups: int,
        num_heads: int,
        p_dropout: float,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.head_channels = head_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.time_dim = time_dim
        self.num_groups = num_groups
        self.num_heads = num_heads
        self.p_dropout = p_dropout

        assert out_channels % num_groups == 0

        self.r_block = ResnetBlock(in_channels, out_channels, time_dim, num_groups)
        self.t_block = TransformerBlock(out_channels, head_channels, hidden_channels, num_heads, p_dropout)

    def forward(self, seq: torch.Tensor, time: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
            - time: `(batch, time_dim)`
            - mask: `(batch, 1, seq_len)`
        
        Returned shapes:
            - output: `(batch, out_channels, seq_len)`
        """

        # Apply blocks.
        # seq: (batch, out_channels, seq_len)
        seq = self.r_block(seq, time, mask)
        seq = self.t_block(seq, mask)

        return seq
