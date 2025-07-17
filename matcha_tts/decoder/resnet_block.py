import torch, torch.nn as nn, torch.nn.functional as F

from .conv_block import ConvBlock

class ResnetBlock(nn.Module):
    in_channels: int
    out_channels: int
    time_dim: int
    num_groups: int

    proj_time: nn.Linear
    skip: nn.Conv1d
    block1: ConvBlock
    block2: ConvBlock

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, num_groups: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_dim = time_dim
        self.num_groups = num_groups

        assert out_channels % num_groups == 0

        self.proj_time = nn.Linear(time_dim, out_channels)
        self.skip = nn.Conv1d(in_channels, out_channels, 1)
        self.block1 = ConvBlock(in_channels, out_channels, num_groups)
        self.block2 = ConvBlock(out_channels, out_channels, num_groups)

    def forward(self, seq: torch.Tensor, time: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
            - time: `(batch, time_dim)`
            - mask: `(batch, 1, seq_len)`
        
        Returned shapes:
            - output: `(batch, out_channels, seq_len)`
        """

        # Project time embeddings and reshape.
        # time: (batch, out_channels, 1)
        time = self.proj_time(time).unsqueeze(-1)

        # Apply block.
        # skip: (batch, out_channels, seq_len)
        # seq: (batch, out_channels, seq_len)
        skip = self.skip(seq)
        seq = self.block1(seq, mask)
        seq = seq + time
        seq = self.block2(seq, mask)
        seq = seq + skip

        return seq
