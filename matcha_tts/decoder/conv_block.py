import torch, torch.nn as nn, torch.nn.functional as F

class ConvBlock(nn.Module):
    in_channels: int
    out_channels: int
    num_groups: int

    conv: nn.Conv1d
    norm: nn.GroupNorm

    def __init__(self, in_channels: int, out_channels: int, num_groups: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_groups = num_groups

        assert out_channels % num_groups == 0

        self.conv = nn.Conv1d(in_channels, out_channels, 3, padding="same")
        self.norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
            - mask: `(batch, 1, seq_len)`
        
        Returned shapes:
            - output: `(batch, in_channels, seq_len)`
        """

        # Apply Conv -> GroupNorm -> Mish block.
        # seq: (batch, in_channels, seq_len)
        seq = self.conv(seq * mask)
        seq = self.norm(seq)
        seq = F.mish(seq)

        return seq
