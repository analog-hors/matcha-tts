import torch, torch.nn as nn, torch.nn.functional as F

from .time_embedder import TimeEmbedder
from .conv_block import ConvBlock
from .resnet_transformer_block import ResnetTransformerBlock

class Decoder(nn.Module):
    in_channels: int
    hidden_channels: int
    head_channels: int
    block_hidden_channels: int
    num_groups: int
    num_heads: int
    p_dropout: float

    time_embedder: TimeEmbedder

    down_blocks: nn.ModuleList
    downsample: nn.ModuleList

    mid_blocks: nn.ModuleList
    
    up_blocks: nn.ModuleList
    upsample: nn.ModuleList

    final_block: ConvBlock
    final_proj: nn.Conv1d

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        head_channels: int,
        block_hidden_channels: int,
        num_groups: int,
        num_heads: int,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.head_channels = head_channels
        self.block_hidden_channels = block_hidden_channels
        self.num_groups = num_groups
        self.num_heads = num_heads
        self.p_dropout = p_dropout

        assert hidden_channels % num_groups == 0

        def block(block_in_channels: int) -> ResnetTransformerBlock:
            return ResnetTransformerBlock(
                block_in_channels,
                head_channels,
                block_hidden_channels,
                hidden_channels,
                hidden_channels * 4,
                num_groups,
                num_heads,
                p_dropout,
            )

        self.time_embedder = TimeEmbedder(in_channels, hidden_channels * 4)

        self.down_blocks = nn.ModuleList([
            block(in_channels * 2),
            block(hidden_channels),
        ])
        self.downsample = nn.ModuleList([
            nn.Conv1d(hidden_channels, hidden_channels, 3, 2, 1),
            nn.Conv1d(hidden_channels, hidden_channels, 3, padding="same"),
        ])

        self.mid_blocks = nn.ModuleList([
            block(hidden_channels),
            block(hidden_channels),
        ])

        self.up_blocks = nn.ModuleList([
            block(hidden_channels * 2),
            block(hidden_channels * 2),
        ])
        self.upsample = nn.ModuleList([
            nn.ConvTranspose1d(hidden_channels, hidden_channels, 4, 2, 1),
            nn.Conv1d(hidden_channels, hidden_channels, 3, padding="same"),
        ])

        self.final_block = ConvBlock(hidden_channels, hidden_channels, 8)
        self.final_proj = nn.Conv1d(hidden_channels, in_channels, 1)

    def forward(
        self,
        seq: torch.Tensor,
        cond: torch.Tensor,
        time: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
            - cond: `(batch, in_channels, seq_len)`
            - time: `(batch)`
            - mask: `(batch, 1, seq_len)`
        
        Returned shapes:
            - output: `(batch, in_channels, seq_len)`
        """

        _batch, _in_channels, seq_len = seq.shape

        # Embed time.
        # time: (batch, hidden_channels * 4)
        time = self.time_embedder(time)

        # Combine seq with cond to condition.
        # seq: (batch, in_channels * 2, seq_len)
        seq = torch.cat((seq, cond), 1)

        # Pad to even length to make U-net downsampling work.
        # init_mask: (batch, 1, seq_len)
        # seq: (batch, in_channels * 2, seq_len + seq_len % 2)
        # mask: (batch, 1, seq_len + seq_len % 2)
        seq = F.pad(seq, (0, seq_len % 2))
        mask = F.pad(mask, (0, seq_len % 2))

        # Stacks for pairing up U-net layers.
        # skips[:]: (batch, hidden_channels, <unspecified>)
        # masks[:]: (batch, 1, <unspecified>)
        skips: list[torch.Tensor] = []
        masks = [mask]

        for block, downsample in zip(self.down_blocks, self.downsample):
            # Process seq and push output to stack.
            # seq: (batch, hidden_channels, <unspecified>)
            # skips[-1]: (batch, 1, <unspecified>)
            seq = block(seq, time, masks[-1])
            skips.append(seq)

            # Downsample seq and push downsampled mask to stack.
            # seq: (batch, hidden_channels, <unspecified>)
            # masks[-1]: (batch, 1, <unspecified>)
            seq = downsample(seq * masks[-1])
            ratio = masks[-1].shape[-1] // seq.shape[-1]
            masks.append(masks[-1][:, :, ::ratio])

        for block in self.mid_blocks:
            # Process seq.
            # seq: (batch, hidden_channels, <unspecified>)
            seq = block(seq, time, masks[-1])
        
        # Skip last mask, as the skip connection is pushed before the downsample.
        masks.pop()

        for block, upsample in zip(self.up_blocks, self.upsample):
            # Combine seq with skip connection from stack.
            # Process seq and pop used skip.
            # seq: (batch, hidden_channels, <unspecified>)
            seq = torch.cat((seq, skips[-1]), 1)
            seq = block(seq, time, masks[-1])
            skips.pop()

            # Upsample seq and pop used mask from stack.
            # seq: (batch, in_channels, <unspecified>)
            # masks[-1]: (batch, 1, <unspecified>)
            seq = upsample(seq * masks[-1])
            masks.pop()

        # Trim down to initial length.
        # seq: (batch, in_channels, seq_len)
        # mask: (batch, 1, seq_len)
        seq = seq[:, :, :seq_len]
        mask = mask[:, :, :seq_len]

        # Apply final block and projecton.
        # seq: (batch, in_channels, seq_len)
        seq = self.final_block(seq, mask)
        seq = self.final_proj(seq)

        return seq
