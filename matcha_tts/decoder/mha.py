import torch, torch.nn as nn, torch.nn.functional as F

class MultiheadAttention(nn.Module):
    in_channels: int
    out_channels: int
    head_channels: int
    num_heads: int
    p_dropout: float

    conv_q: nn.Conv1d
    conv_k: nn.Conv1d
    conv_v: nn.Conv1d
    conv_o: nn.Conv1d

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        head_channels: int,
        num_heads: int,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.head_channels = head_channels
        self.num_heads = num_heads
        self.p_dropout = p_dropout

        # These have biases turned off to match the reference decoder,
        # which uses HuggingFace's attention block. It's notable that the encoder's
        # implementation *does* have the biases. I'm not sure this actually matters.
        hidden_channels = head_channels * num_heads
        self.conv_q = nn.Conv1d(in_channels, hidden_channels, 1, bias=False)
        self.conv_k = nn.Conv1d(in_channels, hidden_channels, 1, bias=False)
        self.conv_v = nn.Conv1d(in_channels, hidden_channels, 1, bias=False)
        self.conv_o = nn.Conv1d(hidden_channels, out_channels, 1)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Input shapes:
            - query: `(batch, in_channels, seq_len)`
            - key: `(batch, in_channels, seq_len)`
            - value: `(batch, in_channels, seq_len)`
            - mask: `(batch, 1, seq_len)`

        Returned shapes:
            - output: `(batch, in_channels, seq_len)`
        """

        batch, _in_channels, seq_len = query.shape
        num_heads = self.num_heads
        head_channels = self.head_channels

        # Project query, key, and value tensors.
        # q: (batch, num_heads * head_channels, seq_len)
        # k: (batch, num_heads * head_channels, seq_len)
        # v: (batch, num_heads * head_channels, seq_len)
        q = self.conv_q(query)
        k = self.conv_k(key)
        v = self.conv_v(value)

        # Split channels across heads and move channel dimension to last.
        # q: (batch, num_heads, seq_len, head_channels)
        # k: (batch, num_heads, seq_len, head_channels)
        # v: (batch, num_heads, seq_len, head_channels)
        q = q.reshape((batch, num_heads, head_channels, seq_len)).transpose(2, 3)
        k = k.reshape((batch, num_heads, head_channels, seq_len)).transpose(2, 3)
        v = v.reshape((batch, num_heads, head_channels, seq_len)).transpose(2, 3)

        # Compute context matrix.
        # attn_mask: (batch, 1, 1, seq_len)
        # context: (batch, num_heads, seq_len, head_channels)
        attn_mask = mask.unsqueeze(2) != 0.0
        attn_dropout = self.p_dropout if self.training else 0.0
        context = F.scaled_dot_product_attention(q, k, v, attn_mask, attn_dropout)
        
        # Rejoin heads and project output.
        # context: (batch, out_channels, seq_len)
        context = context.transpose(2, 3).reshape((batch, num_heads * head_channels, seq_len))
        context = self.conv_o(context)

        return context
