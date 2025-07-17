import torch, torch.nn as nn, torch.nn.functional as F

class SnakeBeta(nn.Module):
    in_channels: int

    log_alpha: torch.Tensor
    log_beta: torch.Tensor

    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels

        self.log_alpha = nn.Parameter(torch.zeros((1, in_channels, 1)))
        self.log_beta = nn.Parameter(torch.zeros((1, in_channels, 1)))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - seq: `(batch, in_channels, seq_len)`
        
        Returned shapes:
            - output: `(batch, in_channels, seq_len)`
        """

        # Apply snake beta function.
        # seq: (batch, in_channels, seq_len)
        alpha = torch.exp(self.log_alpha)
        inv_beta = torch.exp(-self.log_beta)
        seq = seq + inv_beta * (torch.sin(seq * alpha) ** 2)

        return seq
