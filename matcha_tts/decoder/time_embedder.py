import torch, torch.nn as nn, torch.nn.functional as F

class TimeEmbedder(nn.Module):
    freqs: int
    out_dim: int

    linear1: nn.Linear
    linear2: nn.Linear

    def __init__(self, freqs: int, out_dim: int):
        super().__init__()
        self.freqs = freqs
        self.out_dim = out_dim

        self.linear1 = nn.Linear(freqs * 2, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Input shapes:
            - time: `(batch)`
        
        Returned shapes:
            - output: `(batch, out_dim)`
        """

        # Compute frequencies.
        # indices: (freqs)
        # freqs: (freqs)
        indices = torch.arange(self.freqs, device=time.device)
        freqs = 10_000 ** -(indices.float() / (self.freqs - 1))

        # Compute sinusoidal embeddings.
        # angles: (batch, freqs)
        # embed: (batch, freqs * 2)
        angles = time.unsqueeze(1) * freqs * 1000
        embed = torch.cat((torch.sin(angles), torch.cos(angles)), -1)

        # Further process embeddings.
        # embed: (batch, out_dim)
        embed = self.linear1(embed)
        embed = F.silu(embed)
        embed = self.linear2(embed)
        embed = F.mish(embed)

        return embed
