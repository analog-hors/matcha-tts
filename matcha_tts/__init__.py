import torch, torch.nn as nn, torch.nn.functional as F
import math

from .decoder import Decoder
from .encoder import Encoder
from .hparams import Hyperparameters
from .mas import monotonic_alignment_search

class MatchaTTS(nn.Module):
    hparams: Hyperparameters

    encoder: Encoder
    decoder: Decoder

    def __init__(self, hparams: Hyperparameters):
        super().__init__()
        self.hparams = hparams

        self.encoder = Encoder(
            hparams.num_symbols,
            hparams.mel_channels,
            hparams.enc_embed_channels,
            hparams.enc_hidden_channels,
            hparams.enc_hidden_channels_dp,
            hparams.enc_kernel_size,
            hparams.enc_kernel_size_prenet,
            hparams.enc_num_heads,
            hparams.enc_num_blocks,
            hparams.enc_p_dropout,
        )
        self.decoder = Decoder(
            hparams.mel_channels,
            hparams.dec_hidden_channels,
            hparams.dec_head_channels,
            hparams.dec_block_hidden_channels,
            hparams.dec_num_groups,
            hparams.dec_num_heads,
            hparams.dec_p_dropout,
        )

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        mels: torch.Tensor,
        mels_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Input shapes:
            - text: `(batch, text_len)`
            - text_length: `(batch)`
            - mels: `(batch, mel_channels, mels_len)`
            - mels_length: `(batch)`
        
        Returned shapes:
            - main_loss: `()`
            - prior_loss: `()`
            - duration_loss: `()`
        """

        # Create masks for text and mels.
        # text_mask: (batch, text_len)
        # mels_mask: (batch, 1, mels_len)
        text_mask = _get_mask_from_lengths(text_lengths, text.shape[1])
        mels_mask = _get_mask_from_lengths(mels_lengths, mels.shape[2])
        mels_mask = mels_mask.unsqueeze(1)

        # Encode text into text_mean, text_log_stdev, and duration
        # text_mean: (batch, mel_channels, text_len)
        # text_log_stdev: (batch, mel_channels, text_len)
        # log_duration: (batch, text_len)
        # text_latent_mask: (batch, 1, text_len)
        text_mean, text_log_stdev, log_duration = self.encoder(text, text_mask)

        # Compute scores and attention weights.
        # scores: (batch, text_len, mels_len)
        # attn_weights: (batch, text_len, mels_len)
        with torch.no_grad():
            scores = _compute_log_likelihood_matrix(mels, text_mean, text_log_stdev)
            attn_weights = monotonic_alignment_search(scores, text_lengths, mels_lengths)

        # Upsample text_mean and text_log_stdev to mels_mean and mels_log_stdev.
        # mels_mean: (batch, mel_channels, mels_len)
        # mels_log_stdev: (batch, mel_channels, mels_len)
        mels_mean = torch.matmul(text_mean, attn_weights)
        mels_log_stdev = torch.matmul(text_log_stdev, attn_weights)
        
        # Compute losses.
        # main_loss: ()
        # prior_loss: ()
        # duration_loss: ()
        main_loss = self._compute_main_loss(mels, mels_mean, mels_mask)
        prior_loss = self._compute_prior_loss(mels, mels_mean, mels_log_stdev, mels_mask)
        duration_loss = self._compute_duration_loss(log_duration, attn_weights, text_mask)

        return main_loss, prior_loss, duration_loss

    def infer(
        self,
        text: torch.Tensor,
        steps: int = 10,
        temperature: float = 0.667,
        time_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Input shapes:
            - text: `(text_len)`

        Returned shapes:
            - mels: `(mel_channels, mels_len)`
            - duration: `(text_len)`
        """

        # Introduce dummy batch dimension and create mask.
        # text: (1, text_len)
        # text_mask: (1, text_len)
        text = text.unsqueeze(0)
        text_mask = torch.ones_like(text)

        # Encode text into text_mean and duration
        # text_mean: (1, mel_channels, text_len)
        # text_log_stdev: (1, mel_channels, text_len)
        # log_duration: (1, text_len)
        text_mean, _text_log_stdev, log_duration = self.encoder(text, text_mask)

        # Upsample text mean to mels mean and create mask.
        # duration: (1, text_len)
        # mels_mean: (1, mel_channels, mels_len)
        # mels_mask: (1, 1, mels_len)
        duration = torch.clamp_min(torch.ceil(torch.exp(log_duration) * time_scale).long(), 1)
        mels_mean = torch.repeat_interleave(text_mean, duration.squeeze(0), 2)
        mels_mask = torch.ones((1, 1, mels_mean.shape[2]), device=text.device)

        # Apply the Euler method to solve.
        # state: (1, mel_channels, mels_len)
        mels = torch.randn_like(mels_mean) * temperature
        for i in range(steps):
            time = torch.tensor([i / steps], device=mels.device)
            mels += self.decoder(mels, mels_mean, time, mels_mask) / steps

        # Remove dummy batch dimension.
        # mels: (mel_channels, mels_len)
        # duration: (text_len)
        mels = mels.squeeze(0)
        duration = duration.squeeze(0)

        return mels, duration

    def _compute_main_loss(
        self,
        mels: torch.Tensor,
        mels_mean: torch.Tensor,
        mels_mask: torch.Tensor,
    ):
        """
        Input shapes:
            - mels: `(batch, mel_channels, mels_len)`
            - mels_mean: `(batch, mel_channels, mels_len)`
            - mels_mask: `(batch, 1, text_len)`

        Returned shapes:
            - output: `()`
        """

        # Sample random time and noise.
        # time: (batch, 1, 1)
        # noise: (batch, mel_channels, mels_len)
        time = torch.rand((mels.shape[0], 1, 1), device=mels.device)
        noise = torch.randn_like(mels)

        # Compute state at that time and target velocity.
        # state: (batch, mel_channels, mels_len)
        # velocity: (batch, mel_channels, mels_len)
        min_noise = self.hparams.dec_min_noise
        state = noise * (1.0 - (1.0 - min_noise) * time) + mels * time
        velocity = mels - noise * (1.0 - min_noise)

        # Estimate velocity.
        # time: (batch)
        # estimated: (batch, mel_channels, mels_len)
        time = time.squeeze(-1).squeeze(-1)
        estimated = self.decoder(state, mels_mean, time, mels_mask)

        # Calculate loss.
        # loss: ()
        loss = F.mse_loss(estimated * mels_mask, velocity * mels_mask, reduction="sum")
        loss = loss / (torch.sum(mels_mask) * mels.shape[1])

        return loss

    def _compute_prior_loss(
        self,
        mels: torch.Tensor,
        mels_mean: torch.Tensor,
        mels_log_stdev: torch.Tensor,
        mels_mask: torch.Tensor,
    ):
        """
        Input shapes:
            - mels: `(batch, mel_channels, mels_len)`
            - mels_mean: `(batch, mel_channels, mels_len)`
            - mels_log_stdev: `(batch, mel_channels, mels_len)`
            - mels_mask: `(batch, 1, text_len)`

        Returned shapes:
            - output: `()`
        """

        # Compute NLL without constant term.
        # loss: ()
        loss = 0.5 * torch.sum(((mels - mels_mean) ** 2) * torch.exp(-2.0 * mels_log_stdev) * mels_mask)
        loss = loss + torch.sum(mels_log_stdev * mels_mask)
        
        # Scale down loss by total number of predictions in batch.
        # loss: ()
        loss = loss / (torch.sum(mels_mask) * mels.shape[1])
        
        # Apply constant term after scaling.
        # loss: ()
        loss = loss + 0.5 * math.log(2.0 * math.pi)

        return loss

    def _compute_duration_loss(
        self,
        log_duration: torch.Tensor,
        attn_weights: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        """
        Input shapes:
            - log_duration: `(batch, text_len)`
            - attn_weights: `(batch, text_len, mels_len)`
            - text_mask: `(batch, 1, text_len)`

        Returned shapes:
            - output: `()`
        """

        # Compute target and loss.
        # target: (batch, text_len)
        # loss: ()
        target = torch.log(torch.sum(attn_weights, 2) + 1e-8)
        loss = F.mse_loss(log_duration * text_mask, target * text_mask, reduction="sum")
        loss = loss / torch.sum(text_mask)

        return loss

def _get_mask_from_lengths(lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    """
    Input shapes:
        - lengths: `(batch)`
    
    Returned shapes:
        - output: `(batch, seq_len)`
    """

    # Create an indices tensor and do a broadcasted compare with lengths.
    # indices: (seq_len)
    # mask: (batch, seq_len)
    indices = torch.arange(0, seq_len, device=lengths.device)
    mask = (indices < lengths.unsqueeze(1)).float()

    return mask

def _compute_log_likelihood_matrix(
    sample: torch.Tensor,
    mean: torch.Tensor,
    log_stdev: torch.Tensor,
) -> torch.Tensor:
    """
    Input shapes:
        - sample: `(batch, mel_channels, mels_len)`
        - mean: `(batch, mel_channels, text_len)`
        - log_stdev: `(batch, mel_channels, text_len)`

    Returned shapes:
        - output: `(batch, text_len, mels_len)`
    """

    # Reshape for broadcasting.
    # sample: (batch, mel_channels, 1, mels_len)
    # mean: (batch, mel_channels, text_len, 1)
    # log_stdev: (batch, mel_channels, text_len, 1)
    sample = sample.unsqueeze(2)
    mean = mean.unsqueeze(3)
    log_stdev = log_stdev.unsqueeze(3)

    # Compute logp.
    # logp: (batch, mel_channels, text_len, mels_len)
    logp = -0.5 * ((sample - mean) ** 2) * torch.exp(-2.0 * log_stdev)
    logp = logp - log_stdev
    logp = logp - 0.5 * math.log(2 * math.pi)

    # Sum over mel_channels.
    # logp: (batch, text_len, mels_len)
    logp = torch.sum(logp, 1)

    return logp
