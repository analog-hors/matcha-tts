from dataclasses import dataclass

@dataclass(frozen=True)
class Hyperparameters:
    num_symbols: int = 128
    mel_channels: int = 80

    enc_embed_channels: int = 192
    enc_hidden_channels: int = 768
    enc_hidden_channels_dp: int = 256
    enc_kernel_size: int = 3
    enc_kernel_size_prenet: int = 5
    enc_num_heads: int = 2
    enc_num_blocks: int = 6
    enc_p_dropout: float = 0.1

    dec_hidden_channels: int = 256
    dec_head_channels: int = 64
    dec_block_hidden_channels: int = 1024
    dec_num_groups: int = 8
    dec_num_heads: int = 2
    dec_p_dropout: float = 0.05
    dec_min_noise: float = 1e-4
