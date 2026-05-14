import torch as t
from torch import nn
from einops import einsum


class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: t.device = None):
        if d_k % 2 != 0:
            raise ValueError("d_k must be an even number.")
        super().__init__()
        self.d_k = d_k
        exponents = 2 * t.arange(0, d_k // 2, device=device).float() / d_k
        freqs = theta ** exponents
        positions = t.arange(0, max_seq_len, device=device).float()
        thetas = positions[:, None] * 1 / freqs[None, :]
        self.register_buffer("sin", t.sin(thetas), persistent=False)
        self.register_buffer("cos", t.cos(thetas), persistent=False)


    
    def forward(self, x: t.Tensor, token_positions: t.Tensor) -> t.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        sin = self.sin[token_positions, :]
        cos = self.cos[token_positions, :]

        (x1, x2) = (
            einsum(cos, x1, "... seq_len d, ... seq_len d -> ... seq_len d" ) - einsum(sin, x2, "... seq_len d, ... seq_len d -> ... seq_len d"),
            einsum(sin, x1, "... seq_len d, ... seq_len d -> ... seq_len d" ) + einsum(cos, x2, "... seq_len d, ... seq_len d -> ... seq_len d" )
        )
        return t.stack([x1, x2], dim=-1).flatten(-2)


def positional_encoding(x: t.Tensor, token_positions: t.Tensor, N: int = 10_000) -> t.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    wi = 2 * t.arange(0, x1.shape[-1], device=x.device).float() / x.shape[-1]
    angles = token_positions[..., None].float() / (N ** wi)  # [..., seq_len, d//2]
    sin = t.sin(angles)
    cos = t.cos(angles)
    return t.stack([x1 + sin, x2 + cos], dim=-1).flatten(-2)