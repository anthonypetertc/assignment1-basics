import torch as t
from torch import nn
from einops import einsum


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: t.device=None, dtype: t.dtype =None):
        super().__init__()
        W = t.empty(out_features, in_features, dtype=dtype, device=device)
        nn.init.trunc_normal_(W, std = 2 / (in_features + out_features), a=-3, b=3)
        self.W = nn.Parameter(W)
    
    def forward(self, x: t.Tensor) -> t.Tensor:
        return einsum(self.W, x, "out in, ... in -> ... out")

