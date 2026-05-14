import torch as t
from torch import nn
from einops import einsum


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: t.device = None, dtype: t.dtype = None):
        super().__init__()
        W = t.empty(num_embeddings, embedding_dim, dtype=dtype, device=device)
        nn.init.trunc_normal_(W, a=-3, b=3)
        self.W = nn.Parameter(W)
    
    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.W[x]