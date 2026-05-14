import torch as t
from torch import nn
from einops import reduce

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float= 1e-5, device: t.device = None, dtype: t.dtype = None):
        super().__init__()
        self.g = nn.Parameter(t.ones(d_model, device=device, dtype = dtype))
        self.dtype = dtype
        self.device = device
        self.eps = eps
        self.d_model = d_model
    
    def forward(self, x):
        in_dtype = x.dtype
        x = x.to(t.float32)

        RMS = t.sqrt(reduce(x ** 2 , "... dmodel -> ... 1", "mean") + self.eps)
        result = x * self.g / RMS
        return result.to(in_dtype)

