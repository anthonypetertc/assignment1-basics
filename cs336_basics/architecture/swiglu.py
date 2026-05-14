import torch as t
from torch import nn
from torch import sigmoid
from cs336_basics.architecture.linear import Linear


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int | None = None, device: t.device = None, dtype: t.dtype = None):
        super().__init__()
        if d_ff is None:
            multiple = 64
            hidden_dim = int(8 * d_model / 3)
            d_ff = (hidden_dim + multiple - 1) // multiple * multiple
        self.layer1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.layer2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.layer3 = Linear(d_model, d_ff, device=device, dtype=dtype)
    

    def forward(self, x):
        return self.layer2((self.layer1(x) * sigmoid(self.layer1(x))) * self.layer3 (x))