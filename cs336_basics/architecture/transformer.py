import torch as t
from torch import nn
from einops import einsum

from cs336_basics.architecture.swiglu import SwiGLU
from cs336_basics.architecture.attention import MultiHeadAttention
from cs336_basics.architecture.rmsnorm import RMSNorm
from cs336_basics.architecture.embedding import Embedding
from cs336_basics.architecture.softmax import softmax
from cs336_basics.architecture.linear import Linear
from cs336_basics.architecture.rope import positional_encoding


class TransformerBlock(nn.Module):
    def __init__(
            self, 
            d_model: int, 
            num_heads: int, 
            d_ff: int, 
            device: t.device = None, 
            dtype: t.dtype = None, 
            theta: float | None = None, 
            max_seq_len: int | None = None
            ):
        super().__init__()
        self.mha = MultiHeadAttention(d_model ,num_heads, device, dtype, theta, max_seq_len)
        self.swiglu = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.norm1 = RMSNorm(d_model, device= device, dtype =dtype)
        self.norm2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: t.Tensor, token_positions: t.Tensor | None = None):
        #post-norm: x = self.norm1(x + self.mha(x, token_positions))
        #post-norm: x = self.norm2(x + self.swiglu(x))
        x = x + self.mha(self.norm1(x), token_positions)
        #x = x + self.mha(self.norm1(x))
        x = x + self.swiglu(self.norm2(x))
        return x


class TransformerLM(nn.Module):
    def __init__(
            self,
            d_model: int, 
            num_heads: int,
            d_ff: int,
            vocab_size: int,
            num_layers: int,
            theta: float,
            max_seq_len: int,
            device: t.device = None,
            dtype: t.dtype = None,

    ):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, device=device, dtype=dtype, theta=theta, max_seq_len=max_seq_len) for _ in range(num_layers)
            )
        self.final_norm = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
    
    def forward(self, x: t.Tensor):
        token_positions = t.arange(0, x.shape[-1], device=x.device)
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, token_positions)
        x = self.final_norm(x)
        #(weight tying) --> x = einsum(x, self.embedding.W, "... dmodel, dvocab dmodel -> ... dvocab")
        return self.lm_head(x)


        
        

