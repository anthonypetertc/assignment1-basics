import torch as t
from torch import nn
from cs336_basics.architecture.softmax import softmax
from cs336_basics.architecture.linear import Linear
from cs336_basics.architecture.rope import RoPE
from einops import einsum, rearrange

def scaled_dot_product_attention(Q: t.Tensor, K: t.Tensor, V: t.Tensor, mask: t.Tensor | None = None):
    d_k = Q.shape[-1]
    QKT = einsum(Q, K, "batch ... query_seq_len dk, batch ... key_seq_len dk -> batch ... query_seq_len key_seq_len")
    raw_scores = QKT/ (d_k ** 0.5)
    if mask is not None:
        zeros = t.zeros_like(raw_scores)
        raw_scores = raw_scores - zeros.masked_fill(~mask, t.inf)

    scores = softmax(raw_scores, dim=-1)
    return einsum(scores, V, "batch ... query_seq_len key_seq_len, batch ... key_seq_len dv -> batch ... query_seq_len dv ")


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device: t.device = None, dtype: t.dtype = None, theta: float | None = None, max_seq_len: int | None = None):
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if (max_seq_len is None and theta is not None) or (theta is None and max_seq_len is not None):
            raise ValueError("Need both theta and max_seq_len to implement RoPE")
        super().__init__()
        self.WQ = Linear(d_model, d_model, device=device, dtype=dtype)
        self.WK = Linear(d_model, d_model, device=device, dtype=dtype)
        self.WV = Linear(d_model, d_model, device=device, dtype=dtype)
        self.WO = Linear(d_model, d_model, device=device, dtype=dtype)
        self.num_heads = num_heads
        self.rope = None
        if max_seq_len is not None and theta is not None:
            self.rope = RoPE(theta, d_model // num_heads, max_seq_len, device=device)

    def forward(self, x: t.Tensor, token_positions: t.Tensor | None = None) -> t.Tensor:
        Q = rearrange(
            self.WQ(x),
            "batch seq (h dh) -> batch h seq dh",
            h = self.num_heads
        )
        if token_positions is not None:
            Q = self.rope(Q, token_positions)
        K = rearrange(
            self.WK(x),
            "batch seq (h dh) -> batch h seq dh",
            h=self.num_heads
        )
        if token_positions is not None:
            K = self.rope(K, token_positions)
        V = rearrange(
            self.WV(x),
            "batch seq (h dh) -> batch h seq dh",
            h=self.num_heads
        )
        seq_len = x.shape[1]
        mask = t.ones((seq_len, seq_len), device= x.device, dtype = x.dtype)
        causal_mask = t.tril(mask, diagonal = 0).to(dtype=bool)
        attention_heads = scaled_dot_product_attention(Q, K, V, causal_mask)
 
        return self.WO(
            rearrange(
                attention_heads,
                "batch nheads seq dh -> batch seq (nheads dh)"
            )
        )


        
        
        