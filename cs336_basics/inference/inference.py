
import torch as t
from typing import Iterable
from cs336_basics.architecture.transformer import TransformerLM
from cs336_basics.architecture.softmax import softmax


def generate_output(prompt: t.Tensor, model: TransformerLM, special_tokens: Iterable[int], maxiter: int = 100, tau: float = 1., p: float = 1.):
    output = []
    for _ in range(maxiter):
        raw_logits = model(prompt)
        raw_logits = raw_logits[:, -1, :]
        probs = softmax(raw_logits / tau, dim=-1)
        probs = nucleus_sampling(probs, p)
        sample = t.multinomial(probs, 1)
        output.append(sample.item())
        prompt = t.cat([prompt, sample], dim=1)
        if sample.item() in special_tokens:
            break
    
    return output




def nucleus_sampling(probs: t.Tensor, p: float):
    sorted_vals, indices = t.sort(probs, descending=True)
    summed_vals = t.cumsum(sorted_vals, dim=-1)
    vals_to_keep = t.searchsorted(summed_vals, t.tensor([[p]], device=probs.device)).item()
    probs[0, indices[0, vals_to_keep+1:]] = 0
    return probs / t.sum(probs)
    
