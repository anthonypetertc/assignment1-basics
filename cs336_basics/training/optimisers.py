import torch as t
from torch.optim import Optimizer
from typing import Optional, Callable, Iterable
import math

class AdamW(Optimizer):
    def __init__(self, params, lr: float = 0.1, betas: tuple[float, float] = (0.9, 0.999), weight_decay: float = 1e-3, eps: float = 1e-6):
        if betas[0] < 0:
            raise ValueError(f"Invalid value for beta1: {betas[0]}")
        if betas[1] < 0:
            raise ValueError(f"Invalid value for beta2: {betas[1]}")
        if lr < 0:
            raise ValueError(f"Invalid value for alpha: {lr}")
        if weight_decay < 0:
            raise ValueError(f"Invalid value for weight_scedule: {weight_decay}")
        
        defaults = {
            "beta1": betas[0],
            "beta2": betas[1],
            "alpha": lr,
            "weight_schedule": weight_decay,
            "eps": eps
        }
        super().__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            alpha = group["alpha"]
            weight_schedule = group["weight_schedule"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    m = t.zeros_like(p)
                    v = t.zeros_like(p)
                    state["m"] = m
                    state["v"] = v
                m = state["m"]
                v = state["v"]
                t_step = state.get("t", 1)
                grad = p.grad.data
                alphat = alpha * math.sqrt((1 - beta2 ** t_step)) / (1 - beta1 ** t_step)
                p.data -= alpha * weight_schedule * p.data
                m.mul_(beta1).add_((1-beta1) * grad)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                p.data -= alphat * (m / (t.sqrt(v) + eps))
                state["t"] = t_step + 1 # Increment iteration number.
        return loss


def cosine_learning_rate_schedule(it: int, amax: float, amin: float, Tw: float, Tc: float) -> float:
    if it < Tw:
        return (it/Tw) * amax
    if Tw <= it <= Tc:
        return amin + 0.5 * (1 + math.cos((it - Tw) * math.pi /(Tc - Tw))) * (amax - amin)
    if Tc < it:
        return amin


def clip_gradients(parameters: Iterable[t.nn.Parameter], max_norm: float):
    eps = 10 ** -6
    vec_norm = compute_grad_norm(parameters)
    if vec_norm > max_norm:
        for param in parameters:
            if param.requires_grad:
                param.grad *= max_norm / (vec_norm + eps)


def compute_grad_norm(parameters: Iterable[t.nn.Parameter]):
    params = [param for param in parameters if param.grad is not None]
    if len(params) == 0:
        return 0.0
    
    device = params[0].device
    total_norm = t.tensor(0.0, device=device)
    for param in params:
            total_norm += t.norm(param.grad) ** 2
    
    return (total_norm ** 0.5).item()