import torch as t
from torch import nn


def softmax(tensor: t.Tensor, dim: int):
    tensor = tensor - t.max(tensor, dim=dim, keepdim=True).values
    return t.exp(tensor) / t.sum(t.exp(tensor), dim=dim, keepdim=True)