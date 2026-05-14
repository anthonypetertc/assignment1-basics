import torch as t
from torch import nn
import numpy as np
import os
import typing

def data_loader(x: np.ndarray, batch_size: int, context_len: int, device: t.device) -> tuple[t.Tensor, t.Tensor]:
        max_idx = len(x) - context_len
        train_starts = np.random.randint(0, max_idx, (batch_size,))
        test_starts = train_starts +1

        offsets = np.arange(context_len)
        train_indices = train_starts.reshape(-1, 1) + offsets
        test_indices = test_starts.reshape(-1, 1) + offsets

        train = t.from_numpy(np.stack(x[train_indices])).to(device).to(t.long)
        test = t.from_numpy(np.stack(x[test_indices])).to(device).to(t.long)
        return train, test


def save_checkpoint(model: nn.Module, optimiser: t.optim.Optimizer, iteration: int, out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]):
        obj = {
                "model_state": model.state_dict(),
                "optim_state": optimiser.state_dict(),
                "iter": iteration
        }
        t.save(obj, out)
    

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes], model: nn.Module, optimiser: t.optim.Optimizer):
        obj = t.load(src)
        model.load_state_dict(obj["model_state"])
        optimiser.load_state_dict(obj["optim_state"])
        iteration = obj["iter"]
        return model, optimiser, iteration