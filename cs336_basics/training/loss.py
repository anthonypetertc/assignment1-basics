import torch as t


def cross_entropy_loss(preds: t.Tensor, target: t.Tensor) -> t.Tensor:
    positions = t.arange(0, preds.shape[0])
    pred_logits = preds[positions, target]
    return t.mean(-pred_logits +  t.max(preds, dim=-1).values + t.log(t.sum(t.exp(preds - t.max(preds, dim=-1, keepdim=True).values), dim=-1)))

    