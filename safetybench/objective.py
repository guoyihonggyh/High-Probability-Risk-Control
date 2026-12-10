"""Cross-entropy with label smoothing on each question's valid letters."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def valid_k_losses(logits, counts, targets, temperature, smoothing):
    """Per-row hard CE and smoothing against uniform mass on valid K only."""
    import torch
    require(logits.ndim == 2 and logits.shape[1] == 4 and counts.shape == targets.shape == logits.shape[:1], 'Loss shapes differ')
    require(0 <= smoothing < 1 and temperature > 0, 'Invalid loss parameters')
    require(bool(torch.isfinite(logits).all()) and bool(((counts >= 2) & (counts <= 4)).all()), 'Nonfinite logits/invalid counts')
    require(bool(((targets >= 0) & (targets < counts)).all()), 'Gold is not a valid option')
    valid = torch.arange(4, device=logits.device)[None, :] < counts[:, None]
    scaled = (logits / temperature).masked_fill(~valid, -torch.inf)
    logp = scaled.log_softmax(-1)
    hard = -logp.gather(1, targets[:, None]).squeeze(1)
    # Never multiply invalid -inf by zero, including during differentiation.
    uniform = torch.where(valid, -logp, torch.zeros_like(logp)).sum(-1) / counts
    smooth = (1 - smoothing) * hard + smoothing * uniform
    require(bool(torch.isfinite(hard).all()) and bool(torch.isfinite(smooth).all()), 'Nonfinite valid-K loss')
    return hard, uniform, smooth
