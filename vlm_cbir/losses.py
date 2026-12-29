"""Contrastive objectives. All inputs are L2-normalised embeddings."""

import torch
import torch.nn.functional as F

MAX_SCALE = 100.0  # as in CLIP


def unicl_loss(img, txt, labels, logit_scale):
    """UniCL (Yang et al., CVPR 2022): every same-class pair is a positive.

    With unique labels in the batch this is exactly symmetric InfoNCE.
    """
    logits = logit_scale.exp().clamp(max=MAX_SCALE) * (img.float() @ txt.float().T)
    target = (labels[:, None] == labels[None, :]).float()
    target = target / target.sum(1, keepdim=True)  # symmetric mask: same for columns
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def infonce_loss(img, txt, logit_scale):
    """Symmetric CLIP loss: only the matching caption is a positive."""
    return unicl_loss(img, txt, torch.arange(len(img), device=img.device), logit_scale)


def proxy_loss(img, proxies, labels, logit_scale):
    """Normalised softmax over learnable class proxies: labels, no text at all."""
    scale = logit_scale.exp().clamp(max=MAX_SCALE)
    return F.cross_entropy(scale * (img.float() @ F.normalize(proxies, dim=-1).T), labels)
