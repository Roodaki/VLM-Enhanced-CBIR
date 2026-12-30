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


def two_part_loss(img, class_txt, caption_txt, labels, logit_scale, detach=True):
    """Labels teach the image encoder, captions teach the text encoder.

    The image encoder is pulled to one fixed text per class. Captions are aligned to the image
    embeddings, which are treated as constants, so caption wording cannot disturb them.
    detach=False is the control in which captions also train the image encoder.
    """
    target = img.detach() if detach else img
    return unicl_loss(img, class_txt, labels, logit_scale) + unicl_loss(target, caption_txt, labels, logit_scale)


def same_side_loss(x, labels, logit_scale):
    """Photos with photos, or texts with texts: same-class items are positives, never the item itself.

    Supervised contrastive loss (Khosla et al., 2020). Items without a partner in the batch are skipped.
    """
    itself = torch.eye(len(x), dtype=torch.bool, device=x.device)
    logits = logit_scale.exp().clamp(max=MAX_SCALE) * (x.float() @ x.float().T)
    log_p = F.log_softmax(logits.masked_fill(itself, -1e4), dim=1)
    positive = ((labels[:, None] == labels[None, :]) & ~itself).float()
    count = positive.sum(1)
    per_item = -(positive * log_p).sum(1) / count.clamp(min=1)
    return per_item.sum() / (count > 0).sum().clamp(min=1)


def four_way_loss(img, txt, labels, logit_scale):
    """Mean of photo-to-text, text-to-photo, photo-to-photo and text-to-text, all with class labels."""
    across = 2 * unicl_loss(img, txt, labels, logit_scale)
    return (across + same_side_loss(img, labels, logit_scale) + same_side_loss(txt, labels, logit_scale)) / 4


def infonce_loss(img, txt, logit_scale):
    """Symmetric CLIP loss: only the matching caption is a positive."""
    return unicl_loss(img, txt, torch.arange(len(img), device=img.device), logit_scale)


def proxy_loss(img, proxies, labels, logit_scale):
    """Normalised softmax over learnable class proxies: labels, no text at all."""
    scale = logit_scale.exp().clamp(max=MAX_SCALE)
    return F.cross_entropy(scale * (img.float() @ F.normalize(proxies, dim=-1).T), labels)
