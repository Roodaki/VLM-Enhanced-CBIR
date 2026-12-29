"""The two-part loss and the split with unseen classes."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vlm_cbir import data, losses


def grads(detach):
    torch.manual_seed(0)
    img, cls, cap = (torch.randn(12, 16, requires_grad=True) for _ in range(3))
    y = torch.arange(12) % 4
    scale = torch.tensor(2.659)
    n = lambda x: F.normalize(x, dim=-1)
    both = losses.two_part_loss(n(img), n(cls), n(cap), y, scale, detach)
    labels_only = losses.unicl_loss(n(img), n(cls), y, scale)
    g = torch.autograd.grad(both, (img, cls, cap), retain_graph=True)
    return g, torch.autograd.grad(labels_only, img)[0]


def test_captions_do_not_reach_the_image_encoder():
    (img, cls, cap), labels_only = grads(detach=True)
    torch.testing.assert_close(img, labels_only)
    assert cap.abs().sum() > 0 and cls.abs().sum() > 0


def test_control_lets_captions_reach_the_image_encoder():
    (img, _, _), labels_only = grads(detach=False)
    assert (img - labels_only).abs().max() > 1e-3


@pytest.mark.parametrize("n", [100, 256])
def test_unseen_split_shares_no_class(n):
    labels = np.repeat(np.arange(n), 5)
    s = data.make_unseen_split(labels)
    sides = [set(labels[s[k]]) for k in ("train", "val", "test")]
    assert not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])
    assert sorted(sum(s.values(), [])) == list(range(len(labels)))
    assert len(sides[1]) == len(sides[2]) == round(0.2 * n)
