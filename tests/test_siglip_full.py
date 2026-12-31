"""SigLIP 2 with its whole image side trained. Needs its weights on disk; runs on the CPU."""

import gc

import numpy as np
import pytest
import torch

from vlm_cbir import siglip
from vlm_cbir.losses import unicl_loss
from vlm_cbir.model import build_model, embed_images, embed_texts, tokenize

TEXTS = ["A red Sports car", "two elephants near water"]


def photos():
    return np.random.default_rng(0).integers(0, 256, (2, 3, 224, 224), dtype=np.uint8)


def embeddings(m):
    ids, mask = tokenize(TEXTS, siglip.NAME)
    with torch.no_grad():
        return embed_images(m, photos(), "cpu"), embed_texts(m, ids, mask, "cpu")


@pytest.fixture(scope="module")
def lora():
    """Embeddings of the LoRA setting, computed first: two models at once would need 3 GB."""
    result = embeddings(build_model("cpu", dropout=0.0, base_model=siglip.NAME)[0].eval())
    gc.collect()
    return result


@pytest.fixture(scope="module")
def model(lora):
    torch.manual_seed(0)
    return build_model("cpu", tune="full_image", dropout=0.0, base_model=siglip.NAME)


def test_starts_as_the_lora_setting(model, lora):
    for a, b in zip(embeddings(model[0].eval()), lora):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_what_is_trained(model):
    m = model[0]
    names = {n: p.numel() for n, p in m.named_parameters() if p.requires_grad}
    image = {n for n in names if "vision_model" in n}
    assert image == {n for n, _ in m.named_parameters() if "vision_model" in n}
    assert not any("lora_" in n for n in image)
    text = set(names) - image - {"base_model.model.logit_scale"}
    assert len(text) == 2 * (12 * 4 + 1) and all("lora_" in n and "text_model" in n for n in text)
    assert 85e6 < sum(names[n] for n in image) < 100e6


def test_every_image_weight_learns_and_one_step_moves_only_what_may_move(model):
    m, scale = model
    ids, mask = tokenize(TEXTS, siglip.NAME)
    before = embeddings(m.eval())
    frozen = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad and "token_embedding" not in n}
    m.train()
    loss = unicl_loss(embed_images(m, photos(), "cpu"), embed_texts(m, ids, mask, "cpu"), torch.arange(2), scale)
    loss.backward()
    for n, p in m.named_parameters():
        if "vision_model" in n:
            assert p.grad is not None and p.grad.abs().sum() > 0, n
    trained = [p for p in m.parameters() if p.requires_grad]
    torch.optim.SGD(trained, lr=1e-2).step()
    after = embeddings(m.eval())
    assert not torch.allclose(before[0], after[0], atol=1e-4)
    for n, p in m.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
