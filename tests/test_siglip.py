"""SigLIP 2, the main model. Needs its weights on disk."""

import gc

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from vlm_cbir import siglip
from vlm_cbir.losses import unicl_loss
from vlm_cbir.model import build_model, embed_images, embed_texts, tokenize

TEXTS = ["A red Sports car", "two elephants near water", "a snowy mountain", "class 17"]


def photos(n=2):
    return np.random.default_rng(0).integers(0, 256, (n, 3, 224, 224), dtype=np.uint8)


@pytest.fixture(scope="module")
def released():
    """Embeddings of the released model with its own preprocessing, computed before ours is built."""
    from transformers import AutoImageProcessor, AutoTokenizer, SiglipModel

    at = dict(pretrained_model_name_or_path=siglip.NAME, revision=siglip.REVISION)
    plain = SiglipModel.from_pretrained(**at, dtype=torch.float32).eval()
    x = AutoImageProcessor.from_pretrained(**at)([Image.fromarray(p.transpose(1, 2, 0)) for p in photos()], return_tensors="pt")
    ids = AutoTokenizer.from_pretrained(**at)([t.lower() for t in TEXTS], padding="max_length", max_length=64, return_tensors="pt")
    with torch.no_grad():
        out = plain(pixel_values=x["pixel_values"], input_ids=ids["input_ids"])
    result = out.image_embeds.clone(), out.text_embeds.clone()
    del plain, out
    gc.collect()  # two copies at once would need 3 GB
    return result


@pytest.fixture(scope="module")
def model(released):
    torch.manual_seed(0)
    return build_model("cpu", dropout=0.0, base_model=siglip.NAME)


def test_starts_as_the_released_model(model, released):
    m = model[0].eval()
    ids, mask = tokenize(TEXTS, siglip.NAME)
    with torch.no_grad():
        torch.testing.assert_close(embed_images(m, photos(), "cpu"), released[0], atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(embed_texts(m, ids, mask, "cpu"), released[1], atol=1e-4, rtol=1e-3)
        # failure control: trimming the padding, as CLIP allows, must give other embeddings
        short = mask * (torch.arange(64) < 12)
        assert (embed_texts(m, ids, short, "cpu") * released[1]).sum(1).max() < 0.99


def gradients(m, scale, detach=False):
    m.train()
    m.zero_grad()
    ids, mask = tokenize(TEXTS[:2], siglip.NAME)
    img = embed_images(m, photos(), "cpu")
    unicl_loss(img.detach() if detach else img, embed_texts(m, ids, mask, "cpu"), torch.arange(2), scale).backward()
    return {n: None if p.grad is None else p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}


def test_every_adapter_learns_and_saving_memory_changes_nothing(model):
    m, scale = model
    saved = gradients(m, scale)
    adapters = [n for n in saved if "lora_B" in n]  # B starts at 0, so only B has a gradient at first
    assert len(adapters) == 12 * 4 * 2 + 3
    assert all(saved[n] is not None and saved[n].abs().sum() > 0 for n in adapters)
    m.base_model.model.gradient_checkpointing_disable()
    normal = gradients(m, scale)
    m.base_model.model.gradient_checkpointing_enable({"use_reentrant": False})
    for n in saved:
        torch.testing.assert_close(saved[n], normal[n], atol=1e-5, rtol=1e-2)


def test_fixed_photos_leave_the_image_side_untouched(model):
    g = gradients(*model, detach=True)
    assert all(v is None or v.abs().sum() == 0 for n, v in g.items() if "vision_model" in n)
    assert any(v is not None and v.abs().sum() > 0 for n, v in g.items() if "text_model" in n)


def test_only_adapters_and_the_temperature_are_trained(model):
    names = [n for n, p in model[0].named_parameters() if p.requires_grad]
    assert [n for n in names if "lora_" not in n] == ["base_model.model.logit_scale"]
    assert not any("head.attention" in n for n in names)


def test_other_settings_are_refused():
    with pytest.raises(ValueError):
        build_model("cpu", tune="full", base_model=siglip.NAME)
    with pytest.raises(ValueError):
        build_model("cpu", base_model="unknown/model")
