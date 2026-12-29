"""Trainable parts and augmentation. Needs the CLIP weights (cached after first use)."""

import pytest
import torch

from vlm_cbir.model import build_model, augment


def trainable(tune, **kw):
    model, scale = build_model("cpu", tune, **kw)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("logit_scale" in n for n in names) and abs(scale.item() - 2.659) < 1e-5
    return {n for n in names if "logit_scale" not in n}, model


def test_lora_touches_both_encoders_and_only_adapters():
    names, _ = trainable("lora")
    assert all("lora_" in n for n in names)
    assert any("vision_model" in n for n in names) and any("text_model" in n for n in names)
    assert not any("fc1" in n for n in names)
    assert any("fc1" in n for n in trainable("lora", mlp=True)[0])


def test_vision_lora_leaves_text_encoder_frozen():
    names, _ = trainable("lora_vision")
    assert any("vision_model" in n for n in names) and any("visual_projection" in n for n in names)
    assert not any("text" in n for n in names)


def test_projection_and_full():
    assert trainable("projection")[0] == {"visual_projection.weight", "text_projection.weight"}
    names, model = trainable("full")
    assert len(names) == len(list(model.parameters())) - 1


@pytest.mark.parametrize("seed", range(3))
def test_augment_keeps_shape_range_and_varies_per_image(seed):
    torch.manual_seed(seed)
    ramp = torch.linspace(0, 1, 224).expand(8, 3, 224, 224)
    out = augment(ramp)
    assert out.shape == ramp.shape and out.min() >= 0 and out.max() <= 1
    row = out[:, 0, 112]
    span = (row[:, -1] - row[:, 0]).abs()
    assert (span > 0.7).all() and (span <= 1).all()  # sqrt(0.6) = 0.77 of the width
    assert span.std() > 0.01
