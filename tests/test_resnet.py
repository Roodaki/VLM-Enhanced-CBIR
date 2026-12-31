"""ResNet-50 with CLIP's text encoder. Needs both models on disk; runs on the CPU."""

import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchvision

from vlm_cbir import convnext
from vlm_cbir.best_lr import best_lr, next_lr
from vlm_cbir.losses import same_side_loss, unicl_loss
from vlm_cbir.model import build_model, embed_images, embed_texts, tokenize


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model("cpu", dropout=0.0, image_model="resnet50")


def photos(n=4):
    return np.random.default_rng(0).integers(0, 256, (n, 3, 224, 224), dtype=np.uint8)


def gradients(m, scale, objective):
    m.train()
    m.zero_grad()
    img = embed_images(m, photos(), "cpu")
    y = torch.tensor([0, 0, 1, 1])
    if objective == "photoonly":
        loss = same_side_loss(img, y, scale)
    else:
        ids, mask = tokenize([f"class {c}" for c in y.tolist()])
        loss = unicl_loss(img, embed_texts(m, ids, mask, "cpu"), y, scale)
    loss.backward()
    return {n: None if p.grad is None else p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}


def test_starts_as_the_released_resnet(model):
    plain = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    plain.fc = torch.nn.Identity()
    x = torch.from_numpy(photos()).float() / 255
    x = (x - torch.tensor(convnext.MEAN).view(1, 3, 1, 1)) / torch.tensor(convnext.STD).view(1, 3, 1, 1)
    model[0].train()  # training mode must give the same values: fixed averages, no dropout
    with torch.no_grad():
        want = F.normalize(plain.eval()(x), dim=-1)
        torch.testing.assert_close(embed_images(model[0], photos(), "cpu"), want, atol=1e-5, rtol=1e-4)
    assert want.shape == (4, 2048)


def test_the_whole_resnet_learns_and_its_averages_stay(model):
    m, scale = model
    image = m.base_model.model.image
    before = {n: b.clone() for n, b in image.named_buffers()}
    for objective in ("classid", "photoonly"):
        g = gradients(m, scale, objective)
        side = {n: v for n, v in g.items() if ".image." in n}
        assert len(side) == len(list(image.parameters())) == 159
        assert all(v is not None and v.abs().sum() > 0 for v in side.values())
        text = [v for n, v in g.items() if "text_model" in n or "to_image" in n]
        assert all(v is None for v in text) == (objective == "photoonly")
    for n, b in image.named_buffers():
        assert torch.equal(b, before[n]), n


def test_saving_memory_changes_nothing(model):
    m, scale = model
    saved = gradients(m, scale, "photoonly")
    blocks = m.base_model.model.blocks()
    assert len(blocks) == 16
    patched = [b.__dict__.pop("forward") for b in blocks]
    normal = gradients(m, scale, "photoonly")
    for b, f in zip(blocks, patched):
        b.forward = f
    for n in (n for n in saved if saved[n] is not None):
        torch.testing.assert_close(saved[n], normal[n], atol=1e-5, rtol=1e-2)


def test_best_learning_rate(tmp_path):
    (tmp_path / "D").mkdir()
    for rate, score in (("1e-4", 0.5), ("3e-4", 0.7), ("1e-3", 0.6)):
        log = [{"val_map": score}, {"val_map": 0.1}]
        (tmp_path / "D" / f"classid_resnet50-{rate}_seed0.json").write_text(json.dumps({"log": log}))
    (tmp_path / "D" / "classid_convnext_seed0.json").write_text(json.dumps({"log": [{"val_map": 0.9}]}))
    assert best_lr("D", "classid", "resnet50", "1e-4", str(tmp_path)) == "3e-4"
    assert best_lr("none", "classid", "resnet50", "1e-4", str(tmp_path)) == "1e-4"


def test_learning_rate_search_ends_between_two_tested_neighbours(tmp_path):
    truth = {"3e-6": 0.5, "1e-5": 0.8, "3e-5": 0.7, "1e-4": 0.6, "3e-4": 0.4}
    (tmp_path / "D").mkdir()
    tried = []
    for _ in range(9):
        rate = next_lr("D", "classid", "m", "1e-4", str(tmp_path))
        if not rate:
            break
        tried.append(rate)
        (tmp_path / "D" / f"classid_m-{rate}_seed0.json").write_text(json.dumps({"log": [{"val_map": truth[rate]}]}))
    assert tried == ["1e-4", "3e-5", "1e-5", "3e-6"]
    assert best_lr("D", "classid", "m", "1e-4", str(tmp_path)) == "1e-5"
