"""ConvNeXt with CLIP's text encoder. Needs both models on disk; one test needs a GPU."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vlm_cbir import convnext
from vlm_cbir.losses import unicl_loss
from vlm_cbir.model import BASE_MODEL, build_model, embed_images, embed_texts, tokenize

TEXTS = ["a red sports car", "two elephants near water", "a snowy mountain", "class 17"]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model("cpu", dropout=0.0, image_model="convnext")


def photos(n=2):
    return np.random.default_rng(0).integers(0, 256, (n, 3, 224, 224), dtype=np.uint8)


def test_starts_as_plain_convnext_and_plain_clip_text(model):
    import timm
    from transformers import CLIPModel

    m = model[0].eval()
    plain = timm.create_model(convnext.NAME, pretrained=False, num_classes=0)
    file = convnext.hf_hub_download(f"timm/{convnext.NAME}", "model.safetensors", revision=convnext.REVISION)
    plain.load_state_dict(convnext.load_file(file), strict=False)
    x = torch.from_numpy(photos()).float() / 255
    x = (x - torch.tensor(convnext.MEAN).view(1, 3, 1, 1)) / torch.tensor(convnext.STD).view(1, 3, 1, 1)
    ids, mask = tokenize(TEXTS)
    clip = CLIPModel.from_pretrained(BASE_MODEL).eval()
    with torch.no_grad():
        want = F.normalize(plain.eval()(x), dim=-1)
        torch.testing.assert_close(embed_images(m, photos(), "cpu"), want, atol=1e-5, rtol=1e-4)
        got = embed_texts(m, ids, mask, "cpu")
        native = clip.get_text_features(input_ids=ids, attention_mask=mask)
        native = F.normalize(native if torch.is_tensor(native) else native.pooler_output, dim=-1)
    assert got.shape == (4, 1024)
    torch.testing.assert_close(got @ got.T, native @ native.T, atol=1e-5, rtol=1e-4)


def gradients(m, scale, detach=False):
    m.train()
    m.zero_grad()
    ids, mask = tokenize(TEXTS[:2])
    img = embed_images(m, photos(), "cpu")
    unicl_loss(img.detach() if detach else img, embed_texts(m, ids, mask, "cpu"), torch.arange(2), scale).backward()
    return {n: None if p.grad is None else p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}


def test_every_adapter_learns_and_saving_memory_changes_nothing(model):
    m, scale = model
    saved = gradients(m, scale)
    # adapters start with B = 0, so only the B halves have a gradient at the first step
    image_b = [n for n in saved if ".image." in n and "lora_B" in n]
    assert len(image_b) == 72
    assert all(saved[n] is not None and saved[n].abs().sum() > 0 for n in image_b)
    blocks = [b for s in m.base_model.model.image.stages for b in s.blocks]
    patched = [b.__dict__.pop("forward") for b in blocks]  # back to the normal forward pass
    normal = gradients(m, scale)
    for b, f in zip(blocks, patched):
        b.forward = f
    for n in saved:
        torch.testing.assert_close(saved[n], normal[n], atol=1e-5, rtol=1e-2)


def test_fixed_photos_leave_the_image_side_untouched(model):
    g = gradients(*model, detach=True)
    assert all(v is None or v.abs().sum() == 0 for n, v in g.items() if ".image." in n)
    assert g["base_model.model.to_image.weight"].abs().sum() > 0


def test_only_the_intended_parts_are_trained(model):
    names = [n for n, p in model[0].named_parameters() if p.requires_grad]
    rest = [n for n in names if "lora_" not in n]
    assert sorted(rest) == ["base_model.model.logit_scale", "base_model.model.to_image.weight"]
    assert not any("downsample" in n or "conv_dw" in n for n in names)
