"""CLIP with LoRA adapters, and embedding extraction."""

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import CLIPModel, CLIPTokenizerFast

from . import siglip

BASE_MODEL = "openai/clip-vit-base-patch32"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
INIT_LOGIT_SCALE = 2.659  # ln(1 / 0.07), CLIP's own starting value


TUNING = ("lora", "lora_vision", "projection", "full")  # and "full_image", SigLIP 2 only
PROJECTIONS = ["visual_projection", "text_projection"]


def build_model(
    device,
    tune="lora",
    rank=8,
    dropout=0.1,
    mlp=False,
    init_scale=INIT_LOGIT_SCALE,
    image_model=None,
    base_model=BASE_MODEL,
):
    """The base model with the requested trainable part. Returns (model, logit_scale)."""
    if base_model == siglip.NAME:
        if tune not in ("lora", "full_image") or mlp or image_model:
            raise ValueError("SigLIP 2 runs support tune=lora or full_image, without lora_mlp and image_model")
        return siglip.build(device, rank, dropout, init_scale, tune)
    if base_model != BASE_MODEL:
        raise ValueError(base_model)
    if image_model in ("convnext", "resnet50"):
        if tune != "lora" or mlp:
            raise ValueError(f"{image_model} runs support tune=lora without lora_mlp only")
        from .convnext import ConvNextWithText, build
        from .resnet import ResNetWithText

        kind = ConvNextWithText if image_model == "convnext" else ResNetWithText
        return build(device, BASE_MODEL, rank, dropout, init_scale, kind)
    if image_model is not None:
        raise ValueError(image_model)
    model = CLIPModel.from_pretrained(BASE_MODEL)
    if tune in ("lora", "lora_vision"):
        targets = ["q_proj", "k_proj", "v_proj", "out_proj"] + (["fc1", "fc2"] if mlp else [])
        if tune == "lora":
            targets += PROJECTIONS
        else:  # a string is matched as a regular expression over full module names
            targets = rf".*vision_model.*\.({'|'.join(targets)})|visual_projection"
        config = LoraConfig(
            r=rank, lora_alpha=rank, lora_dropout=dropout, bias="none", target_modules=targets
        )
        model = get_peft_model(model, config).to(device)
        scale = model.base_model.model.logit_scale
    elif tune in ("projection", "full"):
        for name, p in model.named_parameters():
            p.requires_grad = tune == "full" or name.split(".")[0] in PROJECTIONS
        if tune == "full":  # same gradients, less memory: needed to fit 4 GB
            model.gradient_checkpointing_enable({"use_reentrant": False})
        model, scale = model.to(device), model.logit_scale
    else:
        raise ValueError(tune)
    # PEFT freezes the temperature. Unfreeze it and restart from CLIP's initial value.
    scale.requires_grad = True
    with torch.no_grad():
        scale.fill_(init_scale)
    return model, scale


def augment(x):
    """Random resized crop (60 to 100% of the area) and horizontal flip, per image."""
    n = len(x)
    side = torch.empty(n, device=x.device).uniform_(0.6, 1).sqrt()
    shift = (torch.rand(n, 2, device=x.device) * 2 - 1) * (1 - side)[:, None]
    flip = torch.randint(0, 2, (n,), device=x.device) * 2 - 1
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = side * flip, side, shift
    return F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)


def tokenize(captions, base_model=BASE_MODEL):
    if base_model == siglip.NAME:
        return siglip.tokenize(captions)
    tok = CLIPTokenizerFast.from_pretrained(BASE_MODEL)
    out = tok(
        captions, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    return out["input_ids"], out["attention_mask"]


def _embeds(out):
    # transformers >= 5 returns an output object, older versions a tensor
    return F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)


def embed_images(model, uint8_batch, device, train_aug=False):
    x = torch.from_numpy(np.ascontiguousarray(uint8_batch)).to(device).float() / 255
    if train_aug:
        x = augment(x)
    # every image model has its own normalisation; CLIP's is the default
    mean = torch.tensor(getattr(model, "mean", MEAN), device=device).view(1, 3, 1, 1)
    std = torch.tensor(getattr(model, "std", STD), device=device).view(1, 3, 1, 1)
    return _embeds(model.get_image_features(pixel_values=(x - mean) / std))


def embed_texts(model, ids, mask, device):
    n = int(mask.sum(1).max())  # drop columns that are padding for the whole batch
    return _embeds(
        model.get_text_features(
            input_ids=ids[:, :n].to(device), attention_mask=mask[:, :n].to(device)
        )
    )


@torch.no_grad()
def extract(model, images, tokens, indices, device, batch=128, text=True):
    """Return (image, text) embeddings as float32 arrays; text is None if skipped."""
    model.eval()
    img, txt = [], []
    for i in range(0, len(indices), batch):
        idx = indices[i : i + batch]
        with torch.amp.autocast(device, enabled=device == "cuda"):
            img.append(embed_images(model, images[idx], device).float().cpu())
            if text:
                t = torch.as_tensor(idx)
                txt.append(
                    embed_texts(model, tokens[0][t], tokens[1][t], device).float().cpu()
                )
    return torch.cat(img).numpy(), torch.cat(txt).numpy() if text else None


@torch.no_grad()
def extract_texts(model, tokens, indices, device, batch=128):
    """Text embeddings only, as a float32 array."""
    model.eval()
    out = []
    for i in range(0, len(indices), batch):
        t = torch.as_tensor(indices[i : i + batch])
        with torch.amp.autocast(device, enabled=device == "cuda"):
            out.append(embed_texts(model, tokens[0][t], tokens[1][t], device).float().cpu())
    return torch.cat(out).numpy()
