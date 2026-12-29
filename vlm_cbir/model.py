"""CLIP with LoRA adapters, and embedding extraction."""

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import CLIPModel, CLIPTokenizerFast

BASE_MODEL = "openai/clip-vit-base-patch32"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
INIT_LOGIT_SCALE = 2.659  # ln(1 / 0.07), CLIP's own starting value


def build_model(device, rank=8, dropout=0.1):
    model = CLIPModel.from_pretrained(BASE_MODEL)
    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "visual_projection",
            "text_projection",
        ],
    )
    model = get_peft_model(model, config).to(device)
    # PEFT freezes the temperature. Unfreeze it and restart from CLIP's initial value.
    scale = model.base_model.model.logit_scale
    scale.requires_grad = True
    with torch.no_grad():
        scale.fill_(INIT_LOGIT_SCALE)
    return model, scale


def tokenize(captions):
    tok = CLIPTokenizerFast.from_pretrained(BASE_MODEL)
    out = tok(
        captions, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
    )
    return out["input_ids"], out["attention_mask"]


def _embeds(out):
    # transformers >= 5 returns an output object, older versions a tensor
    return F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)


def embed_images(model, uint8_batch, device):
    x = torch.from_numpy(np.ascontiguousarray(uint8_batch)).to(device).float() / 255
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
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
