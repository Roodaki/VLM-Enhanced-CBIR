"""ConvNeXt image encoder next to CLIP's text encoder, in ConvNeXt's own embedding space.

Photos keep ConvNeXt's native 1,024 values. Captions go through CLIP's text encoder and one new
linear layer that starts as a random rotation. So before training, photo-photo similarities are
exactly ConvNeXt's and caption-caption similarities are exactly CLIP's.
"""

import timm
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint
from transformers import CLIPModel

NAME = "convnext_base.fb_in22k_ft_in1k"
REVISION = "67758fcbcf9f007ec7630bf8636b74a8f24e52a0"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ConvNextWithText(torch.nn.Module):
    mean, std = MEAN, STD
    image_adapters = r"image\..*\.mlp\.fc[12]|"  # LoRA layers of the photo side; "" if none

    def __init__(self, clip_name):
        super().__init__()
        self.image = self.load_image()
        clip = CLIPModel.from_pretrained(clip_name)
        self.text_model, self.text_projection = clip.text_model, clip.text_projection
        self.logit_scale = clip.logit_scale
        self.to_image = torch.nn.Linear(self.text_projection.out_features, self.image.num_features, bias=False)
        torch.nn.init.orthogonal_(self.to_image.weight)

    def load_image(self):
        image = timm.create_model(NAME, pretrained=False, num_classes=0)
        weights = load_file(hf_hub_download(f"timm/{NAME}", "model.safetensors", revision=REVISION))
        left = image.load_state_dict(weights, strict=False)
        if left.missing_keys or any("head.fc" not in k for k in left.unexpected_keys):
            raise RuntimeError(f"ConvNeXt weights do not fit: {left}")
        return image

    def blocks(self):
        return [b for stage in self.image.stages for b in stage.blocks]

    def get_image_features(self, pixel_values):
        return self.image(pixel_values)

    def get_text_features(self, input_ids, attention_mask):
        x = self.text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return self.to_image(self.text_projection(x))

    def save_memory(self):
        """Recompute each block in the backward pass. timm's own switch uses the older kind of
        checkpointing, which gives no gradient to the first blocks when their input needs none."""
        for block in self.blocks():
            plain = block.forward
            block.forward = lambda x, f=plain: (
                checkpoint(f, x, use_reentrant=False) if torch.is_grad_enabled() else f(x)
            )


def build(device, clip_name, rank, dropout, init_scale, kind=ConvNextWithText):
    """Return (model, logit_scale). Trained: LoRA on both sides, the new layer, the temperature.

    A kind without image_adapters has its whole photo side trained instead.
    """
    model = kind(clip_name)
    model.save_memory()
    config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        lora_dropout=dropout,
        bias="none",
        target_modules=kind.image_adapters + r"text_model\..*\.(q_proj|k_proj|v_proj|out_proj)|text_projection",
    )
    model = get_peft_model(model, config).to(device)
    base = model.base_model.model
    base.to_image.weight.requires_grad = True
    if not kind.image_adapters:
        base.image.requires_grad_(True)
    base.logit_scale.requires_grad = True
    with torch.no_grad():
        base.logit_scale.fill_(init_scale)
    return model, base.logit_scale
