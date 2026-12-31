"""SigLIP 2, the main multimodal model: LoRA on both sides, or the whole image side trained."""

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, SiglipModel

NAME = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
MEAN = STD = (0.5, 0.5, 0.5)
LENGTH = 64
# Attention layers as in the CLIP runs, plus the last layers of both sides, which stand in for
# CLIP's projections. The pooling attention of the image side is left out on purpose: PyTorch reads
# its weights directly, so an adapter there would be ignored without any error.
TARGETS = (
    r".*\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"
    r"|text_model\.head|vision_model\.head\.mlp\.fc[12]"
)
TEXT_TARGETS = r"text_model\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)|text_model\.head"


def tokenize(texts):
    """Lower case and always 64 long, as in pretraining. The model reads its answer from the last
    position, padding included, so the mask is all ones and nothing may be trimmed."""
    tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
    ids = tok(
        [t.lower() for t in texts], padding="max_length", truncation=True, max_length=LENGTH, return_tensors="pt"
    )["input_ids"]
    return ids, torch.ones_like(ids)


def build(device, rank, dropout, init_scale, tune="lora"):
    """Return (model, logit_scale). Trained: LoRA on both sides and the temperature.

    tune="full_image": every weight of the image side instead of its LoRA, as for ResNet-50. The text
    side keeps the same LoRA: all of its 280 M values would not fit 4 GB.
    """
    model = SiglipModel.from_pretrained(NAME, revision=REVISION, dtype=torch.float32)
    model.mean, model.std = MEAN, STD
    model.gradient_checkpointing_enable({"use_reentrant": False})  # needed to fit 4 GB
    full_image = tune == "full_image"
    targets = TEXT_TARGETS if full_image else TARGETS
    config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=dropout, bias="none", target_modules=targets)
    model = get_peft_model(model, config).to(device)
    if full_image:
        model.base_model.model.vision_model.requires_grad_(True)
        # The 197 M frozen word vectors take 0.8 GB; looked up in normal memory they give the same values.
        words = model.base_model.model.text_model.embeddings.token_embedding.to("cpu")
        words.register_forward_pre_hook(lambda _, args: (args[0].cpu(),))
        words.register_forward_hook(lambda _, args, out: out.to(device))
    scale = model.base_model.model.logit_scale
    scale.requires_grad = True
    with torch.no_grad():
        scale.fill_(init_scale)
    return model, scale
