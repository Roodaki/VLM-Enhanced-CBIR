"""Old (Llama 4 Scout, prompt v5) against new (Qwen3-VL-8B, prompt sentences) captions: python new_captions.py

Validation images, models as released, no training, CPU. As announced in kaggle/score_prompts.py
(rule 6), this reports the size of the gain on images that played no part in choosing the prompt.
Score: mAP of the summed photo and caption vectors, averaged over the text weights 0.2 to 0.5, so
no weight is picked. The new captions are used whatever comes out: that was decided before.
"""

import os
import sys

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer, SiglipModel

sys.path.insert(0, os.getcwd())
from vlm_cbir import data, siglip  # noqa: E402
from vlm_cbir.report import bootstrap  # noqa: E402

torch.set_num_threads(6)
CLIP = "openai/clip-vit-base-patch32"
clip, clip_tok = CLIPModel.from_pretrained(CLIP).eval(), CLIPTokenizer.from_pretrained(CLIP)
sig = SiglipModel.from_pretrained(siglip.NAME, revision=siglip.REVISION, dtype=torch.float32).eval()


def encode(model, texts):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 50):
            if model == "CLIP":
                z = clip.get_text_features(**clip_tok(texts[i : i + 50], return_tensors="pt", padding=True, truncation=True, max_length=77))
            else:
                ids, mask = siglip.tokenize(texts[i : i + 50])
                z = sig.get_text_features(input_ids=ids, attention_mask=mask)
            out.append(z if torch.is_tensor(z) else z.pooler_output)
    return unit(torch.cat(out).numpy())


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def ap(x, y):
    s = unit(x) @ unit(x).T
    np.fill_diagonal(s, -np.inf)
    hit = (y[np.argsort(-s, 1)[:, :-1]] == y[:, None]).astype(float)
    return (hit * np.cumsum(hit, 1) / np.arange(1, hit.shape[1] + 1)).sum(1) / hit.sum(1)


def fused(v, t, y):
    return np.mean([ap((1 - w) * v + w * t, y) for w in (0.2, 0.3, 0.4, 0.5)], axis=0)


def line(name, d, y):
    lo, hi = bootstrap(d, y, 2000)
    print(f"  {name}: {100 * d.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]", flush=True)


for D in ("Corel-10K", "GHIM-10K"):
    old, new = data.load_items(D), data.load_items(D, captions="qwen")
    val = data.load_split(D, old)["val"]
    y = old.labels[val]
    wrong = np.random.default_rng(1).permutation(len(val))
    for model, tag in (("CLIP", ""), ("SigLIP 2", "_siglip2")):
        saved = np.load(f"output/embeddings/{D}/zeroshot{tag}_seed0.npz")
        v = unit(saved["img"][val])
        a, b = (encode(model, [x.captions[i] for i in val]) for x in (old, new))
        same = float((a * unit(saved["txt"][val])).sum(1).min())
        assert same > 0.99, f"old captions do not reproduce the saved vectors: {same}"
        fa, fb = fused(v, a, y), fused(v, b, y)
        print(f"{D}, {model}: photos {100 * ap(v, y).mean():.1f}; captions old {100 * ap(a, y).mean():.1f}, new {100 * ap(b, y).mean():.1f}; "
              f"both old {100 * fa.mean():.1f}, new {100 * fb.mean():.1f}, new captions of the wrong photos {100 * fused(v, b[wrong], y).mean():.1f}")
        line("captions only, new minus old", ap(b, y) - ap(a, y), y)
        line("photos and captions, new minus old", fb - fa, y)
        line("new captions, gain over photos only", fb - ap(v, y), y)
