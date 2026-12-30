"""The prompt test again with SigLIP 2, the main model since 2026-12-30: python prompts_siglip2.py

Written after new_captions.py showed the new captions behind the old ones with untrained SigLIP 2,
and before any score of this file. Pilot training images only, same score and intervals as
kaggle/score_prompts.py, whose choice was made with CLIP.
Rule: if another main prompt beats "sentences" with the 95% interval above zero, the choice of
prompt depends on the encoder, and that is reported whatever is decided. Prompts are not switched
on untrained scores alone: what counts is the score after the text side has been trained.
Entries starting with "sentences:" reuse the same replies and only tell the causes apart.
"""

import json
import os
import sys

import numpy as np
import torch
from transformers import SiglipModel

for p in (os.getcwd(), "kaggle"):
    sys.path.insert(0, p)
from score_prompts import MAIN, average_precision, fused_score, interval, to_text  # noqa: E402
from vlm_cbir import data, siglip  # noqa: E402

torch.set_num_threads(6)
model = SiglipModel.from_pretrained(siglip.NAME, revision=siglip.REVISION, dtype=torch.float32).eval()


def encode(texts):
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 50):
            ids, mask = siglip.tokenize(texts[i : i + 50])
            z = model.get_text_features(input_ids=ids, attention_mask=mask)
            out.append(z if torch.is_tensor(z) else z.pooler_output)
    x = torch.cat(out).numpy()
    return x / np.linalg.norm(x, axis=1, keepdims=True)


index = json.load(open("output/kaggle/pilot_prompts_index.json", encoding="utf-8"))
texts = {}
for folder in ("replies_cbir-caption-pilot", "replies_cbir-caption-pilot-2"):
    for r in map(json.loads, open(f"output/kaggle/{folder}/qwen3-vl-8b.part0.jsonl", encoding="utf-8")):
        i, prompt = r["id"].split("|")
        if prompt in (*MAIN, "label"):
            texts.setdefault(prompt, {})[i] = to_text(r["raw"], r["complete"]) or "a photo"
        if prompt == "sentences":
            c = data.parse_caption(r["raw"])
            a, b = c["primary"].rstrip("."), c["extended"].rstrip(".")
            texts.setdefault("sentences: short field", {})[i] = a
            texts.setdefault("sentences: long field", {})[i] = b
            texts.setdefault("sentences: no full stops", {})[i] = f"{a}, {b}".replace(". ", ", ")
ids = {d: [i for i, (x, _) in index.items() if x == d] for d in ("Corel-10K", "GHIM-10K")}
photo, label, first = {}, {}, {}
for d in ids:
    items = data.load_items(d)
    at = {p: k for k, p in enumerate(items.paths)}
    where = [at[index[i][1]] for i in ids[d]]
    assert set(where) <= set(data.load_split(d, items)["train"])
    v = np.load(f"output/embeddings/{d}/zeroshot_siglip2_seed0.npz")["img"][where].astype(np.float32)
    photo[d], label[d] = v / np.linalg.norm(v, axis=1, keepdims=True), items.labels[where]
    first |= {i: items.captions[k] for i, k in zip(ids[d], where)}
texts["first captions"] = first
print("photos only", {d: round(100 * average_precision(photo[d], label[d]).mean(), 1) for d in ids})
score = {}
for name, t in texts.items():
    assert set(t) == set(index), name
    e = {d: encode([t[i] for i in ids[d]]) for d in ids}
    score[name] = [fused_score(photo[d], e[d], label[d]) for d in ids]
    print(f"{name}: score {100 * np.mean([s.mean() for s in score[name]]):.2f}",
          {d: f"both {100 * s.mean():.1f} text {100 * average_precision(e[d], label[d]).mean():.1f}" for d, s in zip(ids, score[name])}, flush=True)
for name in score:
    if name != "sentences":
        diff = [a - b for a, b in zip(score[name], score["sentences"])]
        lo, hi = interval(diff, list(label.values()))
        print(f"{name} minus sentences: {100 * np.mean([x.mean() for x in diff]):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]")
