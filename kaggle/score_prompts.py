"""Compare captioning prompts with untrained CLIP on the pilot's training images.

    python kaggle/score_prompts.py output/kaggle/pilot_prompts_index.json REPLIES_FOLDER [REPLIES_FOLDER ...]

Decision rule, fixed on 2026-12-29 before any score was seen.
Main candidates: v5, tags, sentences, plain (round 1) and retrieval (round 2).
1. The score is the mAP of the fused embedding, averaged over the text weights 0.2, 0.3,
   0.4 and 0.5 (so no weight is picked per prompt) and over both datasets.
2. The best main candidate wins if the 95% interval of its lead over the runner-up
   excludes zero. If not, both get more training images; if still undecided, the simpler wins.
3. A prompt with more than 1% unusable replies is out.
4. If retrieval wins, its clauses are tested one at a time: goal, hierarchy and vocabulary
   stay only if removing them lowers the score; appearance and knowledge join only if they
   raise it. Five tests, so 99% intervals. Undecided clauses get more training images; if
   still undecided, the shorter prompt is used. If another candidate wins, these tests are
   reported but change nothing.
5. "label" (a category name only) is a control and cannot be chosen. If the winner does not
   beat it, descriptions add nothing beyond a category name, and the paper must say so.
6. The best of several prompts looks better than it is. The size of its gain is therefore
   reported from the validation images, which play no part in this choice, and then test.
Lines marked "short field" are for information only.
"""

import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlm_cbir.data import data_root, load_items, parse_caption  # noqa: E402

WEIGHTS = (0.2, 0.3, 0.4, 0.5)
MAIN = ("v5", "tags", "sentences", "plain", "retrieval")
CLIP = "openai/clip-vit-base-patch32"


def to_text(raw, complete, short=False):
    """Text for CLIP, or None if the reply is unusable."""
    if not complete or not raw.strip():
        return None
    if "{" not in raw:
        return raw.strip()
    c = parse_caption(raw)
    if not c["primary"] or not c["extended"]:
        return None
    if short:
        return c["primary"]
    joint = " " if c["primary"].endswith(".") else ", "
    return c["primary"] + joint + c["extended"]


def average_precision(e, y):
    s = e @ e.T
    np.fill_diagonal(s, -np.inf)
    hit = (y[np.argsort(-s, 1)[:, :-1]] == y[:, None]).astype(float)
    return (hit * np.cumsum(hit, 1) / np.arange(1, hit.shape[1] + 1)).sum(1) / hit.sum(1)


def fused_score(v, t, y):
    out = 0
    for w in WEIGHTS:
        f = (1 - w) * v + w * t
        out = out + average_precision(f / np.linalg.norm(f, axis=1, keepdims=True), y)
    return out / len(WEIGHTS)


def interval(diffs, labels, level=95, n=5000):
    """Interval of the mean over datasets; whole classes are resampled."""
    rng = np.random.default_rng(0)
    draws = 0
    for d, y in zip(diffs, labels):
        m = np.array([d[y == c].mean() for c in np.unique(y)])
        draws = draws + m[rng.integers(len(m), size=(n, len(m)))].mean(1) / len(diffs)
    return np.percentile(draws, [50 - level / 2, 50 + level / 2])


def main(index_file, *folders):
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc, model = CLIPProcessor.from_pretrained(CLIP), CLIPModel.from_pretrained(CLIP).eval().to(device)

    def encode(kind, data):
        out = []
        with torch.inference_mode():
            for i in range(0, len(data), 50):
                x = data[i : i + 50]
                if kind == "image":
                    z = model.get_image_features(**proc(images=x, return_tensors="pt").to(device))
                else:
                    x = proc(text=x, return_tensors="pt", padding=True, truncation=True, max_length=77)
                    z = model.get_text_features(**x.to(device))
                z = z if torch.is_tensor(z) else z.pooler_output
                out.append(torch.nn.functional.normalize(z, dim=-1).cpu())
        return torch.cat(out).numpy()

    with open(index_file, encoding="utf-8") as f:
        index = json.load(f)
    texts = {}
    for path in [p for folder in folders for p in glob.glob(f"{folder}/*.jsonl")]:
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                i, prompt = r["id"].split("|")
                texts.setdefault(prompt, {})[i] = to_text(r["raw"], r["complete"])
                if "{" in r["raw"]:
                    texts.setdefault(prompt + ", short field", {})[i] = to_text(r["raw"], r["complete"], short=True)
    ids = {d: [i for i, (x, _) in index.items() if x == d] for d in sorted({d for d, _ in index.values()})}
    labels, first = {}, {}
    for d in ids:  # the published captions of the same images, for reference
        items = load_items(d)
        at = {p: k for k, p in enumerate(items.paths)}
        first |= {i: items.captions[at[index[i][1]]] for i in ids[d]}
        labels[d] = np.array([items.labels[at[index[i][1]]] for i in ids[d]])
    texts["first captions (Llama 4 Scout, v5)"] = first
    images = {
        d: encode("image", [Image.open(f"{data_root()}/{d}/{index[i][1]}").convert("RGB") for i in ids[d]]) for d in ids
    }
    base = {d: average_precision(images[d], labels[d]) for d in ids}
    print("image only:", {d: round(100 * base[d].mean(), 2) for d in ids})
    score = {}
    for name, t in texts.items():
        missing = [i for i in index if i not in t]
        if missing:
            print(f"{name}: {len(missing)} replies missing, not scored")
            continue
        bad = sum(t[i] is None for i in index)
        n = np.array([len(x) for x in proc.tokenizer([t[i] or "" for i in index])["input_ids"]])
        emb = {d: encode("text", [t[i] or "a photo" for i in ids[d]]) for d in ids}
        score[name] = {d: fused_score(images[d], emb[d], labels[d]) for d in ids}
        print(
            f"{name}: score {100 * np.mean([score[name][d].mean() for d in ids]):.2f}",
            {d: f"fused {100 * score[name][d].mean():.2f} text {100 * average_precision(emb[d], labels[d]).mean():.2f}" for d in ids},
            f"unusable {bad}/{len(index)}, tokens mean {n.mean():.0f} max {n.max()}, cut at 77: {100 * (n > 77).mean():.1f}%",
        )
    def compare(one, other, level):
        if one in score and other in score:
            diff = [score[one][d] - score[other][d] for d in ids]
            lo, hi = interval(diff, [labels[d] for d in ids], level)
            mean = 100 * np.mean([x.mean() for x in diff])
            print(f"{one} minus {other}: {mean:+.2f}, {level}% interval [{100 * lo:+.2f}, {100 * hi:+.2f}]")

    ranked = sorted((k for k in MAIN if k in score), key=lambda k: -np.mean([score[k][d].mean() for d in ids]))
    print("main candidates, best first:", ranked)
    for other in [*ranked[1:], "label", "first captions (Llama 4 Scout, v5)"]:
        if ranked:
            compare(ranked[0], other, 95)
    print("clause tests:")
    for variant in ("no_goal", "no_hierarchy", "no_vocabulary", "plus_appearance", "plus_knowledge"):
        compare(f"retrieval_{variant}", "retrieval", 99)
    print("other planned comparisons:")
    for one, other in (("tags", "v5"), ("sentences", "tags"), ("v5", "first captions (Llama 4 Scout, v5)")):
        compare(one, other, 95)


if __name__ == "__main__":
    main(*sys.argv[1:])
