"""Is the jump from training SigLIP 2's whole image side real? python full_image_checks.py (project root, CPU only).

Exploratory, written AFTER full_image.py showed it. Corel-10K, validation images, seed 0. Separate scoring
code, the split, near-identical photos in training, where the gain is, how much room is left, and whether
captions still add to the strongest photo-only systems of this setting. Decides no preset rule.
"""

import contextlib
import io
import os
import sys

import numpy as np

D = "Corel-10K"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from shared_space import W, ap, fit, items, load, show, sim, val, wrong, y
from vlm_cbir import data  # noqa: E402

FULL = "siglip2full-3e-5"
runs = {"LoRA, labels only": "classid_siglip2", "whole side, labels only": f"classid_{FULL}", "whole side, class texts": f"fourwayid_{FULL}_qwen", "whole side, captions": f"fourway_{FULL}_qwen", "ResNet-50": "photoonly_resnet50-1e-4"}
split = data.load_split(D, items)
train = split["train"]
assert not set(train) & set(val) and not set(train) & set(split["test"]) and not set(val) & set(split["test"])


def plain(run):
    """mAP with plain loops on the stored vectors, photos in random order."""
    order = np.random.default_rng(3).permutation(len(val))
    x, lab = np.load(f"output/embeddings/{D}/{run}_seed0.npz")["img"][val][order].astype(np.float64), y[order]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    scores = []
    for i in range(len(x)):
        rel = np.delete(lab, i)[np.argsort(-np.delete(x @ x[i], i), kind="stable")] == lab[i]
        scores.append(np.mean([(k + 1) / (p + 1) for k, p in enumerate(np.flatnonzero(rel))]))
    return 100 * np.mean(scores)


images = data.load_images(D, items.paths)


def thumb(ids):
    t = np.stack([images[i].reshape(3, 16, 14, 16, 14).mean((2, 4)).ravel() for i in ids]).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)


near = (thumb(val) @ thumb(train).T).max(1)
if __name__ == "__main__":
    A = {n: ap(sim(load(r, "img"))) for n, r in runs.items()}
    groups = np.unique(y)
    G = {n: np.array([a[y == g].mean() for g in groups]) for n, a in A.items()}
    hard = np.argsort(G["ResNet-50"])[:25]  # chosen by a model that is not part of the comparison
    for n, r in runs.items():
        print(f"{n}: {100 * A[n].mean():.1f}, separate code {plain(r):.1f}; without queries that have a near-identical training photo ({(near >= 0.9).sum()} of {len(y)}) {100 * A[n][near < 0.9].mean():.1f}; 25 groups hardest for ResNet {100 * G[n][hard].mean():.1f}, others {100 * np.delete(G[n], hard).mean():.1f}; groups above 99: {(G[n] > 0.99).sum()}", flush=True)

    print("\nDo captions still add? (similarities added)")
    S = {n: sim(load(r, "img")) for n, r in runs.items()}
    T = sim(load(runs["whole side, captions"], "txt"))
    for n in ("whole side, class texts", "whole side, labels only"):
        alone = (A[n], [1.0])
        show(f"{n} + captions of the joint run, against its photos only", fit({(1 - w, w): (1 - w) * S[n] + w * T for w in W}), alone)
        show("the same with captions of the wrong photos", fit({(1 - w, w): (1 - w) * S[n] + w * T[wrong][:, wrong] for w in W}), alone)
    P, R = S["whole side, class texts"], S["ResNet-50"]
    pair = fit({(1 - w, w): (1 - w) * P + w * R for w in W})
    show("class texts + ResNet photos, against its photos only", pair, (A["whole side, class texts"], [1.0]))
    show("both + captions, against both", fit({(1 - a - b, a, b): (1 - a - b) * P + a * R + b * T for a in W for b in W if a + b < 1.001}), pair)
