"""Why is the trained ResNet-50 so strong on Corel-10K? python resnet_surprise.py DATASET (project root, CPU only).

Exploratory, written AFTER resnet_trained.py showed it. Validation images, seed 0. Checks the score with
separate code, the split, near-identical photos in training, and which groups make the lead; then
whether captions still add to this photo side. Decides no preset rule.
"""

import contextlib
import io
import os
import sys

import numpy as np

D = sys.argv[1]
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from shared_space import W, ap, fit, items, load, show, sim, val, wrong, y
from vlm_cbir import data  # noqa: E402

best = "photoonly" if D == "Corel-10K" else "classid"  # the rival chosen in resnet_trained.py
rival, ours = f"{best}_resnet50-1e-4", "fourway_siglip2" + ("_qwen" if D == "Corel-10K" else "")
train = data.load_split(D, items)["train"]
assert not set(train) & set(val)
raw = {r: np.load(f"output/embeddings/{D}/{r}_seed0.npz")["img"].astype(np.float64) for r in (rival, ours)}

# 1. The same score with plain loops, photos in random order.
order = np.random.default_rng(3).permutation(len(val))
x, lab = raw[rival][val][order], y[order]
x /= np.linalg.norm(x, axis=1, keepdims=True)
scores = []
for i in range(len(x)):
    rel = np.delete(lab, i)[np.argsort(-np.delete(x @ x[i], i), kind="stable")] == lab[i]
    scores.append(np.mean([(k + 1) / (p + 1) for k, p in enumerate(np.flatnonzero(rel))]))
R, O = ap(sim(load(rival, "img"))), ap(sim(load(ours, "img")))
print(f"{D}: {rival}, photos only {100 * R.mean():.1f}, separate code {100 * np.mean(scores):.1f}")

# 2. Near-identical photos: correlation of 16 x 16 colour thumbnails, best training photo per validation photo.
images = data.load_images(D, items.paths)
def thumb(ids):
    t = np.stack([images[i].reshape(3, 16, 14, 16, 14).mean((2, 4)).ravel() for i in ids]).astype(np.float32)
    t -= t.mean(1, keepdims=True)
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
c = thumb(val) @ thumb(train).T
near = c.max(1)
for limit in (0.98, 0.95, 0.9):
    m = near < limit
    print(f"thumbnail correlation with a training photo below {limit}: {m.sum()} of {len(m)} queries, ResNet {100 * R[m].mean():.1f}, ours {100 * O[m].mean():.1f}, photos only")

# 3. Where the lead comes from.
groups = np.unique(y)
gr, go = (np.array([v[y == g].mean() for g in groups]) for v in (R, O))
half = np.argsort(go)
q = len(groups) // 4
print(f"groups: ResNet better {int((gr > go + 1e-9).sum())}, ours better {int((go > gr + 1e-9).sum())}")
print(f"hardest quarter for ours: ResNet {100 * gr[half[:q]].mean():.1f}, ours {100 * go[half[:q]].mean():.1f}; other groups: {100 * gr[half[q:]].mean():.1f}, {100 * go[half[q:]].mean():.1f}")
d = gr - go
print("largest leads of ResNet:", [(int(groups[i]), round(100 * d[i])) for i in np.argsort(-d)[:8]], "of ours:", [(int(groups[i]), round(-100 * d[i])) for i in np.argsort(d)[:8]])

# 4. Do captions still add to the strongest photo side?
SR, SO, T = sim(load(rival, "img")), sim(load(ours, "img")), sim(load(ours, "txt"))
alone = (R, [1.0])
show("ResNet photos + our captions, against ResNet photos only", fit({(1 - w, w): (1 - w) * SR + w * T for w in W}), alone)
show("the same with captions of the wrong photos", fit({(1 - w, w): (1 - w) * SR + w * T[wrong][:, wrong] for w in W}), alone)
pair = fit({(1 - w, w): (1 - w) * SR + w * SO for w in W})
show("ResNet photos + our photos, against ResNet photos only", pair, alone)
both = {(1 - a - b, a, b): (1 - a - b) * SR + a * SO + b * T for a in W for b in W if a + b < 1.001}
show("both photo models + our captions, against both photo models", fit(both), pair)
