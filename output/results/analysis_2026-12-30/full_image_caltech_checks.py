"""Is the caption gain on Caltech-256 real with the whole image side trained? python full_image_caltech_checks.py (project root, CPU only).

Exploratory, written AFTER full_image_caltech.py showed it. Validation images, seed 0. Separate scoring code
(plain loops on the stored vectors), captions of the wrong photos, groups better and worse, groups weighted
equally, and the two settings against each other. Decides no preset rule.
"""

import contextlib
import io
import os
import sys

import numpy as np

D = "Caltech-256"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from shared_space import W, ap, fit, load, show, sim, val, wrong, y


def plain(run, w=0.0):
    """mAP with plain loops; w = weight of the caption similarities. Photos in random order."""
    order = np.random.default_rng(3).permutation(len(val))
    f, lab = np.load(f"output/embeddings/{D}/{run}_seed0.npz"), y[order]
    x, t = [f[k][val][order].astype(np.float64) for k in ("img", "txt")]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    scores = []
    for i in range(len(x)):
        s = (1 - w) * (x @ x[i]) + w * (t @ t[i])
        rel = np.delete(lab, i)[np.argsort(-np.delete(s, i), kind="stable")] == lab[i]
        scores.append(np.mean([(k + 1) / (p + 1) for k, p in enumerate(np.flatnonzero(rel))]))
    return 100 * np.mean(scores)


groups, both = np.unique(y), {}
for name, run in {"whole side": "siglip2full-3e-5", "LoRA": "siglip2"}.items():
    S, T = sim(load(f"twostage_{run}", "img")), sim(load(f"twostage_{run}", "txt"))
    alone = (ap(S), [1.0])
    both[name] = fit({(1 - w, w): (1 - w) * S + w * T for w in W})
    print(f"\n{name}: photos only {100 * alone[0].mean():.1f}, separate code {plain(f'twostage_{run}'):.1f}; captions only {100 * ap(T).mean():.1f}; both at the fixed weight 0.5, separate code {plain(f'twostage_{run}', 0.5):.1f}")
    show("photos + captions, against its photos only", both[name], alone)
    show("the same with captions of the wrong photos", fit({(1 - w, w): (1 - w) * S + w * T[wrong][:, wrong] for w in W}), alone)
    gain = np.array([(both[name][0] - alone[0])[y == g].mean() for g in groups])
    print(f"groups better {(gain > 0).sum()}, worse {(gain < 0).sum()}, equal {(gain == 0).sum()}; every group counted the same: {100 * gain.mean():+.2f}")
print()
show("photos + captions, whole side against LoRA", both["whole side"], both["LoRA"])
