"""Is the caption gain on Caltech-256 real with the whole image side trained? python full_image_caltech_checks.py (project root, CPU only).

Exploratory, written AFTER full_image_caltech.py showed it. Validation images, seed 0. Separate scoring code
(plain loops on the stored vectors), captions of the wrong photos, groups better and worse, groups weighted
equally, the two settings against each other, and the same for joint training (added when those runs were
finished), there also against the strongest photo-only training. Decides no preset rule.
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

F = "siglip2full-3e-5"
if os.path.exists(f"output/embeddings/{D}/fourway_{F}_seed0.npz"):
    print("\n=== joint training (fourway), whole side")
    P = {r: ap(sim(load(r, "img"))) for r in (f"fourway_{F}", f"fourwayid_{F}", "fourway_siglip2", "fourwayid_siglip2")}
    for r, a in P.items():
        print(f"{r}, photos only: {100 * a.mean():.1f}, separate code {plain(r):.1f}; every group counted the same {100 * np.mean([a[y == g].mean() for g in groups]):.1f}")
    S, T = sim(load(f"fourway_{F}", "img")), sim(load(f"fourway_{F}", "txt"))
    joint = fit({(1 - w, w): (1 - w) * S + w * T for w in W})
    print(f"photos + captions at the fixed weight 0.5, separate code {plain(f'fourway_{F}', 0.5):.1f}; captions only {100 * ap(T).mean():.1f}")
    own, best = (P[f"fourway_{F}"], [1.0]), (P["fourwayid_siglip2"], [1.0])
    show("photos + captions, against the strongest photo-only training", joint, best)
    show("captions of the wrong photos, against its own photos only", fit({(1 - w, w): (1 - w) * S + w * T[wrong][:, wrong] for w in W}), own)
    show("photos only, trained with captions, against the strongest photo-only training (LoRA, class texts)", own, best)
    show("LoRA, photos only, trained with captions against class texts", (P["fourway_siglip2"], [1.0]), best)
    for name, a in {"captions in training (rule 4)": own[0] - P[f"fourwayid_{F}"], "whole system (rule 3)": joint[0] - best[0]}.items():
        gain = np.array([a[y == g].mean() for g in groups])
        print(f"{name}: groups better {(gain > 0).sum()}, worse {(gain < 0).sum()}, equal {(gain == 0).sum()}; every group counted the same {100 * gain.mean():+.2f}")
    show("joint training against two-stage, both with captions", joint, both["whole side"])
    I, J = sim(load(f"fourwayid_{F}", "img")), sim(load(f"fourwayid_{F}", "txt"))
    show("captions at search time on both sides, trained with captions against class texts", joint, fit({(1 - w, w): (1 - w) * I + w * J for w in W}))
