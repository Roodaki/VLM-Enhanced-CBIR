"""Seeds of the main Caltech-256 comparison: python seeds_caltech.py (project root, CPU only).

Applies rules 14 to 16 of CLAUDE.md, "The same on Caltech-256"; written before seeds 1 and 2 had a
result. Validation images. Seeds 1 and 2 decide, all three are reported. Unfinished seeds are skipped.
"""

import contextlib
import io
import os
import sys

import numpy as np
import torch

D = "Caltech-256"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, sim, val, y

JOINT, SAME = "fourway_siglip2full-3e-5", "fourwayid_siglip2full-3e-5"
RIVALS = (SAME, "fourwayid_siglip2", "photoonly_siglip2")  # the last one only if it was run for a seed


def done(run, seed):
    return os.path.exists(f"output/results/v2_clean_split/{D}/{run}_seed{seed}.json")


def load(run, seed, part):
    x = torch.tensor(np.load(f"output/embeddings/{D}/{run}_seed{seed}.npz")[part][val].astype(np.float32))
    return x / x.norm(dim=1, keepdim=True)


scores = {}
for seed in (0, 1, 2):
    if not all(done(r, seed) for r in (JOINT, *RIVALS[:2])):
        print(f"seed {seed}: not finished")
        continue
    S, T = sim(load(JOINT, seed, "img")), sim(load(JOINT, seed, "txt"))
    system, weights = fit({(1 - w, w): (1 - w) * S + w * T for w in W})
    rivals = {r: ap(sim(load(r, seed, "img"))) for r in RIVALS if done(r, seed)}
    best = max(rivals, key=lambda r: rivals[r].mean())
    scores[seed] = {"system": system, "photos": ap(S), "same loss": rivals[SAME], "best": rivals[best]}
    print(f"seed {seed}: photos + captions {100 * system.mean():.1f} (weights {weights}), photos only {100 * scores[seed]['photos'].mean():.1f};", ", ".join(f"{r} {100 * a.mean():.1f}" for r, a in rivals.items()), f"; best photo-only: {best}", flush=True)

for rule, text, a, b, margin in (
    (14, "photos + captions against the best photo-only training", "system", "best", 0),
    (15, "captions against class texts in the same loss, photos only", "photos", "same loss", 0.005),
    (16, "photos only against the best photo-only training", "photos", "best", 0.005),
):
    print(f"\nrule {rule}, {text}")
    d = {s: (v[a] - v[b]).astype(float) for s, v in scores.items()}
    print("  each seed:", {s: f"{100 * x.mean():+.2f}" for s, x in d.items()})
    for name, seeds in {"seeds 1 and 2 (deciding)": (1, 2), "all three seeds": (0, 1, 2)}.items():
        if not set(seeds) <= d.keys():
            continue
        mean = np.mean([d[s] for s in seeds], axis=0)
        lo, hi = bootstrap(mean, y, 2000)
        spread = np.std([d[s].mean() for s in seeds], ddof=1)
        print(f"  {name}: {100 * mean.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}], SD between seeds {100 * spread:.2f}")
        if seeds == (1, 2):
            met = mean.mean() > margin and lo > 0 and all(d[s].mean() > 0 for s in seeds)
            print(f"  RULE {rule}: {'MET' if met else 'not met'}")
