"""Repeats of the few-labels result: python few_labels_repeat.py Corel-10K|Caltech-256 (project root, CPU only).

Applies rules 17 and 18 (Corel-10K, seeds 1 and 2 decide) and 19 to 21 (Caltech-256, seed 0) of CLAUDE.md,
"Few labels"; written before any of these runs had a result. Validation images, 4 and 8 labels per class.
Unfinished seeds are skipped. SCORE_ROOT replaces the folder "output", to test this script on stand-in runs.
"""

import contextlib
import io
import os
import sys

import numpy as np
import torch

D = sys.argv[1]
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, sim, val, y

ROOT = os.environ.get("SCORE_ROOT", "output")
WHOLE, LORA = "siglip2full-3e-5", "siglip2"
COREL = D == "Corel-10K"
TEXT = "_qwen" if COREL else ""  # Caltech-256 has only the new captions
SEEDS, DECIDE = ((0, 1, 2), (1, 2)) if COREL else ((0,), (0,))
NEEDED = [("fourwayid", WHOLE), ("pseudo", WHOLE)]
LATER = [] if COREL else [("fourwayid", LORA), ("pseudo", LORA)]
RULES = [
    (17 if COREL else 19, "photos + captions against the best photo-only training", "system", "best", 0),
    (18 if COREL else 20, "photos only against the best photo-only training", "photos", "best", 0.005),
    (None if COREL else 21, "photos only, captions on top of guessed labels (whole side)", "photos", "pseudo", 0.005),
    (None, "photos + captions against its own photos only", "system", "photos", 0),
    (None, "vectors added, against the best photo-only training", "vectors", "best", 0),
]


def name(objective, setting, k):
    return f"{objective}_{setting}{TEXT}_{k}shot"


def done(run, seed):
    return os.path.exists(f"{ROOT}/results/v2_clean_split/{D}/{run}_seed{seed}.json")


def load(run, seed, part):
    x = torch.tensor(np.load(f"{ROOT}/embeddings/{D}/{run}_seed{seed}.npz")[part][val].astype(np.float32))
    return x / x.norm(dim=1, keepdim=True)


votes, provisional = {}, False
for k in (4, 8):
    print(f"\n--- {k} labels per class")
    ours, scores = name("fourwayguessed", WHOLE, k), {}
    for seed in SEEDS:
        if not all(done(r, seed) for r in [ours] + [name(*r, k) for r in NEEDED]):
            print(f"seed {seed}: not finished")
            continue
        missing = [name(*r, k) for r in LATER if not done(name(*r, k), seed)]
        if missing:
            provisional = True
            print("PROVISIONAL, not finished:", *missing)
        p, t = load(ours, seed, "img"), load(ours, seed, "txt")
        S, T = sim(p), sim(t)
        system, weights = fit({(1 - w, w): (1 - w) * S + w * T for w in W})
        rivals = {r: ap(sim(load(name(*r, k), seed, "img"))) for r in NEEDED + LATER if done(name(*r, k), seed)}
        best = max(rivals, key=lambda r: rivals[r].mean())
        scores[seed] = {"system": system, "photos": ap(S), "pseudo": rivals["pseudo", WHOLE], "best": rivals[best]}
        scores[seed]["vectors"] = fit({(1 - w, w): sim((1 - w) * p + w * t) for w in W})[0]
        print(f"seed {seed}: photos + captions {100 * system.mean():.1f} (weights {weights}), photos only {100 * scores[seed]['photos'].mean():.1f};", ", ".join(f"{' '.join(r)} {100 * a.mean():.1f}" for r, a in rivals.items()), f"; best photo-only: {' '.join(best)}", flush=True)
    for rule, text, a, b, margin in RULES:
        d = {s: (v[a] - v[b]).astype(float) for s, v in scores.items()}
        print(f"{f'rule {rule}' if rule else 'information'}, {text}; each seed", {s: f"{100 * x.mean():+.2f}" for s, x in d.items()})
        for seeds in dict.fromkeys((DECIDE, SEEDS)):
            if not set(seeds) <= d.keys():
                continue
            mean = np.mean([d[s] for s in seeds], axis=0)
            lo, hi = bootstrap(mean, y, 2000)
            spread = f", SD between seeds {100 * np.std([d[s].mean() for s in seeds], ddof=1):.2f}" if len(seeds) > 1 else ""
            print(f"  seeds {seeds}{' (deciding)' if seeds == DECIDE else ''}: {100 * mean.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]{spread}", flush=True)
            if rule and seeds == DECIDE:
                votes.setdefault(rule, {})[k] = bool(mean.mean() > margin and lo > 0 and all(d[s].mean() > 0 for s in seeds))
print()
for rule, v in votes.items():
    if len(v) == 2:
        print(f"RULE {rule}: {'MET' if all(v.values()) else 'not met'} {v}{' PROVISIONAL' if provisional and rule != 21 else ''}")
