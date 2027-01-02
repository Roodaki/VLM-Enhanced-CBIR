"""Checks of rule 10 and of the weak fourway runs: python few_labels_rule10_checks.py (project root, CPU only).

Exploratory, written AFTER few_labels_full.py showed both. Corel-10K, validation images, seed 0, whole
image side trained. Settings of the runs, separate scoring code, near-duplicates, groups. Decides no preset rule.
"""

import contextlib
import io
import json
import os
import sys

import numpy as np

D, FULL = "Corel-10K", "siglip2full-3e-5"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from full_image_checks import near, plain
    from shared_space import W, ap, fit, load, show, sim, wrong, y

groups = np.unique(y)


def record(run):
    with open(f"output/results/v2_clean_split/{D}/{run}_seed0.json") as f:
        return json.load(f)


for k in (4, 8):
    print(f"\n--- {k} labels per class")
    P, R = {}, {}
    for o in ("fourwayid", "fourwaylabelled", "fourway", "pseudo"):
        run = f"{o}_{FULL}_qwen_{k}shot"
        R[o], S = record(run), sim(load(run, "img"))
        P[o] = (ap(S), [1.0])
        curve = [e["val_map"] for e in R[o]["log"]]
        print(f"{o}: {100 * P[o][0].mean():.1f}, separate code {plain(run):.1f}, without near-duplicates {100 * P[o][0][near < 0.9].mean():.1f}; "
              f"best epoch {1 + int(np.argmax(curve))}, by epoch 1/5/10/20/30: " + " ".join(f"{100 * curve[e - 1]:.1f}" for e in (1, 5, 10, 20, 30)))
        if o == "fourway":
            T = sim(load(run, "txt"))
            for text, C in (("its captions", T), ("captions of the wrong photos", T[wrong][:, wrong])):
                show(f"  fourway photos + {text}, against its photos only", fit({(1 - w, w): (1 - w) * S + w * C for w in W}), P[o])
    base = R["fourwayid"]
    for o in ("fourwaylabelled", "fourway", "pseudo"):
        flat = lambda r: {**{key: v for key, v in r.items() if not isinstance(v, (dict, list))}, **r.get("config", {})}
        a, b = flat(base), flat(R[o])
        print(f"{o}, settings that differ from fourwayid:", {key: (a.get(key), b.get(key)) for key in a.keys() | b.keys() if a.get(key) != b.get(key)})
    for a, b in (("fourwaylabelled", "fourwayid"), ("fourway", "fourwayid"), ("fourway", "fourwaylabelled")):
        gain = np.array([(P[a][0] - P[b][0])[y == g].mean() for g in groups])
        show(f"{a} against {b}, photos only", P[a], P[b])
        print(f"  groups better {(gain > 0).sum()}, worse {(gain < 0).sum()}, equal {(gain == 0).sum()}")
