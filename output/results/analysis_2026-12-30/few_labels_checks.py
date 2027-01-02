"""Is the gain of captions on top of guessed labels real? python few_labels_checks.py (project root, CPU only).

Exploratory, written AFTER few_labels.py showed it. Corel-10K, validation images, seed 0. Scores both
runs with separate code (plain loops on the stored vectors), leaves out queries with a near-identical
training photo, gives captions to the wrong photos, and counts groups. Decides no preset rule.
"""

import contextlib
import io
import os
import sys

import numpy as np

D = "Corel-10K"
SETTING = os.environ.get("SETTING", "siglip2")  # siglip2 = LoRA; siglip2full-3e-5 = whole image side trained
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from full_image_checks import near, plain
    from shared_space import W, ap, fit, load, show, sim, wrong, y

groups = np.unique(y)
for k in (4, 8):
    print(f"\n--- {k} labels per class")
    A = {}
    for name in ("pseudo", "fourwayguessed"):
        run = f"{name}_{SETTING}_qwen_{k}shot"
        A[name] = ap(sim(load(run, "img")))
        print(f"{name}: {100 * A[name].mean():.1f}, separate code {plain(run):.1f}; without the {(near >= 0.9).sum()} queries that have a near-identical training photo {100 * A[name][near < 0.9].mean():.1f}")
    gain = np.array([(A["fourwayguessed"] - A["pseudo"])[y == g].mean() for g in groups])
    print(f"groups better {(gain > 0).sum()}, worse {(gain < 0).sum()}, equal {(gain == 0).sum()}")
    S, T = sim(load(run, "img")), sim(load(run, "txt"))
    alone = (A["fourwayguessed"], [1.0])
    show("captions at search time, against its own photos only", fit({(1 - w, w): (1 - w) * S + w * T for w in W}), alone)
    show("the same with captions of the wrong photos", fit({(1 - w, w): (1 - w) * S + w * T[wrong][:, wrong] for w in W}), alone)
