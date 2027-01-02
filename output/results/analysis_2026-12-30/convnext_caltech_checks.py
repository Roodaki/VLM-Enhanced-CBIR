"""Are the ConvNeXt results on Caltech-256 real, and do they hold against stronger photo pairs? python convnext_caltech_checks.py (project root, CPU only).

Exploratory, written AFTER go_check.py and shared_space.py were run on Caltech-256. Validation images, seed 0.
Separate scoring code, groups better and worse, a check that the run that crashed while writing its features
was restored to its best epoch, then photo pairs stronger than the one of the preset check: SigLIP 2 sides
trained with the full joint loss without captions or as a whole. The strongest pair is picked on the same
images, which favours the photo-only side. Similarities added everywhere. Decides no preset rule.
"""

import contextlib
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    from full_image_caltech_checks import D, W, ap, fit, groups, load, plain, show, sim, wrong, y

R = "twostage_convnext"
log = json.load(open(f"output/results/v2_clean_split/{D}/{R}_seed0.json"))
best_epoch = next(e for e in log["log"] if e["epoch"] == log["best_epoch"])
print("photo vectors equal to those of the label-trained run:", bool(np.allclose(load(R, "img"), load("classid_convnext", "img"), atol=2e-3)))
S, T = sim(load(R, "img")), sim(load(R, "txt"))
print(f"captions only {100 * ap(T).mean():.2f}, separate code {plain(R, 1.0):.2f}, logged during training at the best epoch {log['best_epoch']}: {100 * best_epoch['val_map']:.2f}")
alone, both = (ap(S), [1.0]), fit({(1 - w, w): (1 - w) * S + w * T for w in W})
print(f"photos only {100 * alone[0].mean():.1f}, separate code {plain(R):.1f}; both at the fixed weight 0.5, separate code {plain(R, 0.5):.1f}")
show("photos + captions, against its photos only", both, alone)
gain = np.array([(both[0] - alone[0])[y == g].mean() for g in groups])
print(f"groups better {(gain > 0).sum()}, worse {(gain < 0).sum()}, equal {(gain == 0).sum()}; every group counted the same {100 * gain.mean():+.2f}")

F = "siglip2full-3e-5"
P = {r: sim(load(r, "img")) for r in ("classid_siglip2", "fourwayid_siglip2", f"classid_{F}", f"fourwayid_{F}")}
show("photos + captions, against the strongest photo-only training (fourwayid, LoRA)", both, (ap(P["fourwayid_siglip2"]), [1.0]))
J, K = sim(load(f"fourway_{F}", "img")), sim(load(f"fourway_{F}", "txt"))
joint = fit({(1 - w, w): (1 - w) * J + w * K for w in W})
show("joint SigLIP 2 (whole side) with captions, against ConvNeXt with captions", joint, both)

print("\nphoto pairs with the label-trained ConvNeXt")
pairs = {r: fit({(1 - w, w): (1 - w) * s + w * S for w in W}) for r, s in P.items()}
for r, p in pairs.items():
    print(f"{r} + ConvNeXt: {100 * p[0].mean():.1f} {p[1]}")
top = max(pairs, key=lambda r: pairs[r][0].mean())
text = {"SigLIP 2 two-stage": sim(load("twostage_siglip2", "txt")), "ConvNeXt two-stage": T, "wrong": T[wrong][:, wrong]}
for name, t in text.items():
    show(f"{top} + ConvNeXt, with {name} captions, against the pair", fit({(1 - a - b, a, b): (1 - a - b) * P[top] + a * S + b * t for a in W for b in W if a + b < 0.901}), pairs[top])
show("joint SigLIP 2 (whole side) with captions, against that pair", joint, pairs[top])
