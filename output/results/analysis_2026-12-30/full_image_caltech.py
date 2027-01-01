"""Caltech-256, SigLIP 2 with its whole image side trained: python full_image_caltech.py (project root, CPU only).

Applies rules 1 to 4 of CLAUDE.md, "The same on Caltech-256"; written before any of these runs had a
result. Validation images, seed 0, learning rate found on Corel-10K. Comparisons whose runs are not
finished are skipped. FULL=siglip2 in the environment scores the LoRA runs instead, to test this script.
"""

import contextlib
import io
import os
import sys

D = "Caltech-256"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, load, show, sim, y

FULL = os.environ.get("FULL", "siglip2full-3e-5")


def done(run):
    return os.path.exists(f"output/results/v2_clean_split/{D}/{run}_seed0.json")


def photos(run):
    return ap(sim(load(run, "img"))), [1.0]


def both(photo_run, text_run):
    p, t = load(photo_run, "img"), load(text_run, "txt")
    S, T = sim(p), sim(t)
    return fit({(1 - w, w): (1 - w) * S + w * T for w in W}), fit({(1 - w, w): sim((1 - w) * p + w * t) for w in W})


def rule(text, a, b, margin=0.0):
    d = (a[0] - b[0]).astype(float)
    print(f"RULE {text}: {'MET' if d.mean() > margin and bootstrap(d, y, 2000)[0] > 0 else 'not met'}\n", flush=True)


labels, two, control, joint = (f"{o}_{FULL}" for o in ("classid", "twostage", "fourwayid", "fourway"))
if not done(labels):
    sys.exit(f"{labels}: not finished")
new, lora = photos(labels), photos("classid_siglip2")
show("labels only, photos only, whole image side against LoRA", new, lora)
rule("1, training the whole image side is better", new, lora, 0.005)

if done(two):
    late, vectors = both(labels, two)
    show("two-stage, photos + captions (similarities added), against its photos only", late, new)
    show("two-stage, vectors added, against its photos only", vectors, new)
    rule("2, captions help the same model", late, new)

names = [labels, control, "classid_siglip2", "fourwayid_siglip2", "photoonly_siglip2"]
rivals = {r: photos(r) for r in dict.fromkeys(names) if done(r)}
for r, s in rivals.items():
    print(f"photo-only training {r}: {100 * s[0].mean():.1f}")
best = max(rivals, key=lambda r: rivals[r][0].mean())
if done(two):
    show(f"for information, two-stage with captions against {best} photos only", late, rivals[best])
if done(joint):
    own = photos(joint)
    late, vectors = both(joint, joint)
    missing = [r for r in names if not done(r)]
    show(f"joint training, photos + captions (similarities added), against {best} photos only", late, rivals[best])
    show(f"joint training, vectors added, against {best} photos only", vectors, rivals[best])
    rule("3, photos + captions beat the best photo-only training" + (f" (PROVISIONAL, not finished: {', '.join(missing)})" if missing else ""), late, rivals[best])
    show("for information, joint training with captions against its own photos only", late, own)
    show("for information, joint training, photos only, against LoRA", own, photos("fourway_siglip2"))
    if done(control):
        show("captions against class texts in the same loss, photos only", own, rivals[control])
        rule("4, captions in training improve the photo side", own, rivals[control], 0.005)
