"""SigLIP 2 with its whole image side trained: python full_image.py (from the project root, CPU only).

Applies rules 1 to 4 of CLAUDE.md, "Training the whole photo side"; written before any of these runs
had a result. Corel-10K, validation images, seed 0. The learning rate is read from the runs (labels
only, photos only). FULL=siglip2 in the environment scores the LoRA runs instead, to test this script.
"""

import contextlib
import io
import os
import sys

D = "Corel-10K"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, load, show, sim, y
from vlm_cbir.best_lr import best_lr, next_lr  # noqa: E402


def done(run):
    return os.path.exists(f"output/results/v2_clean_split/{D}/{run}_seed0.json")


def chosen(tag, first):
    rate, missing = best_lr(D, "classid", tag, None), next_lr(D, "classid", tag, first)
    if rate is None:
        sys.exit(f"{tag}: no run finished")
    print(f"{tag}: learning rate {rate}" + (f" (PROVISIONAL, its neighbour {missing} is not tested)" if missing else " (both neighbours tested)"))
    return f"{tag}-{rate}"


def photos(run):
    return ap(sim(load(run, "img"))), [1.0]


def both(photo_run, text_run):
    p, t = load(photo_run, "img"), load(text_run, "txt")
    S, T = sim(p), sim(t)
    return fit({(1 - w, w): (1 - w) * S + w * T for w in W}), fit({(1 - w, w): sim((1 - w) * p + w * t) for w in W})


def verdict(text, a, b, margin):
    d = (a[0] - b[0]).astype(float)
    print(f"{text}: {'MET' if d.mean() > margin and bootstrap(d, y, 2000)[0] > 0 else 'not met'}\n", flush=True)


full = os.environ.get("FULL") or chosen("siglip2full", "3e-5")
labels, control, joint, two = f"classid_{full}", f"fourwayid_{full}_qwen", f"fourway_{full}_qwen", f"twostage_{full}_qwen"
new, old = photos(labels), photos("classid_siglip2")
show("labels only, photos only, whole image side against LoRA", new, old)
verdict("RULE 1, training the whole image side is better", new, old, 0.005)
for run, lora in ((control, "fourwayid_siglip2_qwen"), (joint, "fourway_siglip2_qwen")):
    if done(run):
        show(f"{run}, photos only, against LoRA", photos(run), photos(lora))
if done(joint):
    ours, vectors = both(joint, joint)
    resnet = chosen("resnet50", "1e-4")
    rivals = {o: photos(f"{o}_{resnet}") for o in ("classid", "photoonly") if done(f"{o}_{resnet}")}
    best = max(rivals, key=lambda o: rivals[o][0].mean())
    show(f"photos + captions, against {best}_{resnet} photos only", ours, rivals[best])
    show("the same, ours with photos only", photos(joint), rivals[best])
    verdict("RULE 2 (second try), our multimodal system beats the trained ResNet-50" + ("" if len(rivals) == 2 else " (PROVISIONAL)"), ours, rivals[best], 0)
    if done(control):
        show("captions against class texts in the same loss, photos only", photos(joint), photos(control))
        verdict("RULE 3, captions in training improve the photo side", photos(joint), photos(control), 0.005)
        base = max((new, photos(control)), key=lambda r: r[0].mean())
        show("photos + captions (similarities added), against the best photo-only training", ours, base)
        show("photos + captions (vectors added), against the best photo-only training", vectors, base)
        verdict("RULE 4, captions at search time, joint training", ours, base, 0)
    show("joint training, photos + captions, against its own photos only", ours, photos(joint))
if done(two):
    ours, vectors = both(labels, two)
    show("two-stage, similarities added, against its photos only", ours, new)
    show("two-stage, vectors added, against its photos only", vectors, new)
    verdict("RULE 4, captions at search time, two-stage", ours, new, 0)
