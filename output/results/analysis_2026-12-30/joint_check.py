"""Joint training against labels only and two-stage: python joint_check.py [DATASET] (from the project root).

SigLIP 2, Corel-10K unless another dataset is named, seed 0, validation images. Applies the rule in CLAUDE.md set before any
UniCL or fourway result: joint training improves the photo side only if photos only beats labels
only by more than 0.5 points with the 95% interval above zero. Runs not finished yet are skipped.
"""

import contextlib
import io
import os
import sys

D = (sys.argv[1:] or ["Corel-10K"])[0]
TAG = "_siglip2_qwen" if D == "Corel-10K" else "_siglip2"  # only Corel has runs with older captions too
runs = [objective + TAG for objective in ("unicl", "fourway", "fourwayid", "photoonly", "joint")]
sys.argv = ["shared_space.py", D]
sys.path.insert(0, "output/results/analysis_2026-12-30")
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, load, show, sim, y


def system(photo_run, text_run):
    p, t = load(photo_run, "img"), load(text_run, "txt")
    S, T = sim(p), sim(t)
    return {
        "photos only": (ap(S), [1.0]),
        "captions only": (ap(T), [1.0]),
        "similarities added": fit({(1 - w, w): (1 - w) * S + w * T for w in W}),
        "vectors added": fit({(1 - w, w): sim((1 - w) * p + w * t) for w in W}),
    }


base = system("classid_siglip2", "twostage" + TAG)  # photo side: labels only
for run in runs:
    if not os.path.exists(f"output/results/v2_clean_split/{D}/{run}_seed0.json"):
        print(f"{run}: not finished")
        continue
    new = system(run, run)
    for k in base:
        show(f"{run}, {k}, against {'labels only' if k == 'photos only' else 'two-stage'}", new[k], base[k])
    for k in ("similarities added", "vectors added"):
        show(f"{run}, {k}, against its own photos only", new[k], new["photos only"])
    d = (new["photos only"][0] - base["photos only"][0]).astype(float)
    met = d.mean() > 0.005 and bootstrap(d, y, 2000)[0] > 0
    print(f"RULE, {run} improves the photo side: {'MET' if met else 'not met'}\n", flush=True)

# Controls of the full joint loss; rules in CLAUDE.md, written before their results.
def done(run):
    return os.path.exists(f"output/results/v2_clean_split/{D}/{run}_seed0.json")


FULL, SAME_LOSS, PHOTO_LOSS = ("fourway" + TAG, "fourwayid" + TAG, "photoonly" + TAG)
if done(FULL) and done(SAME_LOSS):
    full, control = system(FULL, FULL), system(SAME_LOSS, SAME_LOSS)
    show("captions against class texts in the same loss, photos only", full["photos only"], control["photos only"])
    d = (full["photos only"][0] - control["photos only"][0]).astype(float)
    met = d.mean() > 0.005 and bootstrap(d, y, 2000)[0] > 0
    print(f"RULE, captions in training improve the photo side: {'MET' if met else 'not met'}")
    photo = {"classid_siglip2": base, SAME_LOSS: control}
    if done(PHOTO_LOSS):
        photo[PHOTO_LOSS] = system(PHOTO_LOSS, PHOTO_LOSS)
    note = "" if done(PHOTO_LOSS) else f" (PROVISIONAL, {PHOTO_LOSS} not finished)"
    best = max(photo, key=lambda k: photo[k]["photos only"][0].mean())
    for k in ("similarities added", "vectors added"):
        show(f"full joint loss, {k}, against the best photos only without captions ({best})", full[k], photo[best]["photos only"])
    d = (full["similarities added"][0] - photo[best]["photos only"][0]).astype(float)
    print(f"RULE, photos + captions beat the best photo-only training: {'MET' if bootstrap(d, y, 2000)[0] > 0 else 'not met'}{note}")
    for k in ("similarities added", "vectors added"):  # for information, no rule
        show(f"both systems with captions at search time, {k}, captions against class texts in training", full[k], control[k])
