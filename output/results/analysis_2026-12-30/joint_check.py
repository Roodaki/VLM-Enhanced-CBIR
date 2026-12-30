"""Joint training against labels only and two-stage: python joint_check.py RUN... (from the project root).

SigLIP 2 on Corel-10K, seed 0, validation images. Applies the rule in CLAUDE.md set before any
UniCL or fourway result: joint training improves the photo side only if photos only beats labels
only by more than 0.5 points with the 95% interval above zero. Runs not finished yet are skipped.
"""

import contextlib
import io
import os
import sys

runs = sys.argv[1:] or ["unicl_siglip2_qwen", "fourway_siglip2_qwen", "joint_siglip2_qwen"]
sys.argv = ["shared_space.py", "Corel-10K"]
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


base = system("classid_siglip2", "twostage_siglip2_qwen")  # photo side: labels only
for run in runs:
    if not os.path.exists(f"output/results/v2_clean_split/Corel-10K/{run}_seed0.json"):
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
