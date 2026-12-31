"""Label-trained ResNet-50 against our system: python resnet_trained.py DATASET (from the project root, CPU only).

Applies the rule in CLAUDE.md, ResNet-50 section; written before any trained ResNet result was seen.
Validation images, seed 0. Rival: the better of classid and photoonly, photos only, at the learning
rate that was best on Corel-10K validation. Ours: fourway SigLIP 2 with captions, similarities added.
RIVAL=siglip2 in the environment scores another finished tag instead, to test this script.
"""

import contextlib
import glob
import io
import os
import sys

D = sys.argv[1]
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, load, show, sim, y
from vlm_cbir.best_lr import best_lr  # noqa: E402

RESULTS = "output/results/v2_clean_split"


def photos(run):
    return ap(sim(load(run, "img"))), [1.0]


tag = os.environ.get("RIVAL")
if not tag:
    rates = {f.replace("\\", "/").split("resnet50-")[1].split("_seed0")[0] for f in glob.glob(f"{RESULTS}/Corel-10K/classid_resnet50-*_seed0.json")}
    if rates != {"1e-4", "3e-4", "1e-3"}:
        sys.exit(f"learning rates finished on Corel-10K: {sorted(rates)}; all three are needed")
    rate = best_lr("Corel-10K", "classid", "resnet50", None)
    tag = f"resnet50-{rate}"
    print(f"learning rate {rate}" + ("" if rate == "3e-4" else " (AT THE END OF THE RANGE: a better one may lie outside)"))
rivals = {o: photos(f"{o}_{tag}") for o in ("classid", "photoonly") if os.path.exists(f"{RESULTS}/{D}/{o}_{tag}_seed0.json")}
for o, r in rivals.items():
    print(f"{o}_{tag}, photos only: {100 * r[0].mean():.1f}")
if not rivals:
    sys.exit("no trained rival finished")
best = max(rivals, key=lambda o: rivals[o][0].mean())
rival = rivals[best]

run = "fourway_siglip2" + ("_qwen" if D == "Corel-10K" else "")
p, t = load(run, "img"), load(run, "txt")
S, T = sim(p), sim(t)
own = (ap(S), [1.0])
ours = fit({(1 - w, w): (1 - w) * S + w * T for w in W})
show(f"ours, photos + captions, against {best}_{tag} photos only", ours, rival)
d = (ours[0] - rival[0]).astype(float)
note = "" if len(rivals) == 2 else " (PROVISIONAL, one of the two rivals is not finished)"
print(f"RULE, our multimodal system beats this rival: {'MET' if bootstrap(d, y, 2000)[0] > 0 else 'not met'}{note}")
print("Always report with it:")
show("ours, photos only, against the rival (not an effect of captions at search time)", own, rival)
show("ours, photos + captions, against ours photos only (the part from captions)", ours, own)
convnext = "classid_convnext"
if os.path.exists(f"{RESULTS}/{D}/{convnext}_seed0.json"):
    c = photos(convnext)
    show("ours, photos + captions, against ConvNeXt photos only", ours, c)
else:
    print("ConvNeXt, trained: not finished on this dataset")
