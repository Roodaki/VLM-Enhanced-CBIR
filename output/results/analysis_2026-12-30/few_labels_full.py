"""Few labels with SigLIP 2's whole image side trained: python few_labels_full.py (project root, CPU only).

Applies rules 10 to 13 of CLAUDE.md, "Few labels"; written before any of these runs had a result.
Corel-10K, validation images, seed 0, 4 and 8 labels per class. Levels that are not finished are skipped.
FULL=siglip2 in the environment scores the LoRA runs as if they were the new ones, to test this script.
"""

import contextlib
import io
import json
import os
import sys

D = "Corel-10K"
sys.argv = ["shared_space.py", D]
sys.path.insert(0, os.path.dirname(__file__))
with contextlib.redirect_stdout(io.StringIO()):  # its own report is not needed here
    from shared_space import W, ap, bootstrap, fit, load, show, sim, y

WHOLE, LORA = os.environ.get("FULL", "siglip2full-3e-5"), "siglip2"
RAW = "zeroshot_siglip2_qwen"


def run(objective, setting, k):
    return f"{objective}_{setting}_qwen_{k}shot"


def log(name):
    file = f"output/results/v2_clean_split/{D}/{name}_seed0.json"
    if not os.path.exists(file):
        return None
    with open(file) as f:
        return json.load(f)["log"]


def photos(name):
    return ap(sim(load(name, "img"))), [1.0]


def both(photo_run, text_run, vectors=False):
    p, t = load(photo_run, "img"), load(text_run, "txt")
    S, T = sim(p), sim(t)
    return fit({(1 - w, w): sim((1 - w) * p + w * t) if vectors else (1 - w) * S + w * T for w in W})


def verdict(a, b, margin):
    d = (a[0] - b[0]).astype(float)
    return int(d.mean() > margin and bootstrap(d, y, 2000)[0] > 0)


votes, chosen = {10: {}, 11: {}, 12: {}, 13: {}}, {}
for k in (4, 8):
    print(f"\n--- {k} labels per class")
    P = {}
    for objective in ("fourwayid", "pseudo", "fourwaylabelled", "fourway", "fourwayguessed"):
        for setting in dict.fromkeys((LORA, WHOLE)):
            name = run(objective, setting, k)
            curve = log(name)
            if curve is None:
                print(f"{name}: not finished")
                continue
            P[objective, setting] = photos(name)
            print(f"{name}, photos only: {100 * P[objective, setting][0].mean():.1f}, last epoch {100 * curve[-1]['val_map']:.1f}")
    for objective in ("fourwayid", "pseudo", "fourwayguessed"):
        if (objective, WHOLE) in P and WHOLE != LORA:
            show(f"information: {objective}, photos only, whole side against LoRA", P[objective, WHOLE], P[objective, LORA])
    if {("fourwaylabelled", WHOLE), ("fourwayid", WHOLE)} <= P.keys():
        show("rule 10, labelled photos only, captions against class numbers", P["fourwaylabelled", WHOLE], P["fourwayid", WHOLE])
        votes[10][k] = verdict(P["fourwaylabelled", WHOLE], P["fourwayid", WHOLE], 0.005)
    if {("fourway", WHOLE), ("pseudo", WHOLE)} <= P.keys():
        show("information: captions against guessed labels, photos only", P["fourway", WHOLE], P["pseudo", WHOLE])
    if not {("fourwayguessed", WHOLE), ("pseudo", WHOLE), ("fourwayid", WHOLE)} <= P.keys():
        continue
    show("rule 11, photos only, captions on top of guessed labels", P["fourwayguessed", WHOLE], P["pseudo", WHOLE])
    votes[11][k] = verdict(P["fourwayguessed", WHOLE], P["pseudo", WHOLE], 0.005)
    rivals = {r: a for r, a in P.items() if r[0] in ("fourwayid", "pseudo")}
    best = max(rivals, key=lambda r: rivals[r][0].mean())
    chosen[k] = best[1]
    ours, rival = run("fourwayguessed", best[1], k), run(*best, k)
    system = both(ours, ours)
    print(f"best photo-only training: {rival}" + (" (LoRA is chosen: no new evidence for rules 12 and 13)" if best[1] == LORA else ""))
    show("rule 12, photos + captions (similarities added), against the best photo-only training", system, rivals[best])
    show("information: the same, vectors added", both(ours, ours, vectors=True), rivals[best])
    show("rule 13, photos only, against the best photo-only training", P["fourwayguessed", best[1]], rivals[best])
    show("information: captions at search time on both sides (rival: untrained captions)", system, both(rival, RAW))
    show("information: captions at search time, against its own photos only", system, P["fourwayguessed", best[1]])
    votes[12][k] = verdict(system, rivals[best], 0)
    votes[13][k] = verdict(P["fourwayguessed", best[1]], rivals[best], 0.005)
print()
for rule, v in votes.items():
    if len(v) == 2:
        print(f"RULE {rule}: {'MET' if min(v.values()) else 'not met'} {v}" + (f", setting {chosen}" if rule > 11 else ""))
