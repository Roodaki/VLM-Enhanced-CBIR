"""Few labels: do captions help training when most photos have no label? python few_labels.py (from the project root).

SigLIP 2, Corel-10K, seed 0, validation images. Applies the rules in CLAUDE.md, written before any
of these runs. "fourway" trains with all captions, "fourwayid" is its control without captions.
Levels that are not finished yet are skipped; "all" labels is shown for comparison and decides nothing.
"""

import contextlib
import io
import json
import os
import sys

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


def file(run):
    return f"output/results/v2_clean_split/Corel-10K/{run}_seed0.json"


def last_epoch(run):
    with open(file(run)) as f:
        log = json.load(f)["log"]
    best = max(e["val_map"] for e in log)
    return f"{run}: best epoch {100 * best:.1f}, last epoch {100 * log[-1]['val_map']:.1f} photos only"


def verdict(a, b):
    """+1 better by more than 0.5 points with the interval above zero, -1 interval below zero, else 0."""
    d = (a[0] - b[0]).astype(float)
    lo, hi = bootstrap(d, y, 2000)
    return 1 if d.mean() > 0.005 and lo > 0 else -1 if hi < 0 else 0


FULL, CONTROL, RAW = "fourway_siglip2_qwen", "fourwayid_siglip2_qwen", "zeroshot_siglip2_qwen"
raw = system(RAW, RAW)
votes = {1: {}, 2: {}}
for k in (4, 8, 16, "all"):
    tag = "" if k == "all" else f"_{k}shot"
    if not all(os.path.exists(file(r + tag)) for r in (FULL, CONTROL)):
        print(f"{k} labels per class: not finished\n")
        continue
    print(f"--- {k} labels per class")
    print(last_epoch(FULL + tag), "|", last_epoch(CONTROL + tag))
    full, control = system(FULL + tag, FULL + tag), system(CONTROL + tag, CONTROL + tag)
    base = max((control, raw), key=lambda s: s["photos only"][0].mean())
    print("baseline:", "control" if base is control else "untrained model")
    show("rule 1, photos only, with against without captions in training", full["photos only"], base["photos only"])
    for way in ("similarities added", "vectors added"):
        show(f"rule 2, with captions at search time ({way}), against baseline photos only", full[way], base["photos only"])
    late = system(CONTROL + tag if base is control else RAW, RAW)  # untrained captions, added at search time only
    show("both sides with captions at search time, similarities added", full["similarities added"], late["similarities added"])
    show("captions only, against untrained", full["captions only"], raw["captions only"])
    if k != "all":
        votes[1][k] = verdict(full["photos only"], base["photos only"])
        votes[2][k] = verdict(full["similarities added"], base["photos only"])
    print(flush=True)
for rule, v in votes.items():
    if len(v) == 3:
        met = sum(x == 1 for x in v.values()) >= 2 and min(v.values()) >= 0
        print(f"RULE {rule}: {'MET' if met else 'not met'} {v}")
if os.path.exists(file(FULL + "_0shot")):
    none = system(FULL + "_0shot", FULL + "_0shot")
    print(last_epoch(FULL + "_0shot"))
    show("rule 3, no labels, photos only against untrained", none["photos only"], raw["photos only"])
    show("no labels, with captions at search time, against untrained with captions", none["similarities added"], raw["similarities added"])
    print(f"RULE 3: {'MET' if verdict(none['photos only'], raw['photos only']) == 1 else 'not met'}")

# The two controls (rules 5 to 7 in CLAUDE.md, written before they were built).
LABELLED, GUESSED = "fourwaylabelled_siglip2_qwen", "pseudo_siglip2_qwen"
votes = {5: {}, 6: {}}
for k in (4, 8):
    tag = f"_{k}shot"
    if not all(os.path.exists(file(r + tag)) for r in (LABELLED, GUESSED)):
        print(f"controls with {k} labels per class: not finished")
        continue
    print(f"\n--- controls, {k} labels per class")
    print(last_epoch(LABELLED + tag), "|", last_epoch(GUESSED + tag))
    full, control, text = (system(r + tag, r + tag) for r in (FULL, CONTROL, LABELLED))
    guessed = system(GUESSED + tag, RAW)  # untrained captions, if added at search time
    rival = max((guessed, control), key=lambda s: s["photos only"][0].mean())
    print("rival of rule 6:", "guessed labels" if rival is guessed else "labelled photos only")
    show("rule 5, labelled photos only, captions against class numbers", text["photos only"], control["photos only"])
    show("rule 6, all photos, captions against the rival", full["photos only"], rival["photos only"])
    show("information: captions of all photos against captions of labelled photos", full["photos only"], text["photos only"])
    show("information: guessed labels against labelled photos only", guessed["photos only"], control["photos only"])
    show("information: rule 6 with captions at search time on both sides", full["similarities added"], guessed["similarities added"])
    votes[5][k] = verdict(text["photos only"], control["photos only"])
    votes[6][k] = verdict(full["photos only"], rival["photos only"])
for rule, v in votes.items():
    if len(v) == 2:
        print(f"RULE {rule}: {'MET' if min(v.values()) == 1 else 'not met'} {v}")

# Guessed labels and captions together (rules 8 and 9 in CLAUDE.md, written before it was built).
TOGETHER = "fourwayguessed_siglip2_qwen"
votes = {8: {}, 9: {}}
for k in (4, 8):
    tag = f"_{k}shot"
    if not os.path.exists(file(TOGETHER + tag)):
        print(f"guessed labels and captions together, {k} labels per class: not finished")
        continue
    print(f"\n--- guessed labels and captions together, {k} labels per class")
    print(last_epoch(TOGETHER + tag), "|", last_epoch(GUESSED + tag))
    both, full = (system(r + tag, r + tag) for r in (TOGETHER, FULL))
    guessed = system(GUESSED + tag, RAW)
    show("rule 8, photos only, against guessed labels without captions", both["photos only"], guessed["photos only"])
    for way in ("similarities added", "vectors added"):
        show(f"rule 9, with captions at search time ({way}), against guessed labels photos only", both[way], guessed["photos only"])
    show("with captions at search time on both sides, similarities added", both["similarities added"], guessed["similarities added"])
    show("information: photos only, against captions without guessed labels", both["photos only"], full["photos only"])
    votes[8][k] = verdict(both["photos only"], guessed["photos only"])
    lead = (both["similarities added"][0] - guessed["photos only"][0]).astype(float)
    votes[9][k] = int(bootstrap(lead, y, 2000)[0] > 0)
for rule, v in votes.items():
    if len(v) == 2:
        print(f"RULE {rule}: {'MET' if min(v.values()) == 1 else 'not met'} {v}")
