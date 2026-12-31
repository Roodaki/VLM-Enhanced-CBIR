"""Exploratory, designed after few_labels.py was seen: are captions worth twice the labels?

Photos only, Corel-10K validation, seed 0: K labels per class with captions minus 2K labels without.
Run from the project root. Decides nothing.
"""

import contextlib
import io
import sys

sys.argv = ["shared_space.py", "Corel-10K"]
sys.path.insert(0, "output/results/analysis_2026-12-30")
with contextlib.redirect_stdout(io.StringIO()):
    from shared_space import ap, load, show, sim


def photos(run):
    return ap(sim(load(run, "img"))), [1.0]


for k in (4, 8):
    show(f"{k} labels per class with captions minus {2 * k} without",
         photos(f"fourway_siglip2_qwen_{k}shot"), photos(f"fourwayid_siglip2_qwen_{2 * k}shot"))
