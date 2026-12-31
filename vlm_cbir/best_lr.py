"""Print the learning rate, as written in the run name, with the best validation mAP.

    python -m vlm_cbir.best_lr DATASET OBJECTIVE TAG DEFAULT         # reads runs tagged TAG-<rate>, seed 0
    python -m vlm_cbir.best_lr DATASET OBJECTIVE TAG DEFAULT --next  # the rate to try next, or nothing

The search starts at DEFAULT and ends when both neighbours of the best rate are tested, as in tune.py.
"""

import glob
import json
import sys

from .train import RESULT_DIR


GRID = ("1e-6", "3e-6", "1e-5", "3e-5", "1e-4", "3e-4", "1e-3", "3e-3")


def scores_of(dataset, objective, tag, result_dir=RESULT_DIR):
    start, end = f"{objective}_{tag}-", "_seed0.json"
    scores = {}
    for file in glob.glob(f"{result_dir}/{dataset}/{start}*{end}"):
        rate = file.replace("\\", "/").rsplit("/", 1)[1][len(start) : -len(end)]
        with open(file, encoding="utf-8") as f:
            scores[rate] = max(e["val_map"] for e in json.load(f)["log"])
    return scores


def best_lr(dataset, objective, tag, default, result_dir=RESULT_DIR):
    scores = scores_of(dataset, objective, tag, result_dir)
    return max(scores, key=scores.get) if scores else default


def next_lr(dataset, objective, tag, default, result_dir=RESULT_DIR):
    scores = scores_of(dataset, objective, tag, result_dir)
    if not scores:
        return default
    i = GRID.index(max(scores, key=scores.get))
    return next((r for r in GRID[max(i - 1, 0) : i + 2] if r not in scores), "")


if __name__ == "__main__":
    if sys.argv[-1] == "--next":
        print(next_lr(*sys.argv[1:-1]))
    else:
        print(best_lr(*sys.argv[1:]))
