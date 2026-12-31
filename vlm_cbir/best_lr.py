"""Print the learning rate, as written in the run name, with the best validation mAP.

    python -m vlm_cbir.best_lr DATASET OBJECTIVE TAG DEFAULT     # reads runs tagged TAG-<rate>, seed 0
"""

import glob
import json
import sys

from .train import RESULT_DIR


def best_lr(dataset, objective, tag, default, result_dir=RESULT_DIR):
    start, end = f"{objective}_{tag}-", "_seed0.json"
    scores = {}
    for file in glob.glob(f"{result_dir}/{dataset}/{start}*{end}"):
        rate = file.replace("\\", "/").rsplit("/", 1)[1][len(start) : -len(end)]
        with open(file, encoding="utf-8") as f:
            scores[rate] = max(e["val_map"] for e in json.load(f)["log"])
    return max(scores, key=scores.get) if scores else default


if __name__ == "__main__":
    print(best_lr(*sys.argv[1:]))
