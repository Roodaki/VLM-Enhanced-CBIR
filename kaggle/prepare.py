"""Build an upload folder for kaggle/caption.py.

    python kaggle/prepare.py OUT --pilot --prompts prompts/candidates/*.md
    python kaggle/prepare.py OUT --dataset Caltech-256 --prompts prompts/CHOSEN.md

Files are numbered, so the captioning model never receives class names.
"""

import argparse
import json
import os
import random
import shutil
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlm_cbir.data import data_root  # noqa: E402

EXCLUDE = {"Caltech-256": {"257.clutter"}}  # background noise, not a category
EXT = (".jpg", ".jpeg", ".png")


def listing(dataset):
    root = os.path.join(data_root(), dataset)
    out = []
    for cls in sorted(os.listdir(root)):
        folder = os.path.join(root, cls)
        if os.path.isdir(folder) and cls not in EXCLUDE.get(dataset, ()):
            out += [f"{cls}/{f}" for f in sorted(os.listdir(folder)) if f.lower().endswith(EXT)]
    return out


def pilot():
    """Prompts are compared on Corel and GHIM training images only.

    Test images stay unseen, and Caltech-256 is left out completely so that it
    remains an independent test of the chosen prompt.
    """
    rng = random.Random(0)
    chosen = []
    for dataset, per_class in (("Corel-10K", 5), ("GHIM-10K", 15)):
        by_class = {}
        with open(f"splits/{dataset}.json", encoding="utf-8") as f:
            for p in json.load(f)["train"]:
                by_class.setdefault(p.split("/")[0], []).append(p)
        for cls in sorted(by_class):
            chosen += [(dataset, p) for p in rng.sample(sorted(by_class[cls]), per_class)]
    return chosen


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--dataset", nargs="*", default=[])
    p.add_argument("--prompts", nargs="+", required=True)
    a = p.parse_args()
    items = pilot() if a.pilot else [(d, x) for d in a.dataset for x in listing(d)]
    os.makedirs(os.path.join(a.out, "images"))  # fails if it exists, so nothing is overwritten
    rows = []
    for i, (dataset, path) in enumerate(items):
        src = os.path.join(data_root(), dataset, path)
        file = f"images/{i:06d}{os.path.splitext(path)[1].lower()}"
        shutil.copyfile(src, os.path.join(a.out, file))
        with Image.open(src) as im:
            rows.append(dict(id=f"{i:06d}", file=file, pixels=im.width * im.height))
    prompts = {}
    for path in a.prompts:
        with open(path, encoding="utf-8") as f:
            prompts[os.path.splitext(os.path.basename(path))[0]] = f.read().strip()
    with open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(prompts=prompts, images=rows), f)
    # kept locally only: which number is which image
    with open(a.out.rstrip("/\\") + "_index.json", "w", encoding="utf-8") as f:
        json.dump({r["id"]: list(x) for r, x in zip(rows, items)}, f)
    print(len(items), "images,", round(sum(os.path.getsize(os.path.join(a.out, r["file"])) for r in rows) / 1e6, 1), "MB")
