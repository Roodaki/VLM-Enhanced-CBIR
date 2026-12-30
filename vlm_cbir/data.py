"""Captions, cached images and leak-free train/val/test splits.

    python -m vlm_cbir.data Corel-10K GHIM-10K     # build cache and splits
"""

import collections
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image
from tqdm import tqdm

CAPTION_DIR = "output/captions"
CACHE_DIR = "output/cache"
SPLIT_DIR = "splits"
SPLIT_SEED = 0
# Name on the command line -> end of the caption file name. "" are the captions of the first draft.
CAPTION_SETS = {"": "", "qwen": "_qwen3-vl-8b_sentences"}
VAL_FRACTION, TEST_FRACTION = 0.1, 0.2
# "Corel-10K-unseen" is Corel-10K split by class: 60/20/20% of the classes, none shared.
UNSEEN = "-unseen"
UNSEEN_VAL, UNSEEN_TEST = 0.2, 0.2


def load_env(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env; real environment variables win."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, sep, value = line.strip().partition("=")
                if sep and not key.startswith("#"):
                    os.environ.setdefault(key, value)


def data_root() -> str:
    load_env()
    root = os.environ.get("CBIR_DATA_ROOT")
    if not root:
        raise RuntimeError("Set CBIR_DATA_ROOT (see .env.example).")
    return root


def parse_caption(raw: str) -> dict:
    """Parse the VLM reply. Falls back to field-wise regex for invalid JSON."""
    text = raw.replace("```json", "").replace("```", "").strip()
    try:
        d = json.loads(text)
        return {k: str(d.get(k, "")).strip() for k in ("primary", "extended")}
    except (json.JSONDecodeError, AttributeError):
        pass
    out = {}
    for key in ("primary", "extended"):
        m = re.search(rf'"{key}"\s*:\s*"(.*?)"?\s*,?\s*(?:\n|\}}|$)', text)
        out[key] = m.group(1).strip() if m else ""
    return out if out["primary"] else {"primary": text, "extended": ""}


@dataclass
class Items:
    paths: list[str]
    labels: np.ndarray  # integer class per image
    captions: list[str]


def join_fields(parts: list[str]) -> str:
    """Sentences are joined with a space and tags with a comma, as when the prompts were compared."""
    text = parts[0]
    for p in parts[1:]:
        text += (" " if text.endswith(".") else ", ") + p
    return text


def load_items(dataset: str, fields: tuple[str, ...] = ("primary", "extended"), captions: str = "") -> Items:
    """Items in the order of the first caption file, whichever captions are asked for: image cache
    and embeddings are stored by position, so another order would pair images with wrong captions.
    """
    base = f"{CAPTION_DIR}/{dataset.removesuffix(UNSEEN)}_captions"
    first = f"{base}.json"
    if not os.path.exists(first):  # Caltech-256 was only captioned with the new prompt
        captions, first = "qwen", f"{base}{CAPTION_SETS['qwen']}.json"
    with open(first, encoding="utf-8") as f:
        raw = json.load(f)
    file = f"{base}{CAPTION_SETS[captions]}.json"
    if file != first:
        order = list(raw["images"])
        with open(file, encoding="utf-8") as f:
            raw = json.load(f)
        if set(order) != set(raw["images"]):
            raise ValueError(f"{file} and {first} do not describe the same images")
        raw["images"] = {p: raw["images"][p] for p in order}
    models = raw["metadata"]["models_evaluated"]
    if len(models) != 1:
        raise ValueError(f"Expected one captioning model, got {models}")
    paths = list(raw["images"])
    names = [m["class_label"] for m in raw["images"].values()]
    index = {c: i for i, c in enumerate(sorted(set(names)))}
    caps = [m["captions"][models[0]] for m in raw["images"].values()]
    return Items(
        paths,
        np.array([index[c] for c in names]),
        [join_fields([c[k] for k in fields]) for c in caps],
    )


def load_images(dataset: str, paths: list[str]) -> np.ndarray:
    """CLIP-resized uint8 images (N, 3, 224, 224), cached on disk."""
    dataset = dataset.removesuffix(UNSEEN)
    file = f"{CACHE_DIR}/{dataset}_224.npy"
    if not os.path.exists(file):
        os.makedirs(CACHE_DIR, exist_ok=True)
        root = os.path.join(data_root(), dataset)
        tmp = file + ".tmp.npy"
        arr = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.uint8, shape=(len(paths), 3, 224, 224)
        )
        for i, p in enumerate(tqdm(paths, desc=f"Caching {dataset}")):
            arr[i] = resize_crop(Image.open(os.path.join(root, p)))
        arr.flush()
        del arr
        os.replace(tmp, file)
    images = np.load(file, mmap_mode="r")
    if len(images) != len(paths):
        raise RuntimeError(f"{file} does not match the captions; delete it.")
    return images


def resize_crop(image: Image.Image, size: int = 224) -> np.ndarray:
    """CLIP preprocessing: bicubic resize of the short side, centre crop."""
    image = image.convert("RGB")
    w, h = image.size
    if w <= h:
        w2, h2 = size, int(size * h / w)
    else:
        w2, h2 = int(size * w / h), size
    image = image.resize((w2, h2), Image.Resampling.BICUBIC)
    left, top = (w2 - size) // 2, (h2 - size) // 2
    return np.asarray(image.crop((left, top, left + size, top + size))).transpose(
        2, 0, 1
    )


def make_split(images: np.ndarray, labels: np.ndarray) -> dict[str, list[int]]:
    """Per-class 70/10/20 split. Identical images always share one side.

    Images that appear in two classes go to train: as queries their label would be ambiguous.
    """
    groups = collections.defaultdict(list)
    for i in range(len(labels)):
        groups[(labels[i], hashlib.md5(images[i].tobytes()).hexdigest())].append(i)
    by_class = collections.defaultdict(list)
    for (label, _), members in groups.items():
        by_class[label].append(members)
    times = collections.Counter(h for _, h in groups)
    ambiguous = {i for (_, h), members in groups.items() if times[h] > 1 for i in members}

    rng = random.Random(SPLIT_SEED)
    split = {"train": [], "val": [], "test": []}
    for label in sorted(by_class):
        members = by_class[label]
        rng.shuffle(members)
        n = sum(map(len, members))
        want = {"test": round(TEST_FRACTION * n), "val": round(VAL_FRACTION * n)}
        got = collections.Counter()
        for g in members:
            side = next((s for s in want if got[s] + len(g) <= want[s]), "train")
            if g[0] in ambiguous:
                side = "train"
            got[side] += len(g)
            split[side].extend(g)
    return {k: sorted(v) for k, v in split.items()}


def make_unseen_split(labels: np.ndarray) -> dict[str, list[int]]:
    """Whole classes go to train, val or test, so test classes were never trained on."""
    classes = np.random.default_rng(SPLIT_SEED).permutation(np.unique(labels))
    n_val, n_test = round(UNSEEN_VAL * len(classes)), round(UNSEEN_TEST * len(classes))
    sides = dict(test=classes[:n_test], val=classes[n_test : n_test + n_val], train=classes[n_test + n_val :])
    return {k: np.flatnonzero(np.isin(labels, sides[k])).tolist() for k in ("train", "val", "test")}


def load_split(dataset: str, items: Items) -> dict[str, np.ndarray]:
    file = f"{SPLIT_DIR}/{dataset}.json"
    if not os.path.exists(file):
        if dataset.endswith(UNSEEN):
            split = make_unseen_split(items.labels)
        else:
            split = make_split(load_images(dataset, items.paths), items.labels)
        os.makedirs(SPLIT_DIR, exist_ok=True)
        with open(file, "w", encoding="utf-8", newline="\n") as f:
            json.dump({k: [items.paths[i] for i in v] for k, v in split.items()}, f)
    with open(file, encoding="utf-8") as f:
        named = json.load(f)
    where = {p: i for i, p in enumerate(items.paths)}
    return {k: np.array([where[p] for p in v]) for k, v in named.items()}


if __name__ == "__main__":
    for name in sys.argv[1:]:
        its = load_items(name)
        print(name, {k: len(v) for k, v in load_split(name, its).items()})
