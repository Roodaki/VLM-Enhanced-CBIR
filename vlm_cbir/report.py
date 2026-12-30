"""Summarise finished runs: python -m vlm_cbir.report > output/results/v2_clean_split/SUMMARY.md

Tables give the mean over seeds (and standard deviation when there are several).
Comparisons give paired differences with 95% intervals from a bootstrap that
resamples classes, then queries within them, because queries of one class are
not independent. Seeds are averaged per query first, so the intervals describe
query sampling, not seed noise; the seed range is shown next to them.
"""

import collections
import glob
import json
import os

import numpy as np

from . import data
from .train import RESULT_DIR

VARIANTS = ("image", "text", "fused", "fused_late", "gallery_text")


def load(dataset):
    runs = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{RESULT_DIR}/{dataset}/*.json")):
        name, seed = os.path.basename(f)[:-5].rsplit("_seed", 1)
        with open(f, encoding="utf-8") as fh:
            result = json.load(fh)
        if result.get("tag") not in (None, "", "tuned"):
            continue  # screening runs are judged on validation images only, see tuning.json
        result = result["results"]
        q = np.load(f"output/embeddings/{dataset}/{name}_seed{seed}_per_query.npz")
        runs[name][int(seed)] = (result, {k: q[k] for k in q.files})
    return runs


def bootstrap(diff, labels, n=5000, seed=0):
    """95% interval of the mean of `diff`, resampling classes then queries."""
    rng = np.random.default_rng(seed)
    parts = [diff[labels == c] for c in np.unique(labels)]
    sizes = np.array([len(p) for p in parts])
    means = np.empty(n)
    if len(set(sizes)) > 1:  # Caltech-256
        c, m = len(parts), sizes.max()
        padded = np.stack([np.pad(p, (0, m - len(p))) for p in parts])
        for i in range(n):
            k = rng.integers(0, c, c)
            pick = (rng.random((c, m)) * sizes[k, None]).astype(int)
            used = np.arange(m) < sizes[k, None]
            means[i] = np.take_along_axis(padded[k], pick, 1)[used].mean()
        return np.percentile(means, [2.5, 97.5])
    groups = np.stack(parts)
    c, m = groups.shape
    for i in range(n):
        g = groups[rng.integers(0, c, c)]
        means[i] = np.take_along_axis(g, rng.integers(0, m, (c, m)), 1).mean()
    return np.percentile(means, [2.5, 97.5])


def compare(runs, labels, a, b, metric="map", proto="test"):
    """Row for a minus b, where a and b are (run name, variant)."""
    if a[0] not in runs or b[0] not in runs:
        return None
    seeds = sorted(set(runs[a[0]]) & set(runs[b[0]]))
    if "zeroshot" in (a[0].split("_")[0], b[0].split("_")[0]):
        seeds = sorted(set(runs[a[0]]) | set(runs[b[0]]))

    def get(run, s):
        by_seed = runs[run[0]]
        return by_seed.get(s, by_seed[min(by_seed)])[1][f"{proto}/{run[1]}/{metric}"]

    d = np.stack([get(a, s).astype(float) - get(b, s) for s in seeds])
    y = labels[next(iter(runs[a[0]].values()))[1]["test"]]
    lo, hi = bootstrap(d.mean(0), y)
    per_seed = d.mean(1) * 100
    return (
        f"| {a[0]} {a[1]} vs {b[0]} {b[1]} | {d.mean() * 100:+.2f} | [{lo * 100:+.2f}, {hi * 100:+.2f}] "
        f"| {per_seed.min():+.2f} to {per_seed.max():+.2f} | {len(seeds)} |"
    )


def pairs(names):
    out = [((n, "fused"), (n, "image")) for n in names]
    out += [((n, "gallery_text"), (n, "image")) for n in names]
    for v in ("image", "fused"):
        out += [((n, v), ("zeroshot", v)) for n in names if n != "zeroshot"]
        for t in ("", "_tuned"):
            for other in ("infonce", "proxy", "classid", "shuffled"):
                out.append(((f"unicl{t}", v), (other + t, v)))
            for other in ("classid", "unicl", "joint"):
                out.append(((f"twopart{t}", v), (other + t, v)))
            for base in ("zeroshot", "unicl", "infonce"):
                for field in ("primary", "extended"):
                    out.append(((base + t, v), (f"{base}_{field}{t}", v)))
    return [p for p in out if not (p[0][0].startswith("zeroshot") and p[0][1] == p[1][1] == "image")]


def main():
    print("# Results on the clean split\n\nValues are percentages. See the README for the protocol.")
    for dataset in ("Corel-10K", "Corel-10K-unseen", "GHIM-10K"):
        runs, labels = load(dataset), data.load_items(dataset).labels
        for proto, metric in (("test", "map"), ("full", "map"), ("full", "map@10")):
            print(f"\n## {dataset}, gallery `{proto}`, {metric}\n\n| Run | Seeds | " + " | ".join(VARIANTS) + " |")
            print("|---|---|" + "---|" * len(VARIANTS))
            for name, by_seed in runs.items():
                cells = []
                for v in VARIANTS:
                    x = [100 * r[0][proto][v][metric] for r in by_seed.values()]
                    cells.append(f"{np.mean(x):.2f}" + (f" ± {np.std(x, ddof=1):.2f}" if len(x) > 1 else ""))
                print(f"| {name} | {len(by_seed)} | " + " | ".join(cells) + " |")
        print(f"\n## {dataset}, paired differences in mAP (points), gallery `test`\n")
        print("| Comparison | Difference | 95% interval | Range over seeds | Seeds |\n|---|---|---|---|---|")
        for a, b in pairs(list(runs)):
            row = compare(runs, labels, a, b)
            if row:
                print(row)


if __name__ == "__main__":
    main()
