"""Plot training loss and validation mAP: python -m vlm_cbir.plots.loss_curves RUN.json... --out F.png"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# One fixed colour per objective, so that figures can be compared. Order tested for colour blindness.
STYLE = {
    "unicl": ("#257de0", "UniCL: captions + labels"),
    "proxy": ("#f47230", "Proxy: labels only"),
    "infonce": ("#00b894", "InfoNCE: captions only"),
    "classid": ("#f2a600", "UniCL with class numbers as text"),
    "shuffled": ("#ee7fac", "UniCL with shuffled captions"),
}
INK, MUTED = "#191919", "#666666"

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="result JSON files written by vlm_cbir.train")
p.add_argument("--out", required=True)
args = p.parse_args()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
runs = [json.load(open(f, encoding="utf-8")) for f in args.runs]
runs = [r for r in runs if r["log"]]
same = len({r["objective"] for r in runs}) == len(runs)
for file, r in zip(args.runs, runs):
    color, label = STYLE[r["objective"]] if same else (None, os.path.basename(file)[:-5])
    x = [e["epoch"] for e in r["log"]]
    y = [100 * e["val_map"] for e in r["log"]]
    a.plot(x, [e["train_loss"] for e in r["log"]], color=color, lw=2)
    b.plot(x, y, color=color, lw=2, label=label)
    top = max(range(len(y)), key=y.__getitem__)
    b.plot(x[top], y[top], "o", ms=8, color=color, mec="white", mew=2)
    others = [100 * o["log"][top]["val_map"] for o in runs if o is not r and top < len(o["log"])]
    crowded = any(0 <= v - y[top] < 4 for v in others)  # another curve just above: label below
    b.annotate(f"{y[top]:.1f}", (x[top], y[top]), (0, -17 if crowded else 7), textcoords="offset points", ha="center")
a.set_title("Training loss (scales differ between objectives)", loc="left", fontsize=10)
b.set_title("Validation mAP, image only (%), best epoch marked", loc="left", fontsize=10)
for ax in (a, b):
    ax.set_xlabel("Epoch")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
b.margins(y=0.12)
fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
fig.tight_layout(rect=(0, 0.08 if len(runs) < 4 else 0.12, 1, 1))
fig.savefig(args.out, dpi=200)
