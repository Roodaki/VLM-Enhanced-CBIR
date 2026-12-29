"""Plot training loss and validation mAP: python -m vlm_cbir.plots.loss_curves RUN.json... --out F.png"""

import argparse
import json
import os

import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="result JSON files written by vlm_cbir.train")
p.add_argument("--out", required=True)
args = p.parse_args()

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
for file in args.runs:
    with open(file, encoding="utf-8") as f:
        log = json.load(f)["log"]
    name = os.path.splitext(os.path.basename(file))[0]
    epochs = [e["epoch"] for e in log]
    a.plot(epochs, [e["train_loss"] for e in log], label=name)
    b.plot(epochs, [e["val_map"] for e in log], label=name)
a.set(xlabel="Epoch", ylabel="Training loss")
b.set(xlabel="Epoch", ylabel="Validation mAP (image only)")
b.legend(fontsize=8)
fig.tight_layout()
fig.savefig(args.out, dpi=200)
