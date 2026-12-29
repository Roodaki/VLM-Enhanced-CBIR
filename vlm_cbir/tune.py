"""Choose the training settings, then train the final models: python -m vlm_cbir.tune

Rules, fixed before the runs:
* Only Corel-10K validation images decide. The score is the mAP of the fused embeddings with
  validation images as queries and gallery. Test scores are never read here.
* A difference counts only if it exceeds the margin: 0.5 points, or twice the standard
  deviation over three seeds of the starting settings if that is larger.
* Step 1, which weights to train: every mode gets its own learning rate. The simplest mode
  within the margin of the best one is used.
* Step 2, shared settings, one change at a time, UniCL. Additions must gain more than the margin;
  simplifications must only not lose. The accepted changes are combined, and the combination is
  kept only if it is at least as good as the best single setting.
* Step 3, every objective, baselines and controls included, gets its own learning rate
  under the shared settings, so no baseline loses because it was not tuned.
* Learning rates: the search goes on until both neighbours of the best value are tested.
* Final models: three seeds. GHIM-10K uses the Corel-10K settings unchanged, as a test of
  whether they carry over.
Every finished run is stored and skipped, so this can be stopped and started at any time.
"""

import json
import os

import numpy as np

from .train import CHECKPOINT_DIR, CONFIG, RESULT_DIR, keep_awake, only_one_training, run

DATASET = "Corel-10K"
REPORT = f"{RESULT_DIR}/tuning.json"
LRS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
MODES = {  # simplest first, with the learning rates to start from
    "projection": (3e-4, 1e-3, 3e-3),
    "lora_vision": (1e-4, 3e-4, 1e-3),
    "lora": (1e-4, 3e-4, 1e-3),
    "full": (3e-6, 1e-5, 3e-5),
}
SIMPLER = [("grad_accum", 1), ("weight_decay", 0.0)]
ADDED = [
    ("augment", True),
    ("init_scale", 2.303),  # temperature scale 10; the starting setting is 14.3
    ("init_scale", 3.401),  # 30
    ("init_scale", 4.605),  # 100, as in the released CLIP
    ("batch_size", 32),
    ("epochs", 60),
]
SIMPLER_LORA = [("lora_dropout", 0.0), ("lora_rank", 4)]
ADDED_LORA = [("lora_rank", 32), ("lora_mlp", True)]
OBJECTIVES = ("unicl", "infonce", "proxy", "classid", "shuffled")

scores = {}  # everything measured in this process, for the report


def clean(change):
    return {k: change[k] for k in sorted(change) if change[k] != CONFIG[k]}


def tag_of(change):
    show = lambda v: f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    return "_".join(f"{k}-{show(v)}" for k, v in clean(change).items())


def measure(objective, change, seed):
    """Validation score of one run; trains it unless it is already stored."""
    tag = tag_of(change)
    try:
        file = run(DATASET, objective, seed, dict(CONFIG, **change), tag=tag)
    except RuntimeError as e:
        if not str(e).startswith("Loss is"):
            raise
        print("DIVERGED", objective, tag, e, flush=True)
        name = "_".join(filter(None, [objective, tag]))
        if os.path.exists(f"{CHECKPOINT_DIR}/{DATASET}/{name}_seed{seed}.pt"):
            os.remove(f"{CHECKPOINT_DIR}/{DATASET}/{name}_seed{seed}.pt")
        return 0.0
    with open(file, encoding="utf-8") as f:
        return max(json.load(f)["results"]["test"]["val_weight_curves"]["fused"].values())


def score(objective, change, seed=0):
    key = f"{objective} {tag_of(change) or 'start'} seed{seed}"
    if key not in scores:
        scores[key] = measure(objective, change, seed)
        save({"finished": False})
    return scores[key]


def save(extra):
    with open(REPORT + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump({**extra, "validation_map": scores}, f, indent=1)
    os.replace(REPORT + ".tmp", REPORT)


def search(objective, change, start, key="lr"):
    """Best value of a learning rate whose two neighbours were also tested, and its score."""
    tried = {v: score(objective, {**change, key: v}) for v in start}
    while True:
        best = max(tried, key=tried.get)
        i = LRS.index(best)
        new = [v for v in LRS[max(i - 1, 0) : i + 2] if v not in tried]
        if not new:
            return best, tried[best]
        tried |= {v: score(objective, {**change, key: v}) for v in new}


def choose():
    """Run steps 1 to 3 and return the settings of every objective."""
    noise = float(np.std([score("unicl", {}, s) for s in (0, 1, 2)], ddof=1))
    margin = max(0.005, 2 * noise)

    modes = {m: search("unicl", {"tune": m}, lrs) for m, lrs in MODES.items()}
    top = max(s for _, s in modes.values())
    mode = next(m for m in MODES if modes[m][1] >= top - margin)
    lr, base = modes[mode]
    start = {"tune": mode, "lr": lr}

    lora = mode.startswith("lora")
    found = {}  # setting -> (score, value), the best accepted value of each setting
    for options, needed in (
        (SIMPLER + SIMPLER_LORA * lora, base),
        (ADDED + ADDED_LORA * lora, base + margin),
    ):
        for k, v in options:
            s = score("unicl", {**start, k: v})
            if s >= needed and s > found.get(k, (0,))[0]:
                found[k] = (s, v)
    shared = {k: v for k, (_, v) in found.items()}
    if len(found) > 1:
        k = max(found, key=lambda k: found[k][0])
        if score("unicl", {**start, **shared}) < found[k][0]:
            shared = {k: found[k][1]}
    shared["tune"] = mode

    i = LRS.index(lr)
    near = LRS[max(i - 1, 0) : i + 2]
    final = {}
    for o in OBJECTIVES:
        own = dict(shared)
        if o == "proxy":  # the class vectors start random, so they need their own, higher rate
            own["proxy_lr"] = search(o, {**own, "lr": lr}, (1e-3, 1e-2, 1e-1), "proxy_lr")[0]
        final[o] = {**own, "lr": search(o, own, near)[0]}
    save({"finished": True, "seed_noise": noise, "margin": margin, "chosen": final})
    return final


def train_final(final):
    for seed in (0, 1, 2):
        for dataset in ("Corel-10K", "GHIM-10K"):
            for o in OBJECTIVES:
                run(dataset, o, seed, dict(CONFIG, **final[o]), tag="tuned")
            for o in ("unicl", "infonce"):
                for caption in ("primary", "extended"):
                    run(dataset, o, seed, dict(CONFIG, **final[o]), caption=caption, tag="tuned")


if __name__ == "__main__":
    lock = only_one_training()
    keep_awake()
    chosen = choose()
    print("CHOSEN", chosen, flush=True)
    train_final(chosen)
