"""Fine-tune CLIP with LoRA on the train split and evaluate on the test split.

    python -m vlm_cbir.train --dataset Corel-10K --objective unicl --seed 0

Objectives
  zeroshot : no training, pretrained CLIP
  infonce  : captions, no class labels
  unicl    : captions and class labels
  proxy    : class labels, no text (learnable class proxies)
  classid  : UniCL with the uninformative text "class 17" instead of captions
  shuffled : UniCL with captions permuted within each class
All objectives share one schedule. The epoch with the best image-only mAP on the
validation images is kept.
"""

import argparse
import copy
import json
import os
import subprocess
import time

import numpy as np
import torch

from . import data
from .evaluate import evaluate
from .losses import infonce_loss, proxy_loss, unicl_loss
from .metrics import retrieve
from .model import (
    BASE_MODEL,
    INIT_LOGIT_SCALE,
    build_model,
    embed_images,
    embed_texts,
    extract,
    tokenize,
)

OBJECTIVES = ("zeroshot", "infonce", "unicl", "proxy", "classid", "shuffled")
RESULT_DIR = "output/results/v2_clean_split"
CAPTIONS = {"both": ("primary", "extended"), "primary": ("primary",), "extended": ("extended",)}
CONFIG = dict(
    base_model=BASE_MODEL,
    epochs=30,
    batch_size=64,  # contrastive negatives come from these 64 pairs only
    grad_accum=4,
    lr=1e-4,
    weight_decay=0.15,
    lora_rank=8,
    lora_dropout=0.1,
    warmup=0.1,
    max_grad_norm=1.0,
    tune="lora",
    lora_mlp=False,
    augment=False,
    init_scale=INIT_LOGIT_SCALE,
)


def training_texts(objective, items, split, seed):
    if objective == "classid":
        return [f"class {c}" for c in items.labels]
    texts = list(items.captions)
    if objective == "shuffled":
        rng = np.random.default_rng(seed)
        for c in np.unique(items.labels):
            idx = split["train"][items.labels[split["train"]] == c]
            for i, j in zip(idx, rng.permutation(idx)):
                texts[i] = items.captions[j]
    return texts


def fit(model, scale, objective, images, items, split, seed, cfg, device):
    """Train in place and return the per-epoch log."""
    train, val = split["train"], split["val"]
    labels = torch.as_tensor(items.labels, device=device)
    ids, mask = tokenize(training_texts(objective, items, split, seed))
    params = [p for p in model.parameters() if p.requires_grad]
    proxies = None
    if objective == "proxy":
        n = int(items.labels.max()) + 1
        proxies = torch.nn.Parameter(torch.randn(n, 512, device=device))
        params.append(proxies)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_batches = len(train) // cfg["batch_size"]
    n_steps = -(-n_batches // cfg["grad_accum"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=cfg["lr"],
        total_steps=n_steps * cfg["epochs"],
        pct_start=cfg["warmup"],
        final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    rng = np.random.default_rng(seed)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    best, best_state, log = -1.0, None, []
    for epoch in range(1, cfg["epochs"] + 1):
        start, total = time.time(), 0.0
        model.train()
        order = rng.permutation(train)
        for step in range(n_batches):
            idx = order[step * cfg["batch_size"] : (step + 1) * cfg["batch_size"]]
            t = torch.as_tensor(idx)
            y = labels[t.to(device)]
            with torch.amp.autocast(device, enabled=device == "cuda"):
                img = embed_images(model, images[idx], device, cfg["augment"])
                if proxies is None:
                    txt = embed_texts(model, ids[t], mask[t], device)
            if proxies is not None:
                loss = proxy_loss(img, proxies, y, scale)
            elif objective == "infonce":
                loss = infonce_loss(img, txt, scale)
            else:
                loss = unicl_loss(img, txt, y, scale)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is {loss.item()} at epoch {epoch}, step {step}")
            scaler.scale(loss / cfg["grad_accum"]).backward()
            total += loss.item()
            if (step + 1) % cfg["grad_accum"] == 0 or step + 1 == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        val_img, _ = extract(model, images, None, val, device, text=False)
        here = np.arange(len(val))
        val_map = float(retrieve(val_img, items.labels[val], here, here, ks=())["map"].mean())
        log.append(
            dict(
                epoch=epoch,
                train_loss=round(total / n_batches, 5),
                val_map=round(val_map, 6),
                scale=round(scale.exp().item(), 3),
                seconds=round(time.time() - start, 1),
            )
        )
        print(log[-1], flush=True)
        if val_map > best:
            best = val_map
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k in trainable
            }
    model.load_state_dict(best_state, strict=False)
    return log


def git_commit():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "vlm_cbir"], capture_output=True, text=True)
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


COMMIT = git_commit()  # of the code this process loaded


def run(dataset, objective, seed, cfg=CONFIG, result_dir=RESULT_DIR, force=False, caption="both", tag=""):
    parts = [objective] + ([caption] if caption != "both" else []) + ([tag] if tag else [])
    name = "_".join(parts) + f"_seed{seed}"
    file = f"{result_dir}/{dataset}/{name}.json"
    if os.path.exists(file) and not force:
        print("skip", file)
        return
    print("run", dataset, name, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = data.load_items(dataset, CAPTIONS[caption])
    split = data.load_split(dataset, items)
    images = data.load_images(dataset, items.paths)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, scale = build_model(
        device,
        cfg["tune"],
        cfg["lora_rank"],
        cfg["lora_dropout"],
        cfg["lora_mlp"],
        cfg["init_scale"],
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log = []
    if objective != "zeroshot":
        log = fit(model, scale, objective, images, items, split, seed, cfg, device)
    everything = np.arange(len(items.paths))
    img, txt = extract(model, images, tokenize(items.captions), everything, device)
    summary, per_query = evaluate(img, txt, items.labels, split)

    emb = f"output/embeddings/{dataset}"
    os.makedirs(emb, exist_ok=True)
    np.savez(f"{emb}/{name}.npz", img=img.astype(np.float16), txt=txt.astype(np.float16))
    np.savez_compressed(f"{emb}/{name}_per_query.npz", test=split["test"], **per_query)
    if objective != "zeroshot" and cfg["tune"].startswith("lora"):
        model.save_pretrained(f"output/models/v2_clean_split/{dataset}/{name}")
    os.makedirs(os.path.dirname(file), exist_ok=True)
    best = max(log, key=lambda e: e["val_map"])["epoch"] if log else None
    result = dict(
        dataset=dataset,
        objective=objective,
        caption=caption,
        seed=seed,
        commit=COMMIT,
        finished=time.strftime("%Y-%m-%d %H:%M"),
        torch=torch.__version__,
        config=copy.deepcopy(cfg) if log else {"base_model": cfg["base_model"]},
        tag=tag,
        trainable_parameters=n_trainable if log else 0,
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        best_epoch=best,
        results=summary,
        log=log,
    )
    with open(file + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
    os.replace(file + ".tmp", file)
    s = summary["full"]
    print({k: (s[k]["map@10"], s[k]["map"], s[k]["text_weight"]) for k in s if "curves" not in k})
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", required=True)
    p.add_argument("--objective", nargs="+", choices=OBJECTIVES, required=True)
    p.add_argument("--seed", nargs="+", type=int, default=[0])
    p.add_argument("--caption", nargs="+", choices=CAPTIONS, default=["both"])
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override CONFIG; needs --tag")
    p.add_argument("--tag", default="", help="added to the run name")
    p.add_argument("--result-dir", default=RESULT_DIR)
    p.add_argument("--force", action="store_true", help="overwrite existing results")
    a = p.parse_args()
    cfg = dict(CONFIG)
    for item in a.set:
        key, value = item.split("=", 1)
        if key not in cfg:
            p.error(f"unknown setting {key}")
        cfg[key] = value if isinstance(cfg[key], str) else json.loads(value)
    if a.set and not a.tag:
        p.error("--set needs --tag, so that runs with other settings are not mixed up")
    for s in a.seed:
        for d in a.dataset:
            for o in a.objective:
                if o == "zeroshot" and s != a.seed[0]:
                    continue  # deterministic
                for c in a.caption:
                    run(d, o, s, cfg, a.result_dir, a.force, c, a.tag)
