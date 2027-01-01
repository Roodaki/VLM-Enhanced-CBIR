"""Fine-tune CLIP with LoRA on the train split and evaluate on the test split.

    python -m vlm_cbir.train --dataset Corel-10K --objective unicl --seed 0

Objectives
  zeroshot : no training, pretrained CLIP
  infonce  : captions, no class labels
  unicl    : captions and class labels
  proxy    : class labels, no text (learnable class proxies)
  classid  : UniCL with the uninformative text "class 17" instead of captions
  shuffled : UniCL with captions permuted within each class
  fourway  : UniCL plus direct photo-photo and caption-caption terms
  fourwayid: the same loss with the text "class 17" instead of captions
  photoonly: only the photo-photo term; the text encoder is never used or trained
With --shots K only K training photos per class keep their label. "fourway" then fills half of each
batch with labelled photos and half with unlabelled ones, which match nothing but their own caption,
as in UniCL. "fourwayid" and "photoonly" have no captions and can use the labelled photos only.
Three more exist only with --shots:
  fourwaylabelled: "fourway" on the labelled photos and their captions only
  pseudo   : "fourwayid" on all photos; the finished "fourwayid" run guesses the missing labels
  fourwayguessed : "pseudo" with captions as text, so labels are guessed and captions are used
All objectives share one schedule. The epoch with the best image-only mAP on the
validation images is kept.

A checkpoint is written after every epoch (every fifth epoch for full fine-tuning, where
one takes 2.4 GB) and removed when the run ends. If the process stops for any reason, the same
command continues from the last checkpoint with the same result as without the stop.
"""

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from . import data
from .evaluate import evaluate
from .losses import four_way_loss, infonce_loss, proxy_loss, same_side_loss, two_part_loss, unicl_loss
from .metrics import retrieve
from .model import (
    BASE_MODEL,
    INIT_LOGIT_SCALE,
    build_model,
    embed_images,
    embed_texts,
    extract,
    extract_texts,
    tokenize,
)

OBJECTIVES = ("zeroshot", "infonce", "unicl", "proxy", "classid", "shuffled", "twopart", "joint", "twostage", "fourway", "fourwayid", "photoonly", "fourwaylabelled", "pseudo", "fourwayguessed")
GUESSING = ("pseudo", "fourwayguessed")
FEW_LABELS_ONLY = ("fourwaylabelled", *GUESSING)
RESULT_DIR = "output/results/v2_clean_split"
CHECKPOINT_DIR = "output/checkpoints"
LARGE_CHECKPOINT_EVERY = 5  # epochs, for more than 20 M trained parameters
CAPTIONS = {"both": ("primary", "extended"), "primary": ("primary",), "extended": ("extended",)}
CONFIG = dict(
    base_model=BASE_MODEL,  # or siglip.NAME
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
    proxy_lr=None,  # learning rate of the class vectors in "proxy"; None: same as lr
    image_model=None,  # None: CLIP's own image encoder; "convnext" or "resnet50": see convnext.py, resnet.py
    shots=None,  # labelled training photos per class; None: all, 0: none. Set with --shots
    image_lr=None,  # learning rate of the image side with tune=full_image; the text side keeps lr
    new_lr=None,  # learning rate of the new caption layer of these two; None: same as lr
)


def training_texts(objective, items, split, seed, labels=None):
    """labels: what training may know of the labels, if that is less than items.labels."""
    labels = items.labels if labels is None else labels
    if objective in ("classid", "fourwayid", "pseudo"):
        return [f"class {c}" for c in labels]
    texts = list(items.captions)
    if objective == "shuffled":
        rng = np.random.default_rng(seed)
        for c in np.unique(items.labels):
            idx = split["train"][items.labels[split["train"]] == c]
            for i, j in zip(idx, rng.permutation(idx)):
                texts[i] = items.captions[j]
    return texts


def hide_labels(labels, train, shots, seed):
    """Labels that training may see, the labelled training photos and the unlabelled ones.

    An unlabelled photo gets a number of its own, so that it matches nothing but itself. The photos
    drawn for few shots are part of those drawn for more shots.
    """
    known = labels.max() + 1 + np.arange(len(labels))
    rng, chosen = np.random.default_rng(seed), []
    for c in np.unique(labels[train]):
        chosen.extend(rng.permutation(train[labels[train] == c])[:shots])
    chosen = np.array(sorted(chosen), dtype=int)
    known[chosen] = labels[chosen]
    return known, chosen, np.setdiff1d(train, chosen)


def few_label_batch(labelled, unlabelled, size, rng):
    """Half labelled, half unlabelled photos; all of one kind if the other is empty."""
    n = size if not len(unlabelled) else size // 2 if len(labelled) else 0
    parts = [(labelled, n), (unlabelled, size - n)]
    return np.concatenate([rng.choice(pool, k, replace=False) for pool, k in parts if k])


def guess_labels(x, known, labelled, unlabelled):
    """A copy of known in which every unlabelled photo has the label that the labelled ones vote for.

    x: normalised photo embeddings. A vote weighs more the more similar the two photos are.
    """
    classes = np.unique(known[labelled])
    weight = np.exp(np.exp(INIT_LOGIT_SCALE) * (x[unlabelled] @ x[labelled].T))
    votes = np.stack([weight[:, known[labelled] == c].sum(1) for c in classes], 1)
    guessed = known.copy()
    guessed[unlabelled] = classes[votes.argmax(1)]
    return guessed


def finished_photos(dataset, name):
    """Image embeddings of a finished run: classid for "twostage", fourwayid for GUESSING."""
    x = np.load(f"output/embeddings/{dataset}/{name}.npz")["img"].astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def save_checkpoint(file, state):
    """Write to a temporary file first, so a crash cannot damage the last good checkpoint."""
    os.makedirs(os.path.dirname(file), exist_ok=True)
    tensors = [v for part in (state["model"], state["best_state"]) for v in part.values()]
    tensors += [v for p in state["opt"]["state"].values() for v in p.values() if torch.is_tensor(v)]
    if shutil.disk_usage(".").free < sum(v.nbytes for v in tensors) + 1e9:
        print("WARNING: disk nearly full, checkpoint skipped, training goes on", flush=True)
        return
    with open(file + ".tmp", "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(file + ".tmp", file)


def fit(model, scale, objective, images, items, split, seed, cfg, device, checkpoint=None, signature=None, fixed=None, teacher=None):
    """Train in place and return the per-epoch log and the epochs after which it was resumed.

    fixed: image embeddings of a finished image encoder. Then only the text encoder learns, and
    the epoch is chosen by text-only instead of image-only validation mAP.
    teacher: image embeddings of the model that guesses the missing labels for GUESSING.
    """
    train, val = split["train"], split["val"]
    visible = items.labels
    if cfg["shots"] is None and objective in FEW_LABELS_ONLY:
        raise ValueError(f"{objective} needs --shots")
    if cfg["shots"] is not None:
        allowed = ("fourway", "fourwayid", "photoonly", *FEW_LABELS_ONLY)
        if objective not in allowed or (objective != "fourway" and not cfg["shots"]):
            raise ValueError(f"{objective} cannot train with {cfg['shots']} labelled photos per class")
        visible, labelled, unlabelled = hide_labels(items.labels, train, cfg["shots"], seed)
        if objective in GUESSING:
            visible = guess_labels(teacher, visible, labelled, unlabelled)
            right = (visible[unlabelled] == items.labels[unlabelled]).mean()  # reported, never used
            print(f"{100 * right:.1f}% of the guessed labels are right", flush=True)
        elif objective != "fourway":
            unlabelled = unlabelled[:0]
        print(f"{len(labelled)} labelled and {len(unlabelled)} unlabelled training photos", flush=True)
    labels = torch.as_tensor(visible, device=device)
    ids, mask = tokenize(training_texts(objective, items, split, seed, visible), cfg["base_model"])
    two_texts = objective in ("twopart", "joint")
    if two_texts:
        class_ids, class_mask = tokenize(training_texts("classid", items, split, seed), cfg["base_model"])
    params = [p for p in model.parameters() if p.requires_grad]
    proxies = None
    if objective == "proxy":
        n = int(items.labels.max()) + 1
        proxies = torch.nn.Parameter(torch.randn(n, 512, device=device))
        params.append(proxies)
    groups = [dict(params=params, lr=cfg["lr"])]
    if (cfg["tune"] == "full_image") != bool(cfg["image_lr"]):
        raise ValueError("tune=full_image and image_lr belong together")
    if cfg["image_lr"]:
        image = [p for n, p in model.named_parameters() if "vision_model" in n and p.requires_grad]
        rest = [p for p in params if all(p is not q for q in image)]
        groups = [dict(params=rest, lr=cfg["lr"]), dict(params=image, lr=cfg["image_lr"])]
    if cfg["new_lr"]:
        new = [p for n, p in model.named_parameters() if "to_image" in n and p.requires_grad]
        old = [p for p in params if all(p is not q for q in new)]
        if not new or proxies is not None:
            raise ValueError("new_lr needs a model with a new caption layer")
        groups = [dict(params=old, lr=cfg["lr"]), dict(params=new, lr=cfg["new_lr"])]
    if proxies is not None and cfg["proxy_lr"]:
        groups = [dict(params=params[:-1], lr=cfg["lr"]), dict(params=[proxies], lr=cfg["proxy_lr"])]
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    n_batches = len(train) // cfg["batch_size"]
    n_steps = -(-n_batches // cfg["grad_accum"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=[g["lr"] for g in groups],
        total_steps=n_steps * cfg["epochs"],
        pct_start=cfg["warmup"],
        final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    rng = np.random.default_rng(seed)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    every = LARGE_CHECKPOINT_EVERY if sum(p.numel() for p in params) > 20e6 else 1
    best, best_state, log, resumed = -1.0, None, [], []
    if checkpoint and os.path.exists(checkpoint):
        c = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if c["signature"] != signature:
            raise SystemExit(f"{checkpoint} belongs to other settings; move it away to start again")
        model.load_state_dict(c["model"], strict=False)
        if proxies is not None:
            proxies.data.copy_(c["proxies"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        scaler.load_state_dict(c["scaler"])
        rng.bit_generator.state = c["numpy_rng"]
        torch.set_rng_state(c["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(c["cuda_rng"])
        best, best_state, log = c["best"], c["best_state"], c["log"]
        resumed = c["resumed"] + [len(log)]
        print(f"resume after epoch {len(log)}", flush=True)
    for epoch in range(len(log) + 1, cfg["epochs"] + 1):
        start, total = time.time(), 0.0
        model.train()
        order = rng.permutation(train)
        for step in range(n_batches):
            idx = order[step * cfg["batch_size"] : (step + 1) * cfg["batch_size"]]
            if cfg["shots"] is not None:
                idx = few_label_batch(labelled, unlabelled, cfg["batch_size"], rng)
            t = torch.as_tensor(idx)
            y = labels[t.to(device)]
            with torch.amp.autocast(device, enabled=device == "cuda"):
                if fixed is None:
                    img = embed_images(model, images[idx], device, cfg["augment"])
                else:
                    img = torch.as_tensor(fixed[idx], device=device)
                if proxies is None and objective != "photoonly":
                    txt = embed_texts(model, ids[t], mask[t], device)
                if two_texts:
                    class_txt = embed_texts(model, class_ids[t], class_mask[t], device)
            if proxies is not None:
                loss = proxy_loss(img, proxies, y, scale)
            elif two_texts:
                loss = two_part_loss(img, class_txt, txt, y, scale, detach=objective == "twopart")
            elif objective == "infonce":
                loss = infonce_loss(img, txt, scale)
            elif objective == "photoonly":
                loss = same_side_loss(img, y, scale)
            elif objective in ("fourway", "fourwayid", *FEW_LABELS_ONLY):
                loss = four_way_loss(img, txt, y, scale)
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
        if fixed is None:
            val_x, _ = extract(model, images, None, val, device, text=False)
        else:
            val_x = extract_texts(model, (ids, mask), val, device)
        here = np.arange(len(val))
        val_map = float(retrieve(val_x, items.labels[val], here, here, ks=())["map"].mean())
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
        if checkpoint and epoch % every == 0:
            state = dict(
                signature=signature,
                model={k: v for k, v in model.state_dict().items() if k in trainable},
                proxies=proxies,
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                best=best,
                best_state=best_state,
                log=log,
                resumed=resumed,
            )
            save_checkpoint(checkpoint, state)
    model.load_state_dict(best_state, strict=False)
    return log, resumed


def only_one_training():
    """Refuse to start twice: two runs do not fit the GPU. The system frees the lock after any crash."""
    os.makedirs("output", exist_ok=True)
    lock = open("output/training.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another training is already running", flush=True)
        sys.exit(75)
    return lock


def keep_awake():
    """Windows only: no automatic sleep while this process lives. Changes no setting."""
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def git_commit():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "vlm_cbir"], capture_output=True, text=True)
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


COMMIT = git_commit()  # of the code this process loaded


def run(dataset, objective, seed, cfg=CONFIG, result_dir=RESULT_DIR, force=False, caption="both", tag="", captions=""):
    parts = [objective] + ([caption] if caption != "both" else []) + ([tag] if tag else []) + ([captions] if captions else [])
    if cfg["shots"] is not None:
        parts.append(f"{cfg['shots']}shot")
    name = "_".join(parts) + f"_seed{seed}"
    file = f"{result_dir}/{dataset}/{name}.json"
    if os.path.exists(file) and not force:
        print("skip", file)
        return file
    print("run", dataset, name, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = data.load_items(dataset, CAPTIONS[caption], captions)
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
        cfg["image_model"],
        cfg["base_model"],
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log, resumed = [], []
    fixed = teacher = None
    if objective == "twostage":
        fixed = finished_photos(dataset, "_".join(filter(None, ["classid", tag])) + f"_seed{seed}")
    if objective in GUESSING:
        teacher = finished_photos(dataset, name.replace(objective, "fourwayid", 1))
    checkpoint = f"{CHECKPOINT_DIR}/{dataset}/{name}.pt"
    if objective != "zeroshot":
        used = {k: v for k, v in cfg.items() if v is not None}
        signature = dict(used, dataset=dataset, objective=objective, caption=caption, seed=seed, n_train=len(split["train"]))
        if captions:
            signature["captions"] = captions
        log, resumed = fit(
            model, scale, objective, images, items, split, seed, cfg, device, checkpoint, signature, fixed, teacher
        )
    everything = np.arange(len(items.paths))
    img, txt = extract(model, images, tokenize(items.captions, cfg["base_model"]), everything, device)
    if fixed is not None:
        img = fixed
    summary, per_query = evaluate(img, txt, items.labels, split)

    emb = f"output/embeddings/{dataset}"
    os.makedirs(emb, exist_ok=True)
    main = tag in ("", "tuned", "convnext", "siglip2") or tag.startswith(("resnet50", "siglip2full"))
    screening = not main  # these keep only what the statistics need
    if not screening:
        np.savez(f"{emb}/{name}.npz", img=img.astype(np.float16), txt=txt.astype(np.float16))
    np.savez_compressed(f"{emb}/{name}_per_query.npz", test=split["test"], **per_query)
    if objective != "zeroshot" and not screening and cfg["tune"].startswith("lora"):
        folder = f"output/models/v2_clean_split/{dataset}/{name}"
        model.save_pretrained(folder)
        if cfg["image_model"]:  # the adapter files leave out the new caption layer
            trained = {k for k, p in model.named_parameters() if p.requires_grad}
            torch.save({k: v.cpu() for k, v in model.state_dict().items() if k in trained}, f"{folder}/trained.pt")
    os.makedirs(os.path.dirname(file), exist_ok=True)
    best = max(log, key=lambda e: e["val_map"])["epoch"] if log else None
    result = dict(
        dataset=dataset,
        objective=objective,
        caption=caption,
        captions=captions,
        seed=seed,
        commit=COMMIT,
        finished=time.strftime("%Y-%m-%d %H:%M"),
        torch=torch.__version__,
        config=copy.deepcopy(cfg) if log else {"base_model": cfg["base_model"]},
        tag=tag,
        trainable_parameters=n_trainable if log else 0,
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        best_epoch=best,
        resumed_after_epochs=resumed,
        results=summary,
        log=log,
    )
    with open(file + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1)
    os.replace(file + ".tmp", file)
    for old in (checkpoint, checkpoint + ".tmp"):
        if os.path.exists(old):
            os.remove(old)
    s = summary["full"]
    print({k: (s[k]["map@10"], s[k]["map"], s[k]["text_weight"]) for k in s if "curves" not in k})
    del model
    torch.cuda.empty_cache()
    return file


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", nargs="+", required=True)
    p.add_argument("--objective", nargs="+", choices=OBJECTIVES, required=True)
    p.add_argument("--seed", nargs="+", type=int, default=[0])
    p.add_argument("--caption", nargs="+", choices=CAPTIONS, default=["both"])
    p.add_argument("--captions", choices=data.CAPTION_SETS, default="", help="caption file; the class-id run that twostage starts from is the same for all")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override CONFIG; needs --tag")
    p.add_argument("--shots", nargs="+", type=int, default=[None], help="labelled training photos per class; default: all")
    p.add_argument("--tag", default="", help="added to the run name")
    p.add_argument("--result-dir", default=RESULT_DIR)
    p.add_argument("--force", action="store_true", help="overwrite existing results")
    a = p.parse_args()
    cfg = dict(CONFIG)
    for item in a.set:
        key, value = item.split("=", 1)
        if key not in cfg or key == "shots":
            p.error(f"unknown setting {key}")
        cfg[key] = value if isinstance(cfg[key], str) or key == "image_model" else json.loads(value)
    if a.set and not a.tag:
        p.error("--set needs --tag, so that runs with other settings are not mixed up")
    lock = only_one_training()
    keep_awake()
    for s in a.seed:
        for d in a.dataset:
            for o in a.objective:
                if o == "zeroshot" and s != a.seed[0]:
                    continue  # deterministic
                for c in a.caption:
                    for shots in a.shots:
                        run(d, o, s, dict(cfg, shots=shots), a.result_dir, a.force, c, a.tag, a.captions)
