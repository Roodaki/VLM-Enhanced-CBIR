"""Caption images with Qwen3-VL on Kaggle (GPU T4 x2). Self-contained on purpose.

Reads a dataset made by kaggle/prepare.py (manifest.json plus numbered images) and
writes one JSONL file per model to the working folder. Finished images are skipped, so
a later run that has the earlier output as an input continues where it stopped.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

MODELS = {  # name -> (repository, pinned revision, GPUs of each worker)
    "qwen3-vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", ["0,1"]),
    "qwen3-vl-4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17", ["0", "1"]),
}
MAX_PIXELS = 768 * 768  # larger images are shrunk: at most 576 image tokens
MAX_NEW_TOKENS = 256


def find_input(root):
    hits = glob.glob(f"{root}/**/manifest.json", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"Expected one manifest.json under {root}, found {hits}")
    return os.path.dirname(hits[0])


def finished(name, roots):
    done = set()
    for root in roots:
        for f in glob.glob(f"{root}/**/{name}.part*.jsonl", recursive=True):
            with open(f, encoding="utf-8") as fh:
                done.update(json.loads(line)["id"] for line in fh)
    return done


def worker(args):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    src = find_input(args.input)
    with open(f"{src}/manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    repo, revision, _ = MODELS[args.model]
    source, pin = (args.local_model, {}) if args.local_model else (repo, {"revision": revision})
    processor = AutoProcessor.from_pretrained(source, **pin)
    processor.tokenizer.padding_side = "left"
    processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": MAX_PIXELS}
    gpu = torch.cuda.is_available()
    model = AutoModelForImageTextToText.from_pretrained(
        source,
        dtype=torch.float16 if gpu else torch.float32,  # a T4 has no bfloat16
        device_map="auto" if gpu else None,
        attn_implementation="sdpa",
        **pin,
    ).eval()
    where = sorted({str(p.device) for p in model.parameters()})
    print("loaded", args.model, where, flush=True)
    if "cpu" in where and gpu:
        raise SystemExit("Part of the model is on the CPU; it does not fit the GPUs")

    done = finished(args.model, [args.input, args.output])
    jobs = [
        dict(m, id=f"{m['id']}|{name}", prompt=text)
        for name, text in manifest["prompts"].items()
        for m in manifest["images"]
    ]
    # split first, then skip: the workers start at different times and must agree on the split
    todo = [m for m in jobs[args.part :: args.parts] if m["id"] not in done]
    todo.sort(key=lambda m: m["pixels"])  # similar sizes together: less padding
    print(f"part {args.part}: {len(todo)} images to do, {len(done)} done", flush=True)

    # Kaggle unpacks the uploaded zip itself; look files up by name, wherever they land
    where_is = {os.path.basename(f): f for f in glob.glob(f"{src}/**/*.*", recursive=True)}

    def caption(batch):
        chats = [
            [
                {"role": "system", "content": [{"type": "text", "text": m["prompt"]}]},
                {"role": "user", "content": [{"type": "image"}]},
            ]
            for m in batch
        ]
        images = [Image.open(where_is[os.path.basename(m["file"])]).convert("RGB") for m in batch]
        text = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=text, images=images, padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        new = out[:, inputs["input_ids"].shape[1] :]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        rows = []
        for ids, raw in zip(new.tolist(), processor.batch_decode(new, skip_special_tokens=True)):
            stopped = any(i in eos for i in ids)
            rows.append((raw, stopped))
        return [(*r, int(n)) for r, n in zip(rows, inputs["attention_mask"].sum(1))]

    start, size, i, n = time.time(), args.batch, 0, 0
    with open(f"{args.output}/{args.model}.part{args.part}.jsonl", "a", encoding="utf-8") as f:
        while i < len(todo):
            if time.time() - start > args.hours * 3600:
                print("time budget reached", flush=True)
                break
            batch = todo[i : i + size]
            try:
                rows = caption(batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if size == 1:
                    raise
                size //= 2
                print("out of memory, batch size is now", size, flush=True)
                continue
            for m, (raw, stopped, n_in) in zip(batch, rows):
                f.write(json.dumps(dict(id=m["id"], raw=raw, complete=stopped, input_tokens=n_in)) + "\n")
            f.flush()
            i += len(batch)
            n += len(batch)
            print(f"{args.model} part {args.part}: {i}/{len(todo)} {n / (time.time() - start):.2f} img/s", flush=True)
            if i % 400 < len(batch):  # a sample in the live log, to check quality during the run
                print("sample", batch[0]["id"], rows[0][0].replace("\n", " ")[:300], flush=True)
    stats = dict(model=args.model, part=args.part, images=n, seconds=round(time.time() - start, 1), batch=size)
    if gpu:
        stats["peak_gb"] = [round(torch.cuda.max_memory_allocated(d) / 1e9, 2) for d in range(torch.cuda.device_count())]
    import transformers

    stats.update(torch=torch.__version__, transformers=transformers.__version__, revision=revision)
    with open(f"{args.output}/{args.model}.stats{args.part}.json", "w") as f:
        json.dump(stats, f)
    print(stats, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=RUN_MODELS)
    p.add_argument("--model")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--hours", type=float, default=RUN_HOURS)
    p.add_argument("--input", default="/kaggle/input")
    p.add_argument("--output", default="/kaggle/working")
    p.add_argument("--local-model", help="folder with a model, for tests")
    args, _ = p.parse_known_args()
    if args.model:
        return worker(args)
    failed = False
    for name in args.models:
        gpus = MODELS[name][2]
        jobs = []
        for part, ids in enumerate(gpus):
            cmd = [sys.executable, os.path.abspath(__file__), "--model", name, "--part", str(part)]
            cmd += ["--parts", str(len(gpus)), "--batch", str(args.batch), "--hours", str(args.hours)]
            cmd += ["--input", args.input, "--output", args.output]
            if args.local_model:
                cmd += ["--local-model", args.local_model]
            jobs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": ids}))
        failed |= any([j.wait() != 0 for j in jobs])
    if failed:
        raise SystemExit("A worker failed; see the log above")


# kaggle/prepare.py and the run command may change these two lines
RUN_MODELS = ["qwen3-vl-8b"]
RUN_HOURS = 11.0

if __name__ == "__main__":
    main()
