"""Turn the replies of kaggle/caption.py into caption files, one per dataset.

    python kaggle/merge.py INDEX.json PROMPT.md OUT_DIR REPLY_FOLDER...

Stops without writing anything if an image has no reply. Unusable replies (cut off, or not
the two requested fields) are listed, never repaired. An existing file is never overwritten.
"""

import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vlm_cbir.data import parse_caption  # noqa: E402

OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


def main(index_file, prompt_file, out_dir, *folders):
    with open(index_file, encoding="utf-8") as f:
        index = json.load(f)
    with open(prompt_file, encoding="utf-8") as f:
        prompt = f.read().strip()
    name = os.path.splitext(os.path.basename(prompt_file))[0]
    replies, models = {}, set()
    for file in sorted(x for d in folders for x in glob.glob(f"{d}/**/*.part*.jsonl", recursive=True)):
        models.add(os.path.basename(file).split(".part")[0])
        with open(file, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                image, used = r["id"].split("|")
                if used == name:
                    replies.setdefault(image, r)
    missing = sorted(set(index) - set(replies))
    if missing or len(models) != 1:
        raise SystemExit(f"{len(missing)} of {len(index)} images have no reply, e.g. {missing[:3]}; models {models}")
    model = models.pop()
    data, bad, foreign = collections.defaultdict(dict), [], []
    for i, (dataset, path) in index.items():
        r = replies[i]
        c = parse_caption(r["raw"])
        if not (r["complete"] and "{" in r["raw"] and c["primary"] and c["extended"]):
            bad.append((dataset, path, r["raw"][:120]))
        if OTHER_SCRIPT.search(r["raw"]):
            foreign.append((dataset, path))
        cls, file = path.split("/")
        data[dataset][path] = dict(filename=file, class_label=cls, captions={model: c})
    targets = {d: os.path.join(out_dir, f"{d}_captions_{model}_{name}.json") for d in data}
    exists = [t for t in targets.values() if os.path.exists(t)]
    if exists:
        raise SystemExit(f"Not overwriting {exists}")
    for d, images in data.items():
        meta = dict(dataset_name=d, prompt_used=prompt, models_evaluated=[model])
        with open(targets[d], "w", encoding="utf-8") as f:
            json.dump(dict(metadata=meta, images=images), f, ensure_ascii=False, indent=1)
        print(targets[d], len(images), "captions")
    print(len(bad), "unusable:", bad[:20])
    print(len(foreign), "with another script:", foreign[:20])


if __name__ == "__main__":
    main(*sys.argv[1:])
