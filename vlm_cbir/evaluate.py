"""Evaluate one set of image and text embeddings on the clean split.

Protocols (queries are always test images, never seen in training or selection):
  full : gallery is every other image, including the training images
  test : gallery is the other test images only
Fusion weights are chosen on validation queries, never on test queries.
"""

import numpy as np

from .metrics import WEIGHTS, fuse, mean, retrieve

KS = (10, 20, 50, 100)


def _score(gallery_x, labels, queries, gallery, query_x=None):
    return retrieve(gallery_x, labels, queries, gallery, ks=KS, query_features=query_x)


def evaluate(img, txt, labels, split):
    """Return (summary dict, per-query mAP arrays)."""
    train, val, test = split["train"], split["val"], split["test"]
    protocols = {
        "full": (np.concatenate([train, val]), np.concatenate([train, val, test])),
        "test": (val, test),
    }
    summary, per_query = {}, {}
    for proto, (val_gallery, test_gallery) in protocols.items():
        # name -> (gallery features, query features) as a function of the weight
        fused = {
            "fused": lambda w: (fuse(img, txt, w), None),
            "fused_late": lambda w: (fuse(img, txt, w, "late"), None),
            # captions for the gallery only: no VLM call at query time
            "gallery_text": lambda w: (fuse(img, txt, w), img),
        }
        runs = {"image": (img, None, None), "text": (txt, None, None)}
        curves = {}
        for name, build in fused.items():
            curve = {}
            for w in WEIGHTS:
                g, q = build(w)
                curve[w] = float(_score(g, labels, val, val_gallery, q)["map"].mean())
            best = max(curve, key=curve.get)
            curves[name] = {str(w): round(v, 6) for w, v in curve.items()}
            runs[name] = (*build(best), best)
        summary[proto] = {"val_weight_curves": curves}
        for name, (g, q, w) in runs.items():
            res = _score(g, labels, test, test_gallery, q)
            summary[proto][name] = {"text_weight": w, **mean(res)}
            for metric in ("map", "map@10", "p@10"):
                if metric in res:
                    per_query[f"{proto}/{name}/{metric}"] = res[metric].astype(np.float32)
    return summary, per_query
