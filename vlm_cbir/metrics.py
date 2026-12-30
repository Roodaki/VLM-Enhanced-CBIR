"""Exact cosine retrieval metrics and image-text fusion."""

import numpy as np
import torch

KS = tuple(range(10, 101, 10))
WEIGHTS = tuple(round(0.1 * i, 1) for i in range(1, 10))


def _norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fuse(img, txt, w, mode="sum"):
    """Fuse unit vectors with text weight w.

    sum  : normalise((1-w) * img + w * txt)
    late : cosine equals (1-w) * image similarity + w * text similarity
    """
    if mode == "sum":
        return _norm((1 - w) * img + w * txt)
    if mode == "late":
        return np.hstack([np.sqrt(1 - w) * img, np.sqrt(w) * txt])
    raise ValueError(mode)


def retrieve(features, labels, queries, gallery, ks=KS, device=None, chunk=None, query_features=None):
    """Rank `gallery` for each query, never returning the query itself.

    Returns per-query arrays: p@k, r@k, map@k (normalised by min(k, relevant))
    and map (average precision over the full ranking). `query_features` lets the
    query side use a different representation from the gallery side.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    feats = torch.from_numpy(_norm(features).astype(np.float32)).to(device)
    qfeats = feats
    if query_features is not None:
        qfeats = torch.from_numpy(_norm(query_features).astype(np.float32)).to(device)
    lab = torch.from_numpy(np.asarray(labels)).to(device)
    q = torch.from_numpy(np.asarray(queries)).to(device)
    g = torch.from_numpy(np.asarray(gallery)).to(device)
    out = {}
    chunk = chunk or max(1, 5_000_000 // len(g))  # the same memory for every gallery size
    for part in q.split(chunk):
        self_match = part[:, None] == g[None, :]
        sim = (qfeats[part] @ feats[g].T).masked_fill(self_match, float("-inf"))
        order = sim.argsort(dim=1, descending=True)
        hit = (lab[g][order] == lab[part][:, None]) & ~self_match.gather(1, order)
        hit = hit.double()
        n_rel = hit.sum(1)
        if (n_rel == 0).any():
            raise ValueError("A query has no relevant image in the gallery")
        cum = hit.cumsum(1)
        rank = torch.arange(1, hit.shape[1] + 1, device=device)
        ap = (hit * cum / rank).cumsum(1)
        res = {"map": ap[:, -1] / n_rel}
        for k in ks:
            if k >= len(g):
                continue
            res[f"p@{k}"] = cum[:, k - 1] / k
            res[f"r@{k}"] = cum[:, k - 1] / n_rel
            res[f"map@{k}"] = ap[:, k - 1] / n_rel.clamp(max=k)
        for name, v in res.items():
            out.setdefault(name, []).append(v.cpu().numpy())
    return {name: np.concatenate(v) for name, v in out.items()}


def mean(per_query):
    return {k: round(float(v.mean()), 6) for k, v in per_query.items()}
