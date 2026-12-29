"""Run with: python -m pytest tests -q"""

import collections
import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vlm_cbir import data, losses, metrics

DATASETS = ["Corel-10K", "GHIM-10K"]


def brute_force(x, labels, queries, gallery, k):
    p, ap_k, ap_full = [], [], []
    for q in queries:
        ranked = sorted((g for g in gallery if g != q), key=lambda g: -float(x[q] @ x[g]))
        hits = [labels[g] == labels[q] for g in ranked]
        prec = [sum(hits[: i + 1]) / (i + 1) if h else 0 for i, h in enumerate(hits)]
        p.append(sum(hits[:k]) / k)
        ap_k.append(sum(prec[:k]) / min(k, sum(hits)))
        ap_full.append(sum(prec) / sum(hits))
    return np.array(p), np.array(ap_k), np.array(ap_full)


def test_metrics_match_brute_force():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = rng.integers(0, 4, 80)
    q, g = np.arange(20), np.arange(10, 80)  # queries 10-19 are also in the gallery
    got = metrics.retrieve(x, y, q, g, ks=(10,), device="cpu")
    p, ap_k, ap_full = brute_force(x, y, q, g, 10)
    np.testing.assert_allclose(got["p@10"], p, atol=1e-6)
    np.testing.assert_allclose(got["map@10"], ap_k, atol=1e-6)
    np.testing.assert_allclose(got["map"], ap_full, atol=1e-6)


def test_late_fusion_is_a_weighted_sum_of_similarities():
    rng = np.random.default_rng(1)
    a, b = (F.normalize(torch.tensor(rng.normal(size=(5, 6))), dim=1).numpy() for _ in "ab")
    f = metrics.fuse(a, b, 0.3, "late")
    np.testing.assert_allclose(f @ f.T, 0.7 * a @ a.T + 0.3 * b @ b.T, atol=1e-9)


def test_unicl_matches_definition_and_reduces_to_infonce():
    torch.manual_seed(0)
    img, txt = (F.normalize(torch.randn(6, 5), dim=1) for _ in "ab")
    scale = torch.tensor(2.0)
    y = torch.tensor([0, 0, 1, 2, 2, 2])
    s = scale.exp() * img @ txt.T
    total = 0.0
    for m in (s, s.T):
        logp = m.log_softmax(1)
        total += -sum(logp[i, y == y[i]].mean() for i in range(6)) / 6
    assert torch.isclose(losses.unicl_loss(img, txt, y, scale), total / 2)
    plain = (F.cross_entropy(s, torch.arange(6)) + F.cross_entropy(s.T, torch.arange(6))) / 2
    assert torch.isclose(losses.infonce_loss(img, txt, scale), plain)
    assert not torch.isclose(losses.unicl_loss(img, txt, y, scale), plain)


def test_caption_parser_recovers_invalid_json():
    raw = '{\n  "primary": "card queen",\n  "extended": "palette red, text \'K\'", \n}'
    assert data.parse_caption(raw) == {"primary": "card queen", "extended": "palette red, text 'K'"}
    raw = '{\n  "primary": "gate",\n  "extended": "angle low, text \'\'\n}'
    assert data.parse_caption(raw) == {"primary": "gate", "extended": "angle low, text ''"}


@pytest.mark.parametrize("name", DATASETS)
def test_captions_are_well_formed(name):
    with open(f"{data.CAPTION_DIR}/{name}_captions.json", encoding="utf-8") as f:
        for path, m in json.load(f)["images"].items():
            for c in m["captions"].values():
                assert c["primary"] and c["extended"] and "{" not in c["primary"], path


@pytest.mark.parametrize("name", DATASETS)
def test_split_is_disjoint_and_keeps_duplicates_together(name):
    if not os.path.exists(f"{data.CACHE_DIR}/{name}_224.npy"):
        pytest.skip("image cache not built")
    items = data.load_items(name)
    split = data.load_split(name, items)
    joined = np.concatenate(list(split.values()))
    assert sorted(joined) == list(range(len(items.paths)))
    per_class = np.bincount(items.labels)
    np.testing.assert_array_equal(np.bincount(items.labels[split["test"]]), per_class // 5)
    np.testing.assert_array_equal(np.bincount(items.labels[split["val"]]), per_class // 10)
    side = {i: s for s, idx in split.items() for i in idx}
    images = data.load_images(name, items.paths)
    seen = collections.defaultdict(set)
    count = collections.Counter()
    for i in range(len(images)):
        key = images[i].tobytes()
        h = hash(key)
        seen[h].add(side[i])
        count[h] += 1
    assert sum(c > 1 for c in count.values()) > 0  # the datasets do contain duplicates
    assert all(len(s) == 1 for s in seen.values())


@pytest.mark.parametrize("name", DATASETS)
@pytest.mark.parametrize("loss", ["unicl", "infonce"])
def test_reproduces_published_v1_tables(name, loss):
    """The new evaluator must give the numbers of the first draft on the old features."""
    key = name.lower().replace("-", "")
    file = f"output/features/{key}_{loss}_clip_multimodal_features.npz"
    if not os.path.exists(file):
        pytest.skip("v1 features not available")
    with open(f"output/results/v1_full_dataset/{name}/{key}_{loss}_retrieval_results.json") as f:
        old = json.load(f)["variants"]
    d = np.load(file)
    labels = np.array([int(p.split("/")[0]) for p in d["paths"]])
    everything = np.arange(len(labels))
    img, txt = d["image_features"], d["text_features"]
    for variant, x in [("image_only", img), ("fused_weighted_02", metrics.fuse(img, txt, 0.2))]:
        got = metrics.mean(metrics.retrieve(x, labels, everything, everything, ks=(10, 100)))
        for k in (10, 100):
            want = old[variant]["results"][str(k)]
            assert got[f"p@{k}"] == pytest.approx(want["precision"], abs=2e-5)
            assert got[f"r@{k}"] == pytest.approx(want["recall"], abs=2e-5)
            assert got[f"map@{k}"] == pytest.approx(want["map"], abs=2e-5)
    # failure control: wrong labels must not reproduce the table
    bad = metrics.mean(metrics.retrieve(img, np.roll(labels, 37), everything, everything, ks=(10,)))
    assert abs(bad["p@10"] - old["image_only"]["results"]["10"]["precision"]) > 0.05
