"""New captions, classes of unequal size and images filed under two classes (Caltech-256)."""

import json

import numpy as np
import pytest

from vlm_cbir import data, metrics
from vlm_cbir.report import bootstrap


def write(folder, name, model, images):
    images = {p: dict(class_label=p.split("/")[0], captions={model: dict(primary=a, extended=b)}) for p, (a, b) in images}
    (folder / name).write_text(json.dumps(dict(metadata=dict(models_evaluated=[model]), images=images)), encoding="utf-8")


OLD = [("b/2", ("old b2", "x")), ("a/1", ("old a1", "x")), ("a/2", ("old a2", "x"))]
NEW = [("a/1", ("New a1.", "It is red.")), ("a/2", ("New a2.", "It is red.")), ("b/2", ("New b2.", "It is red."))]


def test_new_captions_keep_the_old_image_order(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CAPTION_DIR", str(tmp_path))
    write(tmp_path, "D_captions.json", "old", OLD)
    write(tmp_path, "D_captions_qwen3-vl-8b_sentences.json", "new", NEW)
    old, new = data.load_items("D"), data.load_items("D", captions="qwen")
    assert old.paths == new.paths == ["b/2", "a/1", "a/2"]
    assert old.labels.tolist() == new.labels.tolist() == [1, 0, 0]
    assert old.captions[0] == "old b2, x" and new.captions[0] == "New b2. It is red."
    assert data.load_items("D-unseen", captions="qwen").captions == new.captions
    write(tmp_path, "D_captions_qwen3-vl-8b_sentences.json", "new", NEW[:2])
    with pytest.raises(ValueError):
        data.load_items("D", captions="qwen")


def test_a_dataset_with_only_new_captions_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CAPTION_DIR", str(tmp_path))
    write(tmp_path, "D_captions_qwen3-vl-8b_sentences.json", "new", NEW)
    assert data.load_items("D").captions == data.load_items("D", captions="qwen").captions


def test_images_filed_under_two_classes_go_to_train():
    images = np.arange(300, dtype=np.int64).reshape(-1, 1)
    labels = np.repeat([0, 1], [100, 200])
    images[7] = images[150]  # two classes
    images[8] = images[9]  # one class
    for seed in range(20):
        data.SPLIT_SEED, old = seed, data.SPLIT_SEED
        split = data.make_split(images, labels)
        data.SPLIT_SEED = old
        side = {i: s for s, idx in split.items() for i in idx}
        assert sorted(side) == list(range(300))
        assert side[7] == side[150] == "train" and side[8] == side[9]
        assert np.bincount(labels[split["test"]]).tolist() == [20, 40]


def test_bootstrap_with_unequal_classes():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(60), rng.integers(8, 80, 60))
    d = rng.normal(0, 0.1, 60)[y] + rng.normal(0.02, 0.3, len(y))
    lo, hi = bootstrap(d, y, 2000)
    assert lo < d.mean() < hi
    # direct version of the same resampling
    r, groups, means = np.random.default_rng(1), [d[y == c] for c in range(60)], []
    for _ in range(2000):
        k = [groups[c] for c in r.integers(0, 60, 60)]
        means.append(np.concatenate([r.choice(g, len(g)) for g in k]).mean())
    np.testing.assert_allclose([lo, hi], np.percentile(means, [2.5, 97.5]), atol=0.006)


def test_chunk_size_does_not_change_scores():
    rng = np.random.default_rng(0)
    x, y, i = rng.normal(size=(200, 8)), rng.integers(0, 5, 200), np.arange(200)
    a, b = (metrics.retrieve(x, y, i, i, ks=(10,), device="cpu", chunk=c) for c in (None, 7))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
