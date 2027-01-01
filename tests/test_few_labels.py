"""Training with labels for only a few photos per class."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vlm_cbir import data, train

SCALE = torch.tensor(np.log(14.3), dtype=torch.float32)


def test_few_shots_are_part_of_more_shots():
    y = np.repeat(np.arange(5), 40)
    ids = np.arange(0, 200, 2)
    _, few, rest = train.hide_labels(y, ids, 4, 0)
    known, more, _ = train.hide_labels(y, ids, 8, 0)
    assert set(few) < set(more) and set(more) <= set(ids)
    assert (np.bincount(y[few]) == 4).all() and (np.bincount(y[more]) == 8).all()
    assert sorted([*few, *rest]) == ids.tolist()
    hidden = np.setdiff1d(np.arange(200), more)
    assert (known[more] == y[more]).all()
    assert len(np.unique(known[hidden])) == len(hidden) and known[hidden].min() > y.max()
    assert set(few) != set(train.hide_labels(y, ids, 4, 1)[1])  # another seed draws other photos


def test_batches_are_half_labelled():
    rng, a, b = np.random.default_rng(0), np.arange(50), np.arange(100, 200)
    batch = train.few_label_batch(a, b, 20, rng)
    assert (batch < 50).sum() == 10 and len(set(batch)) == 20
    assert (train.few_label_batch(a, b[:0], 20, rng) < 50).all()
    assert (train.few_label_batch(a[:0], b, 20, rng) >= 100).all()


@pytest.fixture
def small(monkeypatch):
    """The real training loop with a small linear model. Returns a function: labels -> log, photos seen."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 30)
    centre = rng.normal(size=(4, 16))
    photos = (centre[y] + rng.normal(size=(120, 16))).astype(np.float32)
    photos[:, 0] = np.arange(120) / 100  # tells which photo it is
    texts = torch.tensor(centre[y] + rng.normal(size=(120, 16)), dtype=torch.float32)
    split = dict(train=np.arange(0, 120, 2), val=np.arange(1, 120, 2))
    seen = set()

    def embed_images(m, x, d, a):
        seen.update(np.rint(x[:, 0] * 100).astype(int).tolist())
        return F.normalize(m[0](torch.as_tensor(x)), dim=1)

    monkeypatch.setattr(train, "tokenize", lambda t, base: (texts, texts))
    monkeypatch.setattr(train, "embed_images", embed_images)
    monkeypatch.setattr(train, "embed_texts", lambda m, i, k, d: F.normalize(m[1](i), dim=1))
    monkeypatch.setattr(train, "extract", lambda m, x, t, idx, d, text: (F.normalize(m[0](torch.as_tensor(x[idx])), dim=1).detach().numpy(), None))

    def go(objective, shots, labels=y, teacher=None):
        seen.clear()
        torch.manual_seed(0)
        model = torch.nn.ModuleList([torch.nn.Linear(16, 8), torch.nn.Linear(16, 8)])
        cfg = dict(train.CONFIG, epochs=3, batch_size=8, grad_accum=1, lr=0.03, shots=shots)
        items = data.Items([str(i) for i in range(120)], labels, ["a"] * 120)
        log, _ = train.fit(model, torch.nn.Parameter(SCALE.clone()), objective, photos, items, split, 0, cfg, "cpu", teacher=teacher)
        return [e["train_loss"] for e in log], set(seen)

    go.y, go.split = y, split
    return go


def test_the_control_sees_labelled_photos_only(small):
    labelled = set(train.hide_labels(small.y, small.split["train"], 4, 0)[1].tolist())
    assert small("fourwayid", 4)[1] == labelled
    assert small("photoonly", 4)[1] == labelled
    seen = small("fourway", 4)[1]
    assert labelled < seen <= set(small.split["train"].tolist())


def test_hidden_labels_do_not_leak(small, monkeypatch):
    """Training must not change when the hidden labels are different."""
    _, chosen, rest = hidden = train.hide_labels(small.y, small.split["train"], 4, 0)
    other = small.y.copy()
    other[rest] = (other[rest] + 1) % 4
    want = {o: small(o, 4)[0] for o in ("fourway", "fourwayid")}
    monkeypatch.setattr(train, "hide_labels", lambda *a: hidden)  # the same photos keep their label
    for o in want:
        assert small(o, 4, other)[0] == want[o]
    assert small("fourway", None, other)[0] != small("fourway", None)[0]  # with all labels it does change


def test_captions_of_labelled_photos_only(small):
    labelled = set(train.hide_labels(small.y, small.split["train"], 4, 0)[1].tolist())
    assert small("fourwaylabelled", 4)[1] == labelled


def test_guessed_labels():
    x = np.eye(3, dtype=np.float32)[[0, 1, 2, 0, 1, 2, 2]]
    known = np.array([5, 6, 7, 103, 104, 105, 106])
    guessed = train.guess_labels(x, known, np.arange(3), np.arange(3, 6))
    assert guessed.tolist() == [5, 6, 7, 5, 6, 7, 106]  # a photo outside training keeps its own number
    assert known[3] == 103  # the input is not changed


def test_guesses_replace_the_hidden_labels(small):
    """Photos and texts must follow the guess, never the true label of an unlabelled photo."""
    _, labelled, rest = train.hide_labels(small.y, small.split["train"], 4, 0)
    teacher = np.eye(4, dtype=np.float32)[(small.y + 1) % 4]  # groups the photos perfectly
    log, seen = small("pseudo", 4, teacher=teacher)
    assert set(labelled) < seen <= set(small.split["train"].tolist())
    wrong = teacher.copy()
    wrong[rest] = np.roll(teacher[rest], 1, axis=1)
    assert small("pseudo", 4, teacher=wrong)[0] != log
    items = data.Items(["a"] * 120, small.y, ["caption"] * 120)
    guessed = train.guess_labels(wrong, small.y, labelled, rest)
    texts = train.training_texts("pseudo", items, small.split, 0, guessed)
    assert [texts[i] for i in rest] == [f"class {guessed[i]}" for i in rest]
    assert (guessed[rest] != small.y[rest]).all() and (guessed[labelled] == small.y[labelled]).all()


def test_guessed_labels_with_captions(small):
    """Only the text differs from "pseudo"; the small model gives both the same text."""
    _, labelled, rest = train.hide_labels(small.y, small.split["train"], 4, 0)
    teacher = np.eye(4, dtype=np.float32)[small.y]
    teacher[rest] = np.roll(teacher[rest], 1, axis=1)  # wrong guesses, so true labels would show
    both = small("fourwayguessed", 4, teacher=teacher)
    assert both == small("pseudo", 4, teacher=teacher)
    assert both[0] != small("fourway", 4)[0]
    items = data.Items(["a"] * 120, small.y, [f"caption {i}" for i in range(120)])
    assert train.training_texts("fourwayguessed", items, small.split, 0, small.y) == list(items.captions)


def test_no_labels(small):
    assert small("fourway", 0)[0] != small("fourway", 4)[0]
    for objective, shots in (("fourwayid", 0), ("unicl", 4), ("pseudo", 0), ("pseudo", None), ("fourwayguessed", 0), ("fourwayguessed", None), ("fourwaylabelled", None)):
        with pytest.raises(ValueError):
            small(objective, shots)
