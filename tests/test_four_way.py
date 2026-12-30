"""The joint loss with all four relations: photo-text, text-photo, photo-photo, text-text."""

import numpy as np
import torch
import torch.nn.functional as F

from vlm_cbir import data, train
from vlm_cbir.losses import four_way_loss, same_side_loss, unicl_loss

SCALE = torch.tensor(np.log(14.3), dtype=torch.float32)


def batch(seed=0):
    torch.manual_seed(seed)
    y = torch.tensor([0, 0, 0, 1, 1, 2])  # class 2 has no partner
    return F.normalize(torch.randn(6, 8), dim=1), F.normalize(torch.randn(6, 8), dim=1), y


def by_hand(x, y):
    s, terms = SCALE.exp() * x @ x.T, []
    for i in range(len(y)):
        others = [j for j in range(len(y)) if j != i]
        same = [j for j in others if y[j] == y[i]]
        if same:
            terms.append(-sum(s[i, j] - torch.logsumexp(s[i, others], 0) for j in same) / len(same))
    return sum(terms) / len(terms)


def test_same_side_loss_matches_its_definition():
    for seed in range(5):
        x, _, y = batch(seed)
        torch.testing.assert_close(same_side_loss(x, y, SCALE), by_hand(x, y))
    x, _, _ = batch()
    assert same_side_loss(x, torch.arange(6), SCALE) == 0  # nobody has a partner


def test_four_way_is_the_mean_of_the_four_relations():
    img, txt, y = batch()
    want = (2 * unicl_loss(img, txt, y, SCALE) + by_hand(img, y) + by_hand(txt, y)) / 4
    torch.testing.assert_close(four_way_loss(img, txt, y, SCALE), want)


def test_photo_photo_term_reaches_photos_only():
    img, txt, y = (t.clone() for t in batch())
    img.requires_grad_(), txt.requires_grad_()
    (4 * four_way_loss(img, txt, y, SCALE) - 2 * unicl_loss(img, txt, y, SCALE) - same_side_loss(txt, y, SCALE)).backward()
    assert img.grad.abs().max() > 1e-3 and txt.grad.abs().max() < 1e-5


def test_training_loop_uses_it(monkeypatch):
    """A small linear model trained by the real loop: "fourway" learns, and differently from "unicl"."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 30)
    centre = rng.normal(size=(4, 16))
    photos = (centre[y] + rng.normal(size=(120, 16))).astype(np.float32)
    texts = torch.tensor(centre[y] + rng.normal(size=(120, 16)), dtype=torch.float32)
    items = data.Items([str(i) for i in range(120)], y, ["a"] * 120)
    split = dict(train=np.arange(0, 120, 2), val=np.arange(1, 120, 2))
    monkeypatch.setattr(train, "tokenize", lambda t, base: (texts, texts))
    monkeypatch.setattr(train, "embed_images", lambda m, x, d, a: F.normalize(m[0](torch.as_tensor(x)), dim=1))
    monkeypatch.setattr(train, "embed_texts", lambda m, i, k, d: F.normalize(m[1](i), dim=1))
    monkeypatch.setattr(train, "extract", lambda m, x, t, idx, d, text: (F.normalize(m[0](torch.as_tensor(x[idx])), dim=1).detach().numpy(), None))
    logs = {}
    for objective in ("fourway", "unicl"):
        torch.manual_seed(0)
        model = torch.nn.ModuleList([torch.nn.Linear(16, 8), torch.nn.Linear(16, 8)])
        cfg = dict(train.CONFIG, epochs=8, batch_size=20, grad_accum=1, lr=0.03)
        logs[objective], _ = train.fit(model, torch.nn.Parameter(SCALE.clone()), objective, photos, items, split, 0, cfg, "cpu")
    losses = [e["train_loss"] for e in logs["fourway"]]
    assert losses[-1] < 0.8 * losses[0]
    assert logs["fourway"][-1]["val_map"] > logs["fourway"][0]["val_map"]
    assert losses != [e["train_loss"] for e in logs["unicl"]]


def test_controls_use_no_caption(monkeypatch):
    """"fourwayid" sees class texts only; "photoonly" trains the photo side and leaves the text side alone."""
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(4), 30)
    photos = rng.normal(size=(120, 16)).astype(np.float32)
    texts, seen = torch.tensor(rng.normal(size=(120, 16)), dtype=torch.float32), []
    items = data.Items([str(i) for i in range(120)], y, [f"caption {i}" for i in range(120)])
    split = dict(train=np.arange(0, 120, 2), val=np.arange(1, 120, 2))
    monkeypatch.setattr(train, "tokenize", lambda t, base: (seen.append(t), (texts, texts))[1])
    monkeypatch.setattr(train, "embed_images", lambda m, x, d, a: F.normalize(m[0](torch.as_tensor(x)), dim=1))
    monkeypatch.setattr(train, "embed_texts", lambda m, i, k, d: F.normalize(m[1](i), dim=1))
    monkeypatch.setattr(train, "extract", lambda m, x, t, idx, d, text: (F.normalize(m[0](torch.as_tensor(x[idx])), dim=1).detach().numpy(), None))
    moved = {}
    for objective in ("fourway", "fourwayid", "photoonly"):
        torch.manual_seed(0)
        model = torch.nn.ModuleList([torch.nn.Linear(16, 8), torch.nn.Linear(16, 8)])
        start = [m.weight.detach().clone() for m in model]
        cfg = dict(train.CONFIG, epochs=2, batch_size=20, grad_accum=1, lr=0.03)
        train.fit(model, torch.nn.Parameter(SCALE.clone()), objective, photos, items, split, 0, cfg, "cpu")
        moved[objective] = [not torch.equal(m.weight, s) for m, s in zip(model, start)]
    assert seen[0][31] == "caption 31" and seen[1][31] == "class 1"
    assert moved == dict(fourway=[True, True], fourwayid=[True, True], photoonly=[True, False])
