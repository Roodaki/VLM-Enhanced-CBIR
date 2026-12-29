"""The selection rules of vlm_cbir.tune, on invented scores (no training)."""

import math

import pytest

from vlm_cbir import tune


def fake(monkeypatch, tmp_path, value):
    calls = []

    def measure(objective, change, seed):
        calls.append((objective, tune.tag_of(change), seed))
        return value(objective, {**tune.CONFIG, **change}, seed)

    monkeypatch.setattr(tune, "scores", {})
    monkeypatch.setattr(tune, "measure", measure)
    monkeypatch.setattr(tune, "REPORT", str(tmp_path / "r.json"))
    return calls


def peak(lr, best):
    return -0.02 * abs(math.log10(lr / best))


def test_learning_rate_search_leaves_the_starting_grid(monkeypatch, tmp_path):
    fake(monkeypatch, tmp_path, lambda o, c, s: 0.8 + peak(c["lr"], 1e-5))
    assert tune.search("infonce", {}, (1e-4, 3e-4, 1e-3))[0] == 1e-5
    tested = [k for k in tune.scores]
    assert any("lr-3e-06" in k for k in tested) and any("lr-3e-05" in k for k in tested)


@pytest.mark.parametrize("gain,expected", [(0.003, "projection"), (0.02, "full")])
def test_simplest_mode_unless_another_is_clearly_better(monkeypatch, tmp_path, gain, expected):
    best = {"projection": 1e-3, "lora_vision": 3e-4, "lora": 3e-4, "full": 1e-5}
    fake(
        monkeypatch,
        tmp_path,
        lambda o, c, s: 0.8 + gain * (c["tune"] == "full") + peak(c["lr"], best[c["tune"]]),
    )
    assert tune.choose()["unicl"]["tune"] == expected


def test_settings_noise_and_own_rates(monkeypatch, tmp_path):
    own = {"unicl": 3e-4, "infonce": 3e-5, "proxy": 1e-4, "classid": 1e-3, "shuffled": 3e-4}

    def value(o, c, s):
        v = 0.7 + peak(c["lr"], own[o]) + 0.05 * (c["tune"] == "lora")
        v += 0.02 * c["augment"]  # helps
        v += 0.004 * (c["lora_rank"] == 32)  # below the margin: refused
        v -= 0.01 * (c["weight_decay"] == 0)  # hurts: refused although simpler
        v += peak(c["proxy_lr"], 1e-2) if c["proxy_lr"] else 0
        return v

    fake(monkeypatch, tmp_path, value)
    final = tune.choose()
    for o, lr in own.items():
        assert final[o]["lr"] == lr
        assert final[o]["augment"] is True and final[o]["tune"] == "lora"
        assert "lora_rank" not in final[o] or final[o]["lora_rank"] == 4
        assert "weight_decay" not in final[o]
    assert final["proxy"]["proxy_lr"] == 1e-2


def test_seed_noise_widens_the_margin(monkeypatch, tmp_path):
    # seeds differ by 2 points, so a 2-point gain is not accepted
    fake(monkeypatch, tmp_path, lambda o, c, s: 0.7 + 0.02 * s + 0.02 * c["augment"] + peak(c["lr"], 1e-3))
    assert "augment" not in tune.choose()["unicl"]


def test_tags_are_unique_and_match_the_start():
    assert tune.tag_of({"lr": tune.CONFIG["lr"], "tune": "lora"}) == ""
    assert tune.tag_of({"lr": 3e-4, "tune": "full"}) == "lr-0.0003_tune-full"
