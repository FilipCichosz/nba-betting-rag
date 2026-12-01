import numpy as np
import pandas as pd
import pytest

from nbarag.model import evaluate as ev


def frame(**kw):
    base = {"game_id": "g", "market": "pts", "y": 25.0, "open_p": 0.60, "open_q": 0.5,
            "open_line": 20.5, "open_over": 1.91, "open_under": 1.91, "close_line": 21.5,
            "close_q": 0.5, "close_p": 0.55, "close_over": 1.91, "close_under": 1.91}
    return pd.DataFrame([base | kw])


def test_winning_losing_and_push_profit():
    assert ev.bets(frame(), "open", 0.02)["profit"].item() == pytest.approx(0.91)
    assert ev.bets(frame(y=10.0), "open", 0.02)["profit"].item() == -1
    assert ev.bets(frame(y=20.0, open_line=20.0), "open", 0.02)["profit"].item() == 0


def test_no_bet_without_edge():
    assert len(ev.bets(frame(open_p=0.52), "open", 0.02)) == 0


def test_clv_sign_follows_the_side_taken():
    assert ev.bets(frame(), "open", 0.02)["clv"].item() == 1
    assert ev.bets(frame(open_p=0.40), "open", 0.02)["clv"].item() == -1


def test_clv_uses_price_when_line_is_unchanged():
    f = frame(close_line=20.5, close_q=0.54)
    assert ev.bets(f, "open", 0.02)["clv"].item() == 1


def synthetic(informative: bool, n=6000):
    """The book knows half the signal; the model either knows the rest or adds pure noise."""
    rng = np.random.default_rng(3)
    book, extra = rng.normal(0, 0.15, n), rng.normal(0, 0.4, n)
    y = rng.random(n) < 1 / (1 + np.exp(-(book + extra)))
    noise = extra if informative else rng.normal(0, 0.4, n)
    return pd.DataFrame({"game_id": rng.integers(0, 400, n).astype(str), "close_line": 0.5,
                         "y": y.astype(float), "close_q": 1 / (1 + np.exp(-book)),
                         "close_p": 1 / (1 + np.exp(-(book + noise)))})


def test_blend_weight_separates_signal_from_noise():
    good = ev.blend_weight(synthetic(True), "close")
    assert good["lo"] < 1 < good["hi"]
    assert good["lo"] > 0.5
    noise = ev.blend_weight(synthetic(False), "close")
    assert noise["lo"] < 0 < noise["hi"]


def test_ece_is_small_when_calibrated_and_large_when_not():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.3, 0.7, 20_000)
    y = (rng.random(20_000) < p).astype(float)
    assert ev.ece(p, y) < 0.02
    assert ev.ece(np.clip(p + 0.15, 0, 1), y) > 0.1


def test_calibration_only_uses_earlier_months(monkeypatch):
    monkeypatch.setattr(ev, "MIN_CAL", 500)
    d = synthetic(True)
    days = np.random.default_rng(5).integers(0, 90, len(d))
    d["tipoff"] = pd.Timestamp("2024-11-02", tz="UTC") + pd.to_timedelta(days, unit="D")
    d["market"] = "pts"
    full = ev.calibrate(d, "close")
    cut = d["tipoff"] < pd.Timestamp("2025-01-01T05:00Z")
    part = ev.calibrate(d[cut], "close")
    pd.testing.assert_series_equal(full.loc[cut, "close_cal"], part["close_cal"])
    changed = d.assign(y=np.where(cut, d["y"], 1 - d["y"]))
    again = ev.calibrate(changed, "close")
    pd.testing.assert_series_equal(full.loc[cut, "close_cal"], again.loc[cut, "close_cal"])
    assert full.loc[d["tipoff"] < pd.Timestamp("2024-11-30", tz="UTC"), "close_cal"].isna().all()


def test_opening_bets_do_not_depend_on_the_close():
    skewed = frame(close_q=0.9, close_line=30.5)
    missing = frame(close_q=np.nan, close_line=np.nan)
    assert len(ev.bets(skewed, "open", 0.02)) == len(ev.bets(missing, "open", 0.02)) == 1
    assert ev.bets(missing, "open", 0.02)["clv"].item() == 0
