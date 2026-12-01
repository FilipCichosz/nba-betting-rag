import numpy as np
import pandas as pd
import pytest

from nbarag.model import dist, features
from nbarag.model.data import PLAYER_STATS


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    pg, tg = [], []
    for i in range(40):
        tip = pd.Timestamp("2024-11-01", tz="UTC") + pd.Timedelta(days=2 * i)
        gid = f"{i:03d}"
        for team, opp in ((1, 2), (2, 1)):
            tg.append({"game_id": gid, "team_id": team, "opp_id": opp, "tipoff": tip,
                       "pace": rng.normal(100, 3), "off_rating": rng.normal(112, 8),
                       "def_rating": rng.normal(112, 8)}
                      | {s: float(rng.integers(5, 120)) for s in features.BASE})
            for p in range(5):
                pg.append({"game_id": gid, "player_id": team * 10 + p, "team_id": team,
                           "opp_id": opp, "season": "2024-25", "game_type": "regular",
                           "tipoff": tip, "home": team == 1, "minutes": rng.uniform(5, 40),
                           "usg_pct": rng.uniform(0.1, 0.3)}
                          | {s: float(rng.poisson(5)) for s in PLAYER_STATS})
    return pd.DataFrame(pg), pd.DataFrame(tg)


FEATURES = sorted({c for m in features.MARKETS for c in features.market_features(m)} - {"min_pred"})


def at(df, gid):
    return df[df["game_id"] == gid].sort_values("player_id")[FEATURES].reset_index(drop=True)


def test_future_games_do_not_change_features(frames):
    pg, tg = frames
    full = at(features.build(pg, tg), "025")
    cut = at(features.build(pg[pg["game_id"] <= "025"], tg[tg["game_id"] <= "025"]), "025")
    pd.testing.assert_frame_equal(full, cut)


def test_own_result_does_not_change_features(frames):
    pg, tg = (f.copy() for f in frames)
    before = at(features.build(pg, tg), "025")
    pg.loc[pg["game_id"] == "025", [*PLAYER_STATS, "minutes", "usg_pct"]] = 999.0
    tg.loc[tg["game_id"] == "025", [*features.BASE, *features.TEAM]] = 999.0
    pd.testing.assert_frame_equal(before, at(features.build(pg, tg), "025"))


def test_upcoming_row_matches_the_row_once_played(frames):
    pg, tg = (f[f["game_id"] <= "025"].copy() for f in frames)
    played = at(features.build(pg, tg), "025")
    pg.loc[pg["game_id"] == "025", [*PLAYER_STATS, "minutes", "usg_pct"]] = np.nan
    tg.loc[tg["game_id"] == "025", [*features.BASE, *features.TEAM]] = np.nan
    pd.testing.assert_frame_equal(played, at(features.build(pg, tg), "025"))


def test_past_results_do_change_features(frames):
    pg, tg = (f.copy() for f in frames)
    before = at(features.build(pg, tg), "025")
    pg.loc[pg["game_id"] == "024", "pts"] += 30
    assert not before["pts_fast"].equals(at(features.build(pg, tg), "025")["pts_fast"])


def test_prob_over_matches_simulation_and_settles_pushes():
    rng = np.random.default_rng(1)
    mu, alpha = 18.0, 0.12
    y = rng.poisson(rng.gamma(1 / alpha, mu * alpha, 400_000))
    assert dist.prob_over(mu, alpha, 17.5) == pytest.approx((y > 17.5).mean(), abs=0.003)
    want = (y > 18).sum() / (y != 18).sum()
    assert dist.prob_over(mu, alpha, 18.0) == pytest.approx(want, abs=0.003)


def test_dispersion_is_recovered():
    rng = np.random.default_rng(2)
    mu = rng.uniform(5, 30, 30_000)
    y = rng.poisson(rng.gamma(1 / 0.15, mu * 0.15))
    cv = np.full_like(mu, 0.2)
    a = dist.alpha_of(dist.fit_dispersion(y, mu, cv), mu, cv)
    assert np.median(a) == pytest.approx(0.15, abs=0.02)


def test_devig():
    assert dist.devig(1.91, 1.91) == pytest.approx(0.5)
    assert dist.devig(1.5, 2.8) > 0.6
