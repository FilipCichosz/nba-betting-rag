"""Score projections against results and bookmaker prices.

Usage: python -m nbarag.model.evaluate dev|holdout
dev = 2023-24 and 2024-25 (look and adjust). holdout = 2025-26 on (score once, design frozen).
Writes docs/eval_<set>.md
"""

import sys

import numpy as np
import pandas as pd

from ..config import ROOT
from ..db import connect
from . import dist
from .data import _read
from .train import OUT

SETS = {"dev": ["2023-24", "2024-25"], "holdout": ["2025-26", "2026-27"]}
BOOKS = ["58", "100", "40", "47", "45"]  # one book per prop: first that quoted it
EDGES = [0.02, 0.05, 0.08]
NEAR_EVEN = 0.10  # ignore skewed alternate lines: |fair over prob - 0.5| must be below this
RNG_SEED = 11
BOOT = 2_000
MIN_CAL = 3_000  # past props needed to fit a calibration


def load_props(conn) -> pd.DataFrame:
    """One row per (game, player, market) from one book. Opening bets must not depend on anything
    about the closing line, so closing columns may be missing and *_ok flags are separate."""
    p = _read(conn, """
        SELECT o.game_id, o.player_id, o.market, o.provider_id,
          o.line AS open_line, o.over_price AS open_over, o.under_price AS open_under,
          l.line AS close_line, l.over_price AS close_over, l.under_price AS close_under
        FROM player_props o LEFT JOIN player_props l ON l.game_id = o.game_id
          AND l.player_id = o.player_id AND l.market = o.market
          AND l.provider_id = o.provider_id AND l.phase = 'last'
        WHERE o.phase = 'open'""")
    num = [c for c in p if c.startswith(("open_", "close_"))]
    p[num] = p[num].astype(float)
    for k in ("open", "close"):
        p[f"{k}_q"] = dist.devig(p[f"{k}_over"], p[f"{k}_under"])
        p[f"{k}_ok"] = (p[f"{k}_q"] - 0.5).abs() < NEAR_EVEN
    rank = p["provider_id"].map({b: i for i, b in enumerate(BOOKS)})
    return (p.assign(rank=rank).sort_values("rank")
            .drop_duplicates(["game_id", "player_id", "market"]).drop(columns="rank"))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(p, y, bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    idx = np.argsort(p)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(idx, bins))
                 / len(p))


def game_boot(df: pd.DataFrame, col: str) -> tuple[float, float]:
    """95% interval of a mean, resampling whole games because props in a game move together."""
    g = df.groupby("game_id")[col].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(RNG_SEED)
    pick = rng.integers(0, len(g), (BOOT, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def point_accuracy(pr: pd.DataFrame) -> pd.DataFrame:
    """MAE against baselines, on every player-game."""
    rows = []
    for m, x in pr.groupby("market", sort=False):
        x = x.dropna(subset=["mu_rate"])
        rows.append({"market": m, "n": len(x),
                     "mae_baseline": (x["y"] - x["mu_rate"]).abs().mean(),
                     "mae_model": (x["y"] - x["mu"]).abs().mean(),
                     "bias": (x["mu"] - x["y"]).mean()})
    df = pd.DataFrame(rows)
    return df.assign(gain_pct=100 * (1 - df["mae_model"] / df["mae_baseline"]))


def with_probs(pr: pd.DataFrame, props: pd.DataFrame) -> pd.DataFrame:
    d = pr.merge(props, on=["game_id", "player_id", "market"], validate="1:1")
    d = d.dropna(subset=["alpha"])
    for k in ("open", "close"):
        d[f"{k}_p"] = dist.prob_over(d["mu"], d["alpha"], d[f"{k}_line"])
    return d


def newton(base, cols, y, w=None, steps: int = 8) -> np.ndarray:
    """Logistic regression with a fixed offset."""
    x = np.column_stack(cols)
    w = np.ones(len(y)) if w is None else w
    beta = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(base + x @ beta)))
        h = (x * (w * p * (1 - p))[:, None]).T @ x
        beta = beta + np.linalg.solve(h, x.T @ (w * (y - p)))
    return beta


def calibrate(d: pd.DataFrame, k: str) -> pd.DataFrame:
    """Walk-forward by month. *_bias = book + constant (no model). *_cal = book + constant +
    weight * (model - book). Fitted per market on earlier months only."""
    month = d["tipoff"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m")
    base = logit(d[f"{k}_q"].to_numpy())
    gap = logit(d[f"{k}_p"].to_numpy()) - base
    y = (d["y"] > d[f"{k}_line"]).to_numpy(float)
    live = (d["y"] != d[f"{k}_line"]).to_numpy()
    market = d["market"].to_numpy()
    bias, cal = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for m in sorted(month.unique()):
        past_all, now_all = (month < m).to_numpy() & live, (month == m).to_numpy()
        for mk in np.unique(market[now_all]):
            now, past = now_all & (market == mk), past_all & (market == mk)
            if past.sum() < MIN_CAL:
                past = past_all  # thin market: borrow from all markets
            if past.sum() < MIN_CAL:
                continue
            one = np.ones(past.sum())
            b = newton(base[past], [one], y[past])
            c = newton(base[past], [one, gap[past]], y[past])
            bias[now] = 1 / (1 + np.exp(-(base[now] + b[0])))
            cal[now] = 1 / (1 + np.exp(-(base[now] + c[0] + c[1] * gap[now])))
    return d.assign(**{f"{k}_bias": bias, f"{k}_cal": cal})


def skill_table(d: pd.DataFrame, k: str) -> pd.DataFrame:
    """Brier improvement x 10,000 (positive = better), 95% interval by game."""
    rows = []
    for m, x in [("ALL", d), *d.groupby("season"), *d.groupby("market", sort=False)]:
        x = x[(x["y"] != x[f"{k}_line"]) & x[f"{k}_cal"].notna()]
        if len(x) < 500:
            continue
        y = (x["y"] > x[f"{k}_line"]).to_numpy(float)
        e = {v: 1e4 * (x[f"{k}_{v}"].to_numpy() - y) ** 2 for v in ("q", "bias", "cal")}
        row = {"group": m, "n": len(x), "brier_book": e["q"].mean() / 1e4,
               "brier_cal": e["cal"].mean() / 1e4,
               "ece_cal": ece(x[f"{k}_cal"].to_numpy(), y)}
        for name, ref in (("vs_book", "q"), ("vs_bias", "bias")):
            lo, hi = game_boot(x.assign(_d=e[ref] - e["cal"]), "_d")
            row |= {name: (e[ref] - e["cal"]).mean(), f"{name}_lo": lo, f"{name}_hi": hi}
        rows.append(row)
    return pd.DataFrame(rows)


def market_table(d: pd.DataFrame, k: str) -> pd.DataFrame:
    rows = []
    groups = [("ALL", d), *d.groupby("market", sort=False)]
    for m, x in groups:
        x = x[x["y"] != x[f"{k}_line"]]
        y = (x["y"] > x[f"{k}_line"]).to_numpy(float)
        p, q = x[f"{k}_p"].to_numpy(), x[f"{k}_q"].to_numpy()
        rows.append({"market": m, "n": len(x), "brier_5050": 0.25, "brier_book": brier(q, y),
                     "brier_model": brier(p, y), "ll_book": logloss(q, y),
                     "ll_model": logloss(p, y), "ece_book": ece(q, y), "ece_model": ece(p, y),
                     "over_rate": y.mean(), "mean_model_p": p.mean()})
    return pd.DataFrame(rows)


def blend_weight(d: pd.DataFrame, k: str) -> dict:
    """Does the model know anything the book does not? Outcome regressed on the book's log-odds
    (fixed offset) plus model-minus-book log-odds. Weight 0 = no extra information."""
    x = d[d["y"] != d[f"{k}_line"]]
    y = (x["y"] > x[f"{k}_line"]).to_numpy(float)
    base = logit(x[f"{k}_q"].to_numpy())
    gap = logit(x[f"{k}_p"].to_numpy()) - base
    games = pd.factorize(x["game_id"])[0]

    def fit(w):
        return newton(base, [np.ones(len(y)), gap], y, w)[1]

    rng = np.random.default_rng(RNG_SEED)
    n = games.max() + 1
    boots = [fit(np.bincount(rng.integers(0, n, n), minlength=n)[games].astype(float))
             for _ in range(200)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"line": k, "weight": fit(np.ones(len(y))), "lo": lo, "hi": hi}


def bets(d: pd.DataFrame, k: str, edge: float, prob: str = "p") -> pd.DataFrame:
    """Flat one-unit bets where the expected value at the offered price beats `edge`."""
    d = d[d[f"{k}_{prob}"].notna()]
    p = d[f"{k}_{prob}"]
    ev_over, ev_under = p * d[f"{k}_over"] - 1, (1 - p) * d[f"{k}_under"] - 1
    over = ev_over >= ev_under
    pick = np.where(over, ev_over, ev_under) > edge
    b = d[pick].assign(over=over[pick])
    won = np.where(b["over"], b["y"] > b[f"{k}_line"], b["y"] < b[f"{k}_line"])
    push = b["y"] == b[f"{k}_line"]
    pr = np.where(b["over"], b[f"{k}_over"], b[f"{k}_under"])
    b["profit"] = np.where(push, 0.0, np.where(won, pr - 1, -1.0))
    # Closing-line value: the model-free check. Positive = the market later moved our way.
    move = np.sign(b["close_line"] - b["open_line"])
    tie = np.sign(b["close_q"] - b["open_q"]) * (move == 0)
    b["clv"] = ((move + tie) * np.where(b["over"], 1, -1)).fillna(0)
    return b


def bet_table(sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for k, d in sets.items():
        for prob in ("p", "bias", "cal"):
            for e in EDGES:
                for s, x in [("ALL", d), *d.groupby("season")]:
                    b = bets(x, k, e, prob)
                    if len(b) < 50:
                        continue
                    lo, hi = game_boot(b, "profit")
                    moved = b[b["clv"] != 0]
                    rows.append({"line": k, "prob": prob, "min_edge": e, "season": s,
                                 "bets": len(b), "roi": b["profit"].mean(), "roi_lo": lo,
                                 "roi_hi": hi, "over_share": b["over"].mean(),
                                 "clv_won": (moved["clv"] > 0).mean() if k == "open" else np.nan})
    return pd.DataFrame(rows)


def control_table(sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Reference bettors with no model: what the bookmaker's margin alone costs."""
    rows = []
    for k, d in sets.items():
        for side in ("over", "under"):
            hit = d["y"] > d[f"{k}_line"] if side == "over" else d["y"] < d[f"{k}_line"]
            profit = np.where(d["y"] == d[f"{k}_line"], 0.0,
                              np.where(hit, d[f"{k}_{side}"] - 1, -1.0))
            rows.append({"line": k, "bet_every": side, "bets": len(d), "roi": profit.mean()})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    f = df.copy()
    for c in f.select_dtypes("float"):
        f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    head = "| " + " | ".join(f.columns) + " |\n|" + "---|" * len(f.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in f.to_numpy()) + "\n"


def report(name: str) -> str:
    pr = pd.read_parquet(OUT)
    with connect() as conn:
        d = with_probs(pr, load_props(conn))
    # Calibration walks forward over everything up to the set being scored, never past it.
    d = d[d["season"] <= SETS[name][-1]]
    sets = {}
    for k in ("open", "close"):
        x = calibrate(d[d[f"{k}_ok"]], k)
        sets[k] = x[x["season"].isin(SETS[name])]
    pr = pr[pr["season"].isin(SETS[name])]
    d = sets["close"]
    by_season = pd.concat(
        [market_table(x, "close").head(1).assign(market=s) for s, x in d.groupby("season")])
    parts = [
        f"# Projection evaluation: {name} ({', '.join(SETS[name])})\n",
        "Minutes MAE: model {:.3f}, rolling average {:.3f}\n".format(
            *(pr.drop_duplicates(["game_id", "player_id"]).pipe(
                lambda x: ((x["minutes"] - x["min_pred"]).abs().mean(),
                           (x["minutes"] - x["min_ewm10"]).abs().mean())))),
        "## Point accuracy, all player-games\n", md(point_accuracy(pr)),
        "## Probabilities vs closing lines\n", md(market_table(d, "close")),
        "## Same, by season\n", md(by_season),
        "## Probabilities vs opening lines\n", md(market_table(sets["open"], "open").head(1)),
        "## Extra information beyond the book (0 = none)\n",
        md(pd.DataFrame([blend_weight(sets[k], k) for k in sets])),
        "## Calibrated model vs closing line (Brier x 10,000)\n", md(skill_table(d, "close")),
        "## Calibrated model vs opening line (Brier x 10,000)\n", md(skill_table(sets["open"], "open")),
        "## Simulated flat bets: p = raw model, bias = book + constant, cal = calibrated\n",
        md(bet_table(sets)),
        "## Controls\n", md(control_table(sets)),
    ]
    return "\n".join(parts)


def main() -> None:
    name = sys.argv[1]
    text = report(name)
    path = ROOT / "docs" / f"eval_{name}.md"
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
