"""Parse raw ESPN files into Postgres. Usage: python -m nbarag.ingest.espn_load [SEASON ...]"""

import gzip
import json
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime

import pandas as pd

from ..config import RAW
from ..db import connect, migrate, upsert
from .espn_fetch import ODDS_SEASONS, is_live

log = logging.getLogger("espn_load")
# Not sportsbooks: prediction/model feeds that ESPN lists next to real books.
NOT_BOOKS = {"accuscore", "betegy", "numberfire", "teamrankings"}
MARKETS = {
    "Total Points": "pts", "Total Rebounds": "reb", "Total Assists": "ast",
    "Total 3-Point Field Goals": "fg3m", "Total Steals": "stl", "Total Blocks": "blk",
    "Total Turnovers": "tov", "Total Points and Rebounds": "pts_reb",
    "Total Points and Assists": "pts_ast", "Total Assists and Rebounds": "reb_ast",
    "Total Points, Rebounds, and Assists": "pts_reb_ast", "Total Steals and Blocks": "stl_blk",
}
# DraftKings stopped labelling sides in 2025-26. Over comes first: checked against outcomes.
OVER_FIRST = {"100"}
HOLD = (1.0, 1.2)  # sum of implied probabilities for a believable two-way market
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z ]", "", s.replace("-", " "))
    return " ".join(SUFFIX.sub("", s).split())


def price(american: str | None) -> float | None:
    """American odds text to decimal odds."""
    if not american:
        return None
    if american.strip().lower() == "even":
        return 2.0
    try:
        a = float(american)
    except ValueError:  # e.g. "OFF"
        return None
    if abs(a) < 100:
        return None
    return round(1 + (a / 100 if a > 0 else 100 / -a), 4)


def number(text: str | None) -> float | None:
    if text is None:
        return None
    if str(text).strip().lower() in ("pk", "even"):
        return 0.0
    try:
        return float(text)
    except ValueError:
        return None


def american(d: dict | None, key: str) -> str | None:
    return ((d or {}).get(key) or {}).get("american")


def fair_market(a: float | None, b: float | None) -> bool:
    return bool(a and b and HOLD[0] <= 1 / a + 1 / b <= HOLD[1])


def parse_game_odds(game_id: str, odds: list[dict]) -> list[dict]:
    rows = []
    for o in odds:
        p = o["provider"]
        if is_live(p) or p["name"].lower() in NOT_BOOKS:
            continue
        for phase in ("open", "close"):
            top = o.get(phase)
            home = (o.get("homeTeamOdds") or {}).get(phase)
            away = (o.get("awayTeamOdds") or {}).get(phase)
            row = {
                "home_spread": number(american(home, "pointSpread")),
                "home_spread_price": price(american(home, "spread")),
                "away_spread_price": price(american(away, "spread")),
                "total": number(american(top, "total")),
                "over_price": price(american(top, "over")),
                "under_price": price(american(top, "under")),
                "home_ml": price(american(home, "moneyLine")),
                "away_ml": price(american(away, "moneyLine")),
            }
            # Blank out any market whose two sides do not form a believable price.
            for x, y, line in (("home_spread_price", "away_spread_price", "home_spread"),
                               ("over_price", "under_price", "total"),
                               ("home_ml", "away_ml", None)):
                if not fair_market(row[x], row[y]):
                    row[x] = row[y] = None
                    if line:
                        row[line] = None
            if any(v is not None for v in row.values()):
                rows.append({"game_id": game_id, "provider_id": p["id"], "provider": p["name"],
                             "phase": phase} | row)
    return rows


def athlete_id(item: dict) -> str:
    return item["athlete"]["$ref"].split("/athletes/")[1].split("?")[0]


def pair_sides(items: list[dict], provider_id: str) -> list[tuple[dict, dict, str]]:
    """(over, under, source) pairs from one player's items in one market."""
    groups = defaultdict(list)
    for q in items:
        t = q["odds"].get("total") or {}
        groups[(t.get("open"), t.get("value"))].append(q)
    pairs = []
    for g in groups.values():
        labelled = {}
        for q in g:
            for side in ("over", "under"):
                if side in (q.get("current") or {}) or side in (q.get("open") or {}):
                    labelled.setdefault(side, []).append(q)
        if len(labelled.get("over", [])) == 1 and len(labelled.get("under", [])) == 1:
            pairs.append((labelled["over"][0], labelled["under"][0], "label"))
        elif not labelled and provider_id in OVER_FIRST and len(g) == 2:
            pairs.append((g[0], g[1], "order"))
    return pairs


def parse_props(game_id: str, props: dict, tipoff: datetime, players: dict[str, int],
                stats: Counter) -> list[dict]:
    rows = []
    for pid, items in props.items():
        by_key = defaultdict(list)
        for q in items or []:
            market = MARKETS.get(q["type"]["name"])
            if market and "athlete" in q:
                by_key[(athlete_id(q), market)].append(q)
        for (aid, market), group in by_key.items():
            player = players.get(aid)
            if player is None:
                stats["prop_player_unmapped"] += 1
                continue
            pairs = pair_sides(group, pid)
            if not pairs:
                stats["prop_unpaired"] += 1
            for phase, field in (("open", "open"), ("last", "value")):
                best = None
                for over, under, src in pairs:
                    o = price((over["odds"].get("american") or {}).get(field))
                    u = price((under["odds"].get("american") or {}).get(field))
                    line = number((over["odds"].get("total") or {}).get(field))
                    if line is None or not fair_market(o, u):
                        continue
                    balance = abs(1 / o - 1 / u)  # main line = the most even one
                    if best is None or balance < best[0]:
                        upd = max(pd.Timestamp(over["lastUpdated"]),
                                  pd.Timestamp(under["lastUpdated"]))
                        best = (balance, {
                            "game_id": game_id, "player_id": player, "provider_id": pid,
                            "market": market, "phase": phase, "line": line, "over_price": o,
                            "under_price": u, "updated_at": upd,
                            "pregame": bool(upd < tipoff) if phase == "last" else None,
                            "side_source": src})
                if best:
                    rows.append(best[1])
    return rows


def box_athletes(d: dict) -> list[dict]:
    return [x for t in d["summary"]["players"] or [] for s in t["statistics"][:1]
            for x in s["athletes"] if x["athlete"].get("id") and x["athlete"].get("displayName")]


def map_athletes(files: dict[str, dict], box: dict[str, dict[str, set[int]]]) -> pd.DataFrame:
    """Match ESPN athletes to NBA players by name within the games both sources say they played."""
    votes, names = defaultdict(Counter), {}
    for gid, d in files.items():
        for x in box_athletes(d):
            aid, name = x["athlete"]["id"], x["athlete"]["displayName"]
            names[aid] = name
            found = box.get(gid, {}).get(norm_name(name), set())
            if len(found) == 1:
                votes[aid][next(iter(found))] += 1
    rows = []
    for aid, name in names.items():
        # A clear winner only; two NBA players sharing one ESPN id stays unmapped.
        top = votes[aid].most_common(2)
        ok = top and (len(top) == 1 or top[0][1] >= 5 * top[1][1])
        rows.append({"athlete_id": aid, "name": name, "player_id": top[0][0] if ok else None})
    df = pd.DataFrame(rows)
    return df.assign(player_id=df["player_id"].astype("Int64"))


def load_season(conn, season: str) -> None:
    files = {}
    for path in sorted((RAW / "espn" / season).glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            files[path.name.removesuffix(".json.gz")] = json.load(f)
    if not files:
        log.warning("%s: no raw files", season)
        return
    tip = dict(conn.execute("SELECT game_id, tipoff_utc FROM games WHERE season=%s",
                            (season,)).fetchall())
    box: dict = defaultdict(lambda: defaultdict(set))
    for gid, pid, name in conn.execute(
        """SELECT game_id, player_id, p.name FROM player_game JOIN players p USING (player_id)
           JOIN games USING (game_id) WHERE season=%s""", (season,)):
        box[gid][norm_name(name)].add(pid)

    ath = map_athletes(files, box)
    known = dict(conn.execute("SELECT athlete_id, player_id FROM espn_athletes "
                              "WHERE player_id IS NOT NULL").fetchall())
    for a, p in ath.dropna().set_index("athlete_id")["player_id"].items():
        known.setdefault(a, int(p))
    ath["player_id"] = ath["athlete_id"].map(known).astype("Int64")

    stats: Counter = Counter()
    events, odds, props, absent = [], [], [], {}
    for gid, d in files.items():
        events.append({"game_id": gid, "event_id": d["event_id"], "fetched_at": d["fetched_at"]})
        odds += parse_game_odds(gid, d["odds"])
        props += parse_props(gid, d["props"], tip[gid], known, stats)
        played = {p for ids in box[gid].values() for p in ids}
        for x in box_athletes(d):
            p = known.get(x["athlete"]["id"])
            if x.get("didNotPlay") and p and p not in played:
                reason = (x.get("reason") or "").strip().upper() or None
                absent[(gid, p)] = {"game_id": gid, "player_id": p, "reason": reason,
                                    "coach_decision": reason == "COACH'S DECISION"}
    with conn.transaction():
        # Rebuild per season so rows a parser fix no longer produces do not linger.
        for table in ("game_odds", "player_props", "player_absences"):
            conn.execute(f"DELETE FROM {table} t USING games g "
                         "WHERE g.game_id=t.game_id AND g.season=%s", (season,))
        for table, rows, keys in (
            ("espn_athletes", ath, ["athlete_id"]),
            ("espn_events", events, ["game_id"]),
            ("game_odds", odds, ["game_id", "provider_id", "phase"]),
            ("player_props", props, ["game_id", "player_id", "provider_id", "market", "phase"]),
            ("player_absences", list(absent.values()), ["game_id", "player_id"]),
        ):
            df = pd.DataFrame(rows)
            if len(df):
                upsert(conn, table, df, keys)
    log.info("%s: %d events, %d odds, %d props, %d absences, unmapped athletes %d, %s", season,
             len(events), len(odds), len(props), len(absent), ath["player_id"].isna().sum(),
             dict(stats))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with connect() as conn:
        migrate(conn)
        for season in sys.argv[1:] or ODDS_SEASONS:
            load_season(conn, season)


if __name__ == "__main__":
    main()
