"""Tools the assistant can call. Numbers come only from here (SQL, model, ESPN lines); text
comes from the news search. Every tool respects ctx.as_of and registers citable sources.
"""

import difflib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd

from ..model import slate as sl
from ..model.data import _read
from ..rag import search as rs

ET = "America/New_York"
STATS = ["minutes", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov"]
MARKETS = ["pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "pts_reb", "pts_ast", "reb_ast",
           "pts_reb_ast", "stl_blk"]
SLATE_FRESH = timedelta(hours=2)  # older saved lines are re-fetched from ESPN
FAILED_S = 600
FAILED: dict[str, tuple[float, str]] = {}  # day -> (when, why) of the last failed refresh


@dataclass
class Context:
    conn: object
    as_of: datetime = field(default_factory=lambda: datetime.now(UTC))
    embed: object = None  # callable str -> vector; None = keyword-only news search
    sources: list[dict] = field(default_factory=list)
    _entities: rs.Entities | None = None

    @property
    def entities(self) -> rs.Entities:
        if self._entities is None:
            self._entities = rs.Entities(self.conn)
        return self._entities

    @property
    def live(self) -> bool:
        return abs((datetime.now(UTC) - self.as_of).total_seconds()) < 3600

    def cite(self, prefix: str, **info) -> str:
        ref = f"{prefix}{sum(s['ref'].startswith(prefix) for s in self.sources) + 1}"
        self.sources.append({"ref": ref, **info})
        return ref


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso", double_precision=3))


def et_day(ts: datetime) -> str:
    return pd.Timestamp(ts).tz_convert(ET).strftime("%Y-%m-%d")


def find_player(ctx: Context, name: str) -> tuple[int, str] | None:
    """Exact folded name, then all words contained, then a close spelling (recent players first)."""
    names = dict(ctx.conn.execute("""
        SELECT p.player_id, p.name FROM players p JOIN player_game USING (player_id)
        JOIN games g USING (game_id) GROUP BY 1, 2 ORDER BY max(g.tipoff_utc) DESC""").fetchall())
    fold = {pid: rs._fold(n) for pid, n in names.items()}
    q = rs._fold(name).strip()
    for test in (lambda f: f == q, lambda f: all(w in f.split() for w in q.split())):
        hit = next((pid for pid, f in fold.items() if test(f)), None)
        if hit:
            return hit, names[hit]
    close = difflib.get_close_matches(q, list(fold.values()), n=1, cutoff=0.8)
    if close:
        pid = next(p for p, f in fold.items() if f == close[0])
        return pid, names[pid]
    return None


def find_team(ctx: Context, name: str) -> int | None:
    teams, _ = ctx.entities.find(name)
    if teams:
        return teams[0]
    row = ctx.conn.execute("SELECT team_id FROM teams WHERE upper(tricode) = upper(%s)",
                           [name.strip()]).fetchone()
    return row[0] if row else None


def games(ctx: Context, date: str | None = None) -> dict:
    day = date or et_day(ctx.as_of)
    df = _read(ctx.conn, """
        SELECT g.game_id, g.tipoff_utc, a.tricode AS away, h.tricode AS home, g.status,
          CASE WHEN g.tipoff_utc <= %s THEN g.away_score END AS away_score,
          CASE WHEN g.tipoff_utc <= %s THEN g.home_score END AS home_score
        FROM games g JOIN teams h ON h.team_id = g.home_team_id
        JOIN teams a ON a.team_id = g.away_team_id
        WHERE g.game_date = %s ORDER BY g.tipoff_utc""", (ctx.as_of, ctx.as_of, day))
    df["tipoff_et"] = pd.to_datetime(df["tipoff_utc"], utc=True).dt.tz_convert(ET).dt.strftime(
        "%H:%M")
    ref = ctx.cite("S", kind="stats", title=f"NBA schedule {day}")
    return {"source": ref, "date": day, "games": records(df.drop(columns="tipoff_utc"))}


def slate(ctx: Context, date: str | None = None, player: str | None = None,
          team: str | None = None, market: str | None = None, min_edge: float = -1.0,
          limit: int = 15) -> dict:
    day = date or et_day(ctx.as_of)
    path = sl.path_for(day)
    d, note = None, None
    if path.exists():
        d = pd.read_csv(path)
        if "fetched_at" not in d:  # slates saved before the column existed
            d["fetched_at"] = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
    stale = d is None or (pd.Timestamp.now("UTC") - pd.to_datetime(d["fetched_at"].iloc[0])
                          > SLATE_FRESH)
    failed = FAILED.get(day)
    if d is not None and day < et_day(datetime.now(UTC)):
        note = "archived slate: lines as saved before the games, not refreshed"
    elif failed and time.time() - failed[0] < FAILED_S:  # ESPN fetches are slow: don't repeat
        if d is None:
            return {"error": failed[1]}
        note = f"showing lines saved earlier; refresh failed: {failed[1]}"
    elif stale and ctx.live:
        try:
            d = sl.build(ctx.conn, day)
            FAILED.pop(day, None)
        except sl.SlateError as e:
            FAILED[day] = (time.time(), str(e))
            if d is None:
                return {"error": str(e)}
            note = f"showing lines saved earlier; refresh failed: {e}"
    if d is None:
        return {"error": f"no saved slate for {day}; historical lines are not in the slate"}
    if player:
        hit = find_player(ctx, player)
        if not hit:
            return {"error": f"unknown player {player!r}"}
        d = d[d["player_id"] == hit[0]]
    if team:
        tid = find_team(ctx, team)
        tri = ctx.conn.execute("SELECT tricode FROM teams WHERE team_id = %s", [tid]).fetchone()
        d = d[d["team"] == (tri[0] if tri else team.upper())]
    if market:
        d = d[d["market"] == market]
    d = d[d["ev"] >= min_edge].sort_values("ev", ascending=False).head(limit)
    fetched = pd.to_datetime(d["fetched_at"]).max() if len(d) else None
    ref = ctx.cite("S", kind="stats", title=f"Prop slate {day}: ESPN lines + model",
                   date=str(fetched)[:16] if fetched is not None else day)
    d = d.assign(favourite=d["over_price"].lt(d["under_price"]).map({True: "over",
                                                                     False: "under"}))
    out = d.assign(model_p=d["model_p"].round(3), book_p=d["book_p"].round(3),
                   cal_p=d["cal_p"].round(3), ev=d["ev"].round(3), mu=d["mu"].round(2),
                   minutes=d["minutes"].round(1))
    cols = ["name", "team", "market", "line", "pick", "ev", "cal_p", "book_p", "model_p", "mu",
            "minutes", "over_price", "under_price", "favourite"]
    return {"source": ref, "date": day, "lines_fetched_utc": str(fetched)[:16],
            **({"note": note} if note else {}),
            "how_to_read": "Prices are decimal odds: the LOWER price is the side the book thinks "
                           "more likely (`favourite`). "
                           "mu = projected mean; model_p = raw model P(over); book_p = "
                           "bookmaker fair P(over), margin removed; cal_p = book moved toward "
                           "the model by its historical weight; ev = expected profit per 1 unit "
                           "on `pick` at the offered price. Holdout: no edge vs closing lines.",
            "props": records(out[cols])}


def player(ctx: Context, name: str, last_n: int = 10) -> dict:
    hit = find_player(ctx, name)
    if not hit:
        return {"error": f"unknown player {name!r}"}
    pid, full = hit
    logs = _read(ctx.conn, f"""
        SELECT g.game_date, t.tricode AS team, o.tricode AS opp,
          g.home_team_id = pg.team_id AS home, g.season, {", ".join("pg." + s for s in STATS)}
        FROM player_game pg JOIN games g USING (game_id) JOIN teams t ON t.team_id = pg.team_id
        JOIN teams o ON o.team_id = CASE WHEN g.home_team_id = pg.team_id
          THEN g.away_team_id ELSE g.home_team_id END
        WHERE pg.player_id = %s AND g.tipoff_utc < %s
        ORDER BY g.tipoff_utc DESC LIMIT 200""", (pid, ctx.as_of))
    if logs.empty:
        return {"error": f"no games for {full} before {ctx.as_of:%Y-%m-%d}"}
    season = logs[logs["season"] == logs["season"].iloc[0]]
    proj = _read(ctx.conn, """
        SELECT DISTINCT ON (pr.market) pr.market, round(pr.mu::numeric, 2) AS mu,
          round(pr.minutes::numeric, 1) AS minutes, g.game_date, h.tricode AS home,
          a.tricode AS away
        FROM projections pr JOIN games g USING (game_id)
        JOIN teams h ON h.team_id = g.home_team_id JOIN teams a ON a.team_id = g.away_team_id
        WHERE pr.player_id = %s AND g.tipoff_utc > %s AND pr.created_at <= %s
        ORDER BY pr.market, g.tipoff_utc, pr.created_at DESC""", (pid, ctx.as_of, ctx.as_of))
    ref = ctx.cite("S", kind="stats", title=f"{full}: NBA game logs and projections")
    return {"source": ref, "player": full, "team": logs["team"].iloc[0],
            "season": season["season"].iloc[0], "season_games": len(season),
            "season_avg": season[STATS].mean().round(1).to_dict(),
            f"last_{last_n}_avg": logs.head(last_n)[STATS].mean().round(1).to_dict(),
            "last_games": records(logs.head(last_n).drop(columns="season")),
            "next_game_projection": records(proj) if len(proj) else
            "none: run model.predict for upcoming games",
            "note": "projections assume the player plays; injuries are not modelled"}


def team(ctx: Context, name: str, last_n: int = 10) -> dict:
    tid = find_team(ctx, name)
    if tid is None:
        return {"error": f"unknown team {name!r}"}
    df = _read(ctx.conn, """
        SELECT g.game_date, o.tricode AS opp, g.home_team_id = tg.team_id AS home, tg.won,
          tg.pts, og.pts AS opp_pts, round(tg.pace::numeric, 1) AS pace,
          round(tg.off_rating::numeric, 1) AS off_rtg, round(tg.def_rating::numeric, 1) AS def_rtg,
          g.season
        FROM team_game tg JOIN games g USING (game_id)
        JOIN team_game og ON og.game_id = tg.game_id AND og.team_id <> tg.team_id
        JOIN teams o ON o.team_id = og.team_id
        WHERE tg.team_id = %s AND g.tipoff_utc < %s ORDER BY g.tipoff_utc DESC LIMIT 100""",
                (tid, ctx.as_of))
    tri = ctx.conn.execute("SELECT tricode, name FROM teams WHERE team_id = %s", [tid]).fetchone()
    if df.empty:
        return {"error": f"no games for {tri[1]}"}
    season = df[df["season"] == df["season"].iloc[0]]
    ref = ctx.cite("S", kind="stats", title=f"{tri[1]}: NBA team game logs")
    return {"source": ref, "team": tri[1], "season": season["season"].iloc[0],
            "record": f"{int(season['won'].sum())}-{int((~season['won']).sum())}",
            "season_avg": season[["pts", "opp_pts", "pace", "off_rtg", "def_rtg"]].mean()
            .round(1).to_dict(),
            "last_games": records(df.head(last_n).drop(columns="season"))}


def news(ctx: Context, query: str, days: int = 7, player: str | None = None,
         team: str | None = None, k: int = 6) -> dict:
    f = rs.Filters(ctx.as_of, since=ctx.as_of - timedelta(days=max(1, min(days, 365))))
    if player and (hit := find_player(ctx, player)):
        f.player_ids = [hit[0]]
    if team and (tid := find_team(ctx, team)) is not None:
        f.team_ids = [tid]
    opt = rs.Options(half_life=2.0 if days <= 30 else None, entities=ctx.entities)
    mode = "hybrid" if ctx.embed else "keyword"
    hits = rs.search(ctx.conn, query, f, mode=mode, k=40, embed=ctx.embed, opt=opt)
    out, seen = [], set()
    for h in hits:
        doc = h.chunk_id.split("#")[0]
        if doc in seen:
            continue
        seen.add(doc)
        row = ctx.conn.execute("SELECT title, doc_type, published_at, url FROM documents "
                               "WHERE doc_id = %s", [doc]).fetchone()
        ref = ctx.cite("N", kind="news", title=row[0], doc_type=row[1],
                       date=et_day(row[2]), url=row[3])
        out.append({"ref": ref, "title": row[0], "type": row[1], "date_et": et_day(row[2]),
                    "text": h.text[:900]})
        if len(out) >= k:
            break
    return {"as_of": ctx.as_of.isoformat()[:16], "results": out or "no articles found"}


FUNCS = {"games": games, "slate": slate, "player": player, "team": team, "news": news}
S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}
DECLARATIONS = [
    {"name": "games", "description": "NBA games on a date (Eastern time), with tip-off times.",
     "parameters": {"type": "object", "properties": {
         "date": S | {"description": "YYYY-MM-DD; default today"}}}},
    {"name": "slate", "description": "Player prop lines for a date with the model's projection, "
     "probabilities and expected value, sorted by expected value. Filter by player, team or "
     "market. Use for any question about props, lines, edges or picks.",
     "parameters": {"type": "object", "properties": {
         "date": S | {"description": "YYYY-MM-DD; default today"},
         "player": S, "team": S | {"description": "name, nickname or tricode"},
         "market": S | {"enum": MARKETS},
         "min_edge": N | {"description": "minimum ev, e.g. 0.03; default all"},
         "limit": I}}},
    {"name": "player", "description": "A player's recent game logs, season and recent averages, "
     "and the model's projection for his next game.",
     "parameters": {"type": "object", "properties": {"name": S, "last_n": I},
                    "required": ["name"]}},
    {"name": "team", "description": "A team's record, averages and recent results.",
     "parameters": {"type": "object", "properties": {"name": S, "last_n": I},
                    "required": ["name"]}},
    {"name": "news", "description": "Search NBA news, injury notes, previews and recaps written "
     "before the current time. Use for injuries, lineups, rotations, context and anything not in "
     "the numbers. Returns numbered sources to cite.",
     "parameters": {"type": "object", "properties": {
         "query": S, "days": I | {"description": "look-back window, default 7"},
         "player": S, "team": S, "k": I}, "required": ["query"]}},
]
