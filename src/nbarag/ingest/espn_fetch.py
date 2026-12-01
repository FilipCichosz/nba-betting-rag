"""Download raw ESPN odds, props and game summaries, one gzipped JSON per finished game.

Usage: python -m nbarag.ingest.espn_fetch [SEASON ...] [--limit N]
Re-running skips games already on disk. Parsing lives in espn_load.py.
"""

import argparse
import gzip
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import requests

from ..config import CURRENT_SEASON, RAW
from ..db import connect

log = logging.getLogger("espn_fetch")
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/events"
ODDS_SEASONS = ["2023-24", "2024-25", "2025-26", CURRENT_SEASON]
WORKERS = 4
MIN_GAP_S = 0.2  # global: at most 5 requests per second
# ESPN -> NBA tricodes where they differ
TRICODE = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS",
           "BK": "BKN", "PHO": "PHX"}
PROP_BOOKS = {"40", "45", "47", "58", "100"}  # DraftKings, Caesars NJ, MGM, ESPN BET, DraftKings
_local = threading.local()
_lock = threading.Lock()
_next = [0.0]


def get(url: str) -> dict | None:
    """GET JSON with a global throttle. None means a real 404; other failures raise."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    for attempt in range(5):
        with _lock:
            slot = max(_next[0], time.monotonic())
            _next[0] = slot + MIN_GAP_S
        time.sleep(max(0.0, slot - time.monotonic()))
        try:
            r = _local.s.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if attempt == 4:
                raise
            log.warning("retry %s: %s", url, e)
            time.sleep(3 * 2**attempt)
    raise AssertionError("unreachable")


def is_live(provider: dict) -> bool:
    return "live" in provider["name"].lower()


def day_events(day: str) -> dict[tuple[str, str], str]:
    """{(home, away) NBA tricodes: ESPN event id} for one Eastern date."""
    data = get(f"{SITE}/scoreboard?dates={day.replace('-', '')}&limit=100") or {"events": []}
    out = {}
    for e in data["events"]:
        side = {c["homeAway"]: c["team"]["abbreviation"]
                for c in e["competitions"][0]["competitors"]}
        out[tuple(TRICODE.get(side[k], side[k]) for k in ("home", "away"))] = e["id"]
    return out


def all_pages(url: str) -> list[dict] | None:
    first = get(f"{url}?limit=1000&page=1")
    if first is None:
        return None
    items = first["items"]
    for page in range(2, first.get("pageCount", 1) + 1):
        items += (get(f"{url}?limit=1000&page={page}") or {"items": []})["items"]
    return items


def fetch_event(event_id: str) -> dict:
    base = f"{CORE}/{event_id}/competitions/{event_id}/odds"
    odds = all_pages(base) or []
    props = {}
    for o in odds:
        pid = o["provider"]["id"]
        if "propBets" in o and pid in PROP_BOOKS and not is_live(o["provider"]):
            props[pid] = all_pages(f"{base}/{pid}/propBets")
    s = get(f"{SITE}/summary?event={event_id}") or {}
    summary = {"players": s.get("boxscore", {}).get("players"), "article": s.get("article"),
               "header_id": s.get("header", {}).get("id")}
    return {"event_id": event_id, "fetched_at": datetime.now(UTC).isoformat(),
            "odds": odds, "props": props, "summary": summary}


def path_for(season: str, game_id: str) -> Path:
    return RAW / "espn" / season / f"{game_id}.json.gz"


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    tmp.replace(path)  # atomic, so an interrupted run never leaves half a file


def fetch_season(conn, season: str, limit: int | None) -> None:
    rows = conn.execute(
        """SELECT g.game_id, g.game_date::text, h.tricode, a.tricode FROM games g
           JOIN teams h ON h.team_id=g.home_team_id JOIN teams a ON a.team_id=g.away_team_id
           WHERE season=%s AND status=3 ORDER BY game_date, game_id""", (season,)).fetchall()
    todo = [r for r in rows if not path_for(season, r[0]).exists()]
    if limit:
        todo = todo[:: max(1, len(todo) // limit)][:limit]  # spread across the season
    days = sorted({r[1] for r in todo})
    log.info("%s: %d games to fetch over %d days", season, len(todo), len(days))
    done = failed = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        events = dict(zip(days, ex.map(day_events, days), strict=True))
        futures = {}
        for gid, day, home, away in todo:
            eid = events[day].get((home, away))
            if eid is None:
                log.warning("no ESPN event for %s %s %s-%s", gid, day, home, away)
            else:
                futures[ex.submit(fetch_event, eid)] = gid
        for f in as_completed(futures):
            try:
                save(path_for(season, futures[f]), f.result())
                done += 1
            except Exception as e:  # noqa: BLE001 - one bad game must not stop the season
                failed += 1
                log.error("%s failed: %s", futures[f], e)
            if done and done % 100 == 0:
                log.info("%s: %d/%d", season, done, len(futures))
    log.info("%s finished: %d saved, %d failed", season, done, failed)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="*")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    with connect() as conn:
        for season in a.seasons or ODDS_SEASONS:
            fetch_season(conn, season, a.limit)


if __name__ == "__main__":
    main()
