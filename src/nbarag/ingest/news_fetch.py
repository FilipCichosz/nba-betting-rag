"""Download ESPN NBA news by day, plus a snapshot of the current injury notes.

Usage: python -m nbarag.ingest.news_fetch [--start 2023-10-01] [--end YYYY-MM-DD]
One gzipped JSON per day in data/raw/espn_news/. Past days already on disk are skipped; the last
three days are always refetched because articles keep arriving. Text is copyrighted: local only.
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta

from ..config import RAW
from .espn_fetch import SITE, WORKERS, get, save

log = logging.getLogger("news_fetch")
NEWS = "https://now.core.api.espn.com/v1/sports/news"
NBA_LEAGUE_ID = 46
PAGE = 50
MAX_PAGES = 20
REFRESH_DAYS = 3


def is_nba(item: dict) -> bool:
    return any(c.get("leagueId") == NBA_LEAGUE_ID for c in item.get("categories", []))


def fetch_day(day: date) -> list[dict]:
    """All NBA items ESPN files under one date. The feed mixes every basketball league."""
    items: list[dict] = []
    for page in range(MAX_PAGES):
        url = f"{NEWS}?sport=basketball&dates={day:%Y%m%d}&limit={PAGE}&offset={page * PAGE}"
        batch = (get(url) or {}).get("headlines", [])
        items += [h for h in batch if is_nba(h)]
        if len(batch) < PAGE:
            return items
    log.warning("%s: stopped after %d pages, day may be incomplete", day, MAX_PAGES)
    return items


def day_path(day: date):
    return RAW / "espn_news" / f"{day:%Y-%m-%d}.json.gz"


def fetch_injuries() -> None:
    data = get(f"{SITE}/injuries")
    now = datetime.now(UTC)
    save(RAW / "espn_injuries" / f"{now:%Y-%m-%dT%H%M}.json.gz",
         {"fetched_at": now.isoformat(), "injuries": (data or {}).get("injuries", [])})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2023, 10, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=datetime.now(UTC).date())
    a = ap.parse_args()
    fresh = a.end - timedelta(days=REFRESH_DAYS)
    days = [a.start + timedelta(n) for n in range((a.end - a.start).days + 1)]
    todo = [d for d in days if d >= fresh or not day_path(d).exists()]
    log.info("%d days to fetch", len(todo))

    def one(day: date) -> int:
        items = fetch_day(day)
        save(day_path(day), {"date": day.isoformat(),
                             "fetched_at": datetime.now(UTC).isoformat(), "items": items})
        return len(items)

    with ThreadPoolExecutor(WORKERS) as ex:
        counts = list(ex.map(one, todo))
    log.info("saved %d days, %d items", len(counts), sum(counts))
    fetch_injuries()
    log.info("saved injury snapshot")


def read(path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    main()
