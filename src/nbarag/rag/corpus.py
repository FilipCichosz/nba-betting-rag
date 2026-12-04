"""Build documents and chunks from raw ESPN news, injury snapshots and the project's method docs.

Usage: python -m nbarag.rag.corpus
Rebuilds the corpus tables from raw files; embeddings of unchanged chunks are kept.
"""

import html
import logging
import re
from collections.abc import Iterator
from html.parser import HTMLParser

import pandas as pd

from ..config import RAW, ROOT
from ..db import connect, migrate, upsert
from ..ingest.espn_fetch import TRICODE
from ..ingest.news_fetch import read

log = logging.getLogger("corpus")
TYPES = {"Preview": "preview", "Recap": "recap", "HeadlineNews": "news", "Story": "story"}
CHUNK_CHARS = 1_200  # about 300 tokens: small enough to point at one fact, big enough to read
METHOD_DOCS = ["results.md"]
BLOCK = {"p", "br", "li", "h1", "h2", "h3", "hl2", "hr", "ul", "div", "tr"}
PLAYER_LINK = re.compile(r"/player/_/id/(\d+)")
# ESPN team ids, from site.api.espn.com/.../teams (stable since 2002)
ESPN_TEAM = {1: "ATL", 2: "BOS", 3: "NO", 4: "CHI", 5: "CLE", 6: "DAL", 7: "DEN", 8: "DET",
             9: "GS", 10: "HOU", 11: "IND", 12: "LAC", 13: "LAL", 14: "MIA", 15: "MIL", 16: "MIN",
             17: "BKN", 18: "NY", 19: "ORL", 20: "PHI", 21: "PHX", 22: "POR", 23: "SAC", 24: "SA",
             25: "OKC", 26: "UTAH", 27: "WSH", 28: "TOR", 29: "MEM", 30: "CHA"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in BLOCK:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag in BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        self.out.append(data)


def to_text(story: str) -> str:
    """Article HTML to plain paragraphs. ESPN media placeholders like <photo1> disappear."""
    p = _Text()
    p.feed(story or "")
    text = html.unescape("".join(p.out)).replace("\r", "")
    paras = (" ".join(x.split()) for x in re.split(r"\n\s*\n", text))
    return "\n\n".join(x for x in paras if x)


def chunk(body: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Pack whole paragraphs up to `limit`; split an over-long paragraph at sentence ends."""
    pieces: list[str] = []
    for para in body.split("\n\n"):
        if len(para) <= limit:
            pieces.append(para)
            continue
        cur = ""
        for sent in re.split(r"(?<=[.!?])\s+", para):
            if cur and len(cur) + len(sent) + 1 > limit:
                pieces.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            pieces.append(cur)
    out, cur = [], ""
    for piece in pieces:
        if cur and len(cur) + len(piece) + 2 > limit:
            out.append(cur)
            cur = piece
        else:
            cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        out.append(cur)
    return out


def news_docs(teams: dict[str, int], athletes: dict[int, int],
              games: dict[str, str]) -> Iterator[dict]:
    seen: set[str] = set()
    for path in sorted((RAW / "espn_news").glob("*.json.gz")):
        for item in read(path)["items"]:
            kind, did = TYPES.get(item.get("type")), f"espn:{item['id']}"
            body = to_text(item.get("story") or "")
            if kind is None or did in seen or len(body) < 200:
                continue
            seen.add(did)
            cats = item.get("categories", [])
            espn_teams = {c["teamId"] for c in cats if c.get("type") == "team" and c.get("teamId")}
            espn_ath = {c["athleteId"] for c in cats if c.get("type") == "athlete"
                        and c.get("athleteId")}
            espn_ath |= {int(x) for x in PLAYER_LINK.findall(item.get("story") or "")}
            team_ids = sorted({teams[t] for t in (TRICODE.get(ESPN_TEAM.get(i, ""),
                               ESPN_TEAM.get(i)) for i in espn_teams) if t in teams})
            game = str(item.get("gameId") or "")
            published = pd.Timestamp(item["published"])
            modified = pd.Timestamp(item.get("lastModified") or item["published"])
            yield {
                "doc_id": did, "source": "espn_news", "doc_type": kind,
                "title": " ".join((item.get("headline") or "").split()), "body": body,
                "published_at": published, "available_at": max(published, modified),
                "game_id": games.get(game),
                "team_ids": team_ids,
                "player_ids": sorted({athletes[a] for a in espn_ath if a in athletes}),
                "url": ((item.get("links") or {}).get("web") or {}).get("href"),
                "author": item.get("byline") or item.get("source"),
            }


def injury_docs(teams: dict[str, int], athletes: dict[int, int]) -> Iterator[dict]:
    """One document per injury note per update. The note's own date is when ESPN wrote it."""
    seen: set[str] = set()
    for path in sorted((RAW / "espn_injuries").glob("*.json.gz")):
        snap = read(path)
        for team in snap["injuries"]:
            for inj in team.get("injuries", []):
                ath = inj.get("athlete") or {}
                did = f"injury:{inj['id']}:{inj.get('date')}"
                text = " ".join(x for x in (inj.get("shortComment"), inj.get("longComment")) if x)
                if did in seen or not text or not inj.get("date"):
                    continue
                seen.add(did)
                tri = ((ath.get("team") or {}).get("abbreviation")) or team.get("abbreviation")
                aid = int(ath["links"][0]["href"].split("/id/")[1].split("/")[0]) if (
                    ath.get("links") and "/id/" in ath["links"][0].get("href", "")) else None
                when = pd.Timestamp(inj["date"])
                yield {
                    "doc_id": did, "source": "espn_injuries", "doc_type": "injury_note",
                    "title": f"{ath.get('displayName', 'Unknown')} injury update: "
                             f"{inj.get('status', '')}",
                    "body": text, "published_at": when, "available_at": when, "game_id": None,
                    "team_ids": [teams[t] for t in [TRICODE.get(tri, tri)] if t in teams],
                    "player_ids": [athletes[aid]] if aid in athletes else [],
                    "url": None, "author": "ESPN",
                }


def method_docs() -> Iterator[dict]:
    for name in METHOD_DOCS:
        path = ROOT / "docs" / name
        text = path.read_text(encoding="utf-8")
        when = pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
        # Markdown tables read badly as chunks; keep them but as one paragraph per table.
        body = re.sub(r"\n(?=\|)", " ", text)
        yield {"doc_id": f"method:{name}", "source": "method", "doc_type": "method",
               "title": text.splitlines()[0].lstrip("# ").strip(), "body": body,
               "published_at": when, "available_at": when, "game_id": None, "team_ids": [],
               "player_ids": [], "url": f"docs/{name}", "author": "project"}


def context_line(doc: dict, tricode: dict[int, str]) -> str:
    teams = ", ".join(tricode[t] for t in doc["team_ids"] if t in tricode)
    day = doc["published_at"].tz_convert("America/New_York").strftime("%Y-%m-%d")
    return f"{doc['title']} | {doc['doc_type']} | {day}" + (f" | {teams}" if teams else "")


def chunk_rows(doc: dict, tricode: dict[int, str]) -> list[dict]:
    ctx = context_line(doc, tricode)
    return [{"chunk_id": f"{doc['doc_id']}#{n}", "doc_id": doc["doc_id"], "n": n, "text": t,
             "context": ctx, "available_at": doc["available_at"], "doc_type": doc["doc_type"],
             "game_id": doc["game_id"], "team_ids": doc["team_ids"],
             "player_ids": doc["player_ids"]} for n, t in enumerate(chunk(doc["body"]))]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with connect() as conn:
        migrate(conn)
        teams = dict(conn.execute("SELECT tricode, team_id FROM teams").fetchall())
        tricode = {v: k for k, v in teams.items()}
        athletes = {int(a): p for a, p in conn.execute(
            "SELECT athlete_id, player_id FROM espn_athletes WHERE player_id IS NOT NULL")}
        games = dict(conn.execute("SELECT event_id, game_id FROM espn_events").fetchall())
        docs = [*news_docs(teams, athletes, games), *injury_docs(teams, athletes), *method_docs()]
        chunks = [c for d in docs for c in chunk_rows(d, tricode)]
        ddf, cdf = pd.DataFrame(docs), pd.DataFrame(chunks)
        with conn.transaction():
            # Only new or changed chunks are rewritten, so unchanged ones keep their embedding.
            old = dict(conn.execute("SELECT chunk_id, context || text FROM chunks").fetchall())
            new_txt = dict(zip(cdf["chunk_id"], cdf["context"] + cdf["text"], strict=True))
            gone = [cid for cid, txt in old.items() if new_txt.get(cid) != txt]
            conn.execute("DELETE FROM documents WHERE NOT (doc_id = ANY(%s))",
                         [list(ddf["doc_id"])])
            conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", [gone])
            upsert(conn, "documents", ddf, ["doc_id"])
            fresh = cdf[[old.get(c) != t for c, t in zip(cdf["chunk_id"],
                                                         cdf["context"] + cdf["text"],
                                                         strict=True)]]
            upsert(conn, "chunks", fresh, ["chunk_id"])
        log.info("%d documents, %d chunks: %d new or changed, %d removed; by type %s", len(ddf),
                 len(cdf), len(fresh), len(old.keys() - new_txt.keys()),
                 ddf["doc_type"].value_counts().to_dict())


if __name__ == "__main__":
    main()
