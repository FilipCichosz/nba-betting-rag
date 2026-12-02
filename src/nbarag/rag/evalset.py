"""Labelled retrieval questions built from database metadata, so every label is exact.

Usage: python -m nbarag.rag.evalset  ->  eval/questions.jsonl (committed; holds no article text)

Types (each question has an as_of time and the set of relevant doc_ids):
  recap    "How did X do against Y last night?"  relevant: that game's recap
  preview  "X vs Y tonight: what should I know?"  relevant: that game's preview
  injury   "What's the latest on P's injury?"     relevant: injury headlines tagged with P in
                                                  the INJURY_DAYS before as_of
  method   questions about this project's model   relevant: the method document
Questions never name a date, so the as_of time must do the work: this is what tests recency.
Half go to dev (for tuning), half to test (reported once).
"""

import json
import random
from datetime import timedelta

from ..config import ROOT
from ..db import connect

OUT = ROOT / "eval" / "questions.jsonl"
SEED = 7
N = {"recap": 50, "preview": 50, "injury": 50}
INJURY_DAYS = 4
INJURY_RE = (r"\(\w+\)|injur|ankle|knee|hamstring|questionable|sidelined|strain|sprain|surgery"
             r"|out vs|out for|concussion|illness|calf|groin|back spasms")
SINCE = "2024-10-01"  # leave a full season of older articles to compete with the right one

RECAP_Q = ["How did the {a} do against the {b} last night?",
           "Who led the {a} in scoring in their game with the {b}?",
           "{a} vs {b} result and key performances",
           "What happened in the {b} game against the {a}?"]
PREVIEW_Q = ["{a} at {b} tonight: what should I know before the game?",
             "Who is out for {a} vs {b} tonight?",
             "Preview of tonight's {a} and {b} matchup",
             "Key storylines for the {b} hosting the {a} tonight"]
INJURY_Q = ["What's the latest on {p}'s injury?",
            "Is {p} playing tonight?",
            "{p} injury update",
            "Will {p} miss the next game?"]
METHOD_Q = ["How are the player prop projections calibrated against the bookmaker line?",
            "Does the model beat the closing line?",
            "How is data leakage prevented in the projection model?",
            "Which probability distribution is used for player stat outcomes?",
            "How were the simulated bets evaluated and what were the returns?",
            "What are the known limitations of the betting model?"]


def nickname(team: str) -> str:
    return "Trail Blazers" if team.endswith("Trail Blazers") else team.split()[-1]


def build() -> list[dict]:
    rng = random.Random(SEED)
    out: list[dict] = []
    with connect() as conn:
        names = dict(conn.execute("SELECT team_id, name FROM teams").fetchall())
        rows = conn.execute("""
            SELECT d.doc_id, d.doc_type, d.available_at, g.tipoff_utc, g.home_team_id,
                   g.away_team_id
            FROM documents d JOIN games g USING (game_id)
            WHERE d.doc_type IN ('recap', 'preview') AND g.tipoff_utc >= %s
            ORDER BY d.doc_id""", [SINCE]).fetchall()
        for kind, templates in (("recap", RECAP_Q), ("preview", PREVIEW_Q)):
            pool = [r for r in rows if r[1] == kind]
            for doc_id, _, avail, tip, home, away in rng.sample(pool, N[kind]):
                a, b = nickname(names[away]), nickname(names[home])
                if kind == "recap":
                    as_of = avail + timedelta(hours=rng.uniform(4, 20))
                else:  # after the preview appears, before tip-off
                    room = (tip - avail).total_seconds() / 3600
                    as_of = tip - timedelta(hours=rng.uniform(0.25, min(room, 6.0) - 0.05))
                out.append({"type": kind, "question": rng.choice(templates).format(a=a, b=b),
                            "as_of": as_of.isoformat(), "relevant": [doc_id]})

        heads = conn.execute(f"""
            SELECT d.doc_id, d.available_at, d.player_ids[1], p.name FROM documents d
            JOIN players p ON p.player_id = d.player_ids[1]
            WHERE d.doc_type = 'news' AND cardinality(d.player_ids) = 1
              AND d.title ~* '{INJURY_RE}' AND d.published_at >= %s
              AND d.title ILIKE '%%' || split_part(p.name, ' ', -1) || '%%'
            ORDER BY d.doc_id""", [SINCE]).fetchall()
        for _, avail, pid, name in rng.sample(heads, N["injury"]):
            as_of = avail + timedelta(hours=rng.uniform(1, 12))
            rel = [r[0] for r in conn.execute(f"""
                SELECT doc_id FROM documents WHERE %s = ANY(player_ids)
                  AND doc_type IN ('news', 'story', 'injury_note') AND title ~* '{INJURY_RE}'
                  AND available_at <= %s AND available_at > %s ORDER BY doc_id""",
                [pid, as_of, as_of - timedelta(days=INJURY_DAYS)])]
            out.append({"type": "injury", "question": rng.choice(INJURY_Q).format(p=name),
                        "as_of": as_of.isoformat(), "relevant": rel})

        method_at = conn.execute("SELECT available_at FROM documents WHERE doc_type = 'method'"
                                 ).fetchone()[0]
        for q in METHOD_Q:
            out.append({"type": "method", "question": q,
                        "as_of": (method_at + timedelta(days=1)).isoformat(),
                        "relevant": ["method:results.md"]})
    rng.shuffle(out)
    for i, q in enumerate(out):
        q["id"], q["split"] = i, "dev" if i % 2 == 0 else "test"
    return out


def load(split: str | None = None) -> list[dict]:
    qs = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]
    return [q for q in qs if split in (None, q["split"])]


def main() -> None:
    qs = build()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("".join(json.dumps(q) + "\n" for q in qs), encoding="utf-8")
    by = {}
    for q in qs:
        by.setdefault(q["type"], []).append(len(q["relevant"]))
    print(len(qs), "questions;", {k: (len(v), round(sum(v) / len(v), 1)) for k, v in by.items()},
          "(count, mean relevant docs)")


if __name__ == "__main__":
    main()
