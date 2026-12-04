"""Research assistant: Gemini plans, our tools supply every number and article.

Usage: python -m nbarag.agent.agent "Is Rudy Gobert under 1.5 blocks worth a look tonight?"
"""

import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from . import tools as T
from .llm import LLM, calls, text

log = logging.getLogger("agent")
MAX_STEPS = 6
SYSTEM = """You are an NBA betting research assistant for one user. Today is {today} (US Eastern);
the current time is {now} UTC. You can only know what the tools return.

Rules:
1. Every number (stats, projections, lines, odds, probabilities, edges) must come from a tool
   result in this conversation. Never estimate or recall numbers yourself.
2. Cite sources inline with their refs, e.g. [S1] for stats tools and [N2] for articles.
3. If the tools do not answer the question, say "not enough data" and say what is missing.
4. Before discussing a prop, check injury and rotation news for the player and his team.
   The model assumes the player plays and does not know about teammates' absences.
5. Be honest about the model: its edge over closing lines was not proven in testing, and
   calibrated probabilities stay close to the bookmaker's. Never promise profit or call a bet
   safe or a lock. You give research, not instructions; the user decides.
6. Summarise articles in your own words; quote at most a short phrase.
7. Be concise: a direct answer first, then the key evidence as short bullets.
"""


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[dict]
    steps: list[dict] = field(default_factory=list)
    model: str = ""
    seconds: float = 0.0


class Agent:
    def __init__(self, conn, embed=None, llm: LLM | None = None) -> None:
        self.conn, self.embed, self.llm = conn, embed, llm or LLM()

    def ask(self, question: str, history: list[dict] | None = None,
            as_of: datetime | None = None) -> Answer:
        t0 = time.time()
        ctx = T.Context(self.conn, as_of or datetime.now(UTC), self.embed)
        system = SYSTEM.format(today=T.et_day(ctx.as_of), now=ctx.as_of.strftime("%Y-%m-%d %H:%M"))
        contents = [*(history or []), {"role": "user", "parts": [{"text": question}]}]
        steps = []
        for _ in range(MAX_STEPS):
            reply = self.llm.turn(contents, system, T.DECLARATIONS)
            contents.append(reply)
            todo = calls(reply)
            if not todo:
                return self._done(question, text(reply), ctx, steps, t0)
            parts = []
            for call in todo:
                result = self._run(ctx, call["name"], call.get("args") or {})
                steps.append({"tool": call["name"], "args": call.get("args") or {},
                              "ok": "error" not in result})
                resp = {"name": call["name"], "response": result}
                if call.get("id"):
                    resp["id"] = call["id"]
                parts.append({"functionResponse": resp})
            contents.append({"role": "user", "parts": parts})
        contents.append({"role": "user", "parts": [{"text": "Answer now with what you have."}]})
        reply = self.llm.turn(contents, system, [])
        return self._done(question, text(reply), ctx, steps, t0)

    def _run(self, ctx: T.Context, name: str, args: dict) -> dict:
        fn = T.FUNCS.get(name)
        if fn is None:
            return {"error": f"no tool {name}"}
        try:
            return fn(ctx, **args)
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}
        except Exception as e:  # a tool failure should become an answer, not a crash
            log.exception("tool %s failed", name)
            self.conn.rollback()
            return {"error": f"{type(e).__name__}: {e}"[:300]}

    def _done(self, q, answer, ctx, steps, t0) -> Answer:
        cited = {r for group in re.findall(r"\[([^\]]+)\]", answer)
                 for r in re.findall(r"\b[SN]\d+\b", group)}  # [S1], [S1, N2], [S1][N2]
        used = {s["ref"] for s in ctx.sources if s["ref"] in cited}
        return Answer(q, answer or "No answer.", [s for s in ctx.sources if s["ref"] in used],
                      steps, self.llm.last_model, round(time.time() - t0, 1))


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    from ..db import connect
    from ..rag.embed import Embedder

    with connect() as conn:
        a = Agent(conn, Embedder().query).ask(" ".join(sys.argv[1:]))
    print(a.answer, "\n")
    for s in a.sources:
        print(f"[{s['ref']}] {s['title']} ({s.get('date', '')}) {s.get('url') or ''}")
    print(f"\n{a.model}, {a.seconds}s, tools: {json.dumps([s['tool'] for s in a.steps])}")


if __name__ == "__main__":
    main()
