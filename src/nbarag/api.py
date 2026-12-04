"""HTTP API over the tools and the assistant. Run: uvicorn nbarag.api:app --port 8000

Local use only (binds to 127.0.0.1 in scripts/app.ps1). Analysis only: places no bets.
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import tools as T
from .agent.agent import Agent
from .agent.llm import LLMError
from .db import connect


@lru_cache(maxsize=1)
def embedder():
    """BGE-M3 on the GPU, loaded once on first use (about 10 s)."""
    from .rag.embed import Embedder

    return Embedder().query


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    embedder.cache_clear()


app = FastAPI(title="NBA betting research", version="0.6", lifespan=lifespan)


class Turn(BaseModel):
    role: str = Field(pattern="^(user|model)$")
    text: str


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    history: list[Turn] = []


def embed(text: str) -> list[float]:
    return embedder()(text)  # the model loads on the first search, not on every request


def call(fn, **kw) -> dict:
    with connect() as conn:
        out = fn(T.Context(conn, datetime.now(UTC), embed), **kw)
    if "error" in out:
        raise HTTPException(404, out["error"])
    return out


@app.get("/health")
def health() -> dict:
    with connect() as conn:
        n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"ok": True, "chunks": n}


@app.post("/ask")
def ask(req: Ask) -> dict:
    history = [{"role": t.role, "parts": [{"text": t.text}]} for t in req.history[-10:]]
    with connect() as conn:
        try:
            return asdict(Agent(conn, embed).ask(req.question, history))
        except LLMError as e:
            raise HTTPException(503, f"Gemini unavailable: {e}") from e


@app.get("/games")
def games(date: str | None = None) -> dict:
    return call(T.games, date=date)


@app.get("/slate")
def slate(date: str | None = None, team: str | None = None, market: str | None = None,
          player: str | None = None, min_edge: float = -1.0, limit: int = 500) -> dict:
    return call(T.slate, date=date, team=team, market=market, player=player,
                min_edge=min_edge, limit=limit)


@app.get("/player/{name}")
def player(name: str, last_n: int = 10) -> dict:
    return call(T.player, name=name, last_n=last_n)


@app.get("/team/{name}")
def team(name: str, last_n: int = 10) -> dict:
    return call(T.team, name=name, last_n=last_n)


@app.get("/news")
def news(q: str, days: int = 7, player: str | None = None, team: str | None = None,
         k: int = 8) -> dict:
    return call(T.news, query=q, days=days, player=player, team=team, k=k)
