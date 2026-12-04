"""Gemini over plain REST with function calling. The rest of the project only sees `LLM.turn`.

Free tier: models are tried in order; 429/5xx moves to the next one after a short wait.
The key is sent in a header (never in the URL) and never logged.
"""

import logging
import os
import time

import requests

from .. import config  # noqa: F401 - loads .env

log = logging.getLogger("llm")
API = "https://generativelanguage.googleapis.com/v1beta/models"
# Flash is better at tool use; Lite is the free-tier fallback when Flash is overloaded.
MODELS = os.environ.get("GEMINI_MODELS", "gemini-flash-latest,gemini-flash-lite-latest").split(",")
RETRY = {429, 500, 502, 503, 504}
COOL_S = 120
COOL: dict[str, float] = {}  # model -> time it may be tried again (shared by all clients)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, models: list[str] | None = None, temperature: float = 0.2) -> None:
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise LLMError("GEMINI_API_KEY is not set in .env")
        self.models = models or MODELS
        self.temperature = temperature
        self.session = requests.Session()
        self.last_model = ""

    def turn(self, contents: list[dict], system: str, tools: list[dict]) -> dict:
        """One model turn. Returns the candidate's content ({"role": "model", "parts": [...]}),
        which must be appended to `contents` unchanged (it may carry thought signatures)."""
        body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
                "tools": [{"functionDeclarations": tools}] if tools else [],
                "generationConfig": {"temperature": self.temperature}}
        errors = []
        for attempt in range(3):
            ready = [m for m in self.models if COOL.get(m, 0) < time.time()] or self.models
            for model in ready:
                try:
                    r = self.session.post(f"{API}/{model}:generateContent", json=body,
                                          headers={"x-goog-api-key": self.key}, timeout=120)
                except requests.RequestException as e:
                    errors.append(f"{model}: {type(e).__name__}")
                    continue
                if r.ok:
                    data = r.json()
                    cands = data.get("candidates") or []
                    if cands and cands[0].get("content", {}).get("parts"):
                        self.last_model = data.get("modelVersion", model)
                        return cands[0]["content"]
                    errors.append(f"{model}: empty ({cands[0].get('finishReason') if cands else data.get('promptFeedback')})")
                    continue
                msg = r.json().get("error", {}).get("message", "")[:120] if r.content else ""
                errors.append(f"{model}: {r.status_code} {msg}")
                if r.status_code not in RETRY:
                    raise LLMError(errors[-1])
                COOL[model] = time.time() + COOL_S  # overloaded or rate-limited: skip a while
            time.sleep(2 * 2**attempt)
        raise LLMError("all models failed: " + " | ".join(errors[-4:]))


def calls(content: dict) -> list[dict]:
    return [p["functionCall"] for p in content.get("parts", []) if "functionCall" in p]


def text(content: dict) -> str:
    return "".join(p.get("text", "") for p in content.get("parts", [])
                   if not p.get("thought")).strip()
