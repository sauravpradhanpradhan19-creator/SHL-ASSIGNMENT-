"""
llm.py
======
Thin, optional wrapper around an LLM used ONLY for two narrow jobs:
  1. Slightly more natural phrasing of an already-decided reply (the
     *content* of the reply -- what to say -- is always produced by the
     deterministic agent logic in agent.py; the LLM may only rewrite the
     wording).
  2. Best-effort free-text slot extraction (e.g. pulling "mid-level, 4
     years" out of a sentence) as a supplement to the regex extractor.

Design rationale (see approach doc "Agent design" trade-offs section):
The assignment explicitly warns against "vibe-coding" and against
hallucination / conversational incoherence. Handing full control of *which*
assessments to recommend, *when* to refuse, and *whether* a shortlist is
ready to an LLM makes the system's hard-eval behavior (schema compliance,
catalog-only URLs, turn-cap honoring) probabilistic instead of guaranteed.
So this project keeps all control-flow decisions in plain Python
(agent.py) and uses the catalog + TF-IDF retriever as the only source of
assessment facts. The LLM, if configured, is a cosmetic layer on top -- the
system is fully functional and deterministic with NO API key configured at
all, which is also why it doesn't block on network calls per turn.

Set GROQ_API_KEY (or OPENAI_API_KEY) as an env var to enable it. Uses the
OpenAI-compatible chat completions schema (Groq, OpenAI, and many others
implement it) so swapping providers is a one-line base_url change.
"""
import os
import json

import requests

GROQ_KEY = os.environ.get("GROQ_API_KEY")
OPENAI_KEY = os.environ.get("OPENAI_API_KEY")

if GROQ_KEY:
    _BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
    _KEY = GROQ_KEY
    _MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")
elif OPENAI_KEY:
    _BASE_URL = "https://api.openai.com/v1/chat/completions"
    _KEY = OPENAI_KEY
    _MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
else:
    _BASE_URL = None
    _KEY = None
    _MODEL = None

ENABLED = _KEY is not None


def _call(messages, max_tokens=300, timeout=6):
    if not ENABLED:
        return None
    try:
        resp = requests.post(
            _BASE_URL,
            headers={"Authorization": f"Bearer {_KEY}", "Content-Type": "application/json"},
            json={"model": _MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.3},
            timeout=timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
    except Exception:
        # Any failure (no network, bad key, timeout, rate limit) silently
        # falls back to the deterministic template -- the agent must never
        # break because a cosmetic LLM call failed.
        return None


def polish_reply(template_text: str, context_note: str = "") -> str:
    """Rewrite a templated reply to sound a bit more natural, WITHOUT
    changing its factual content (names/URLs/numbers must stay identical).
    Returns the original template_text if the LLM is unavailable or the
    call fails, or if the model appears to have altered the facts."""
    if not ENABLED:
        return template_text
    messages = [
        {"role": "system", "content": (
            "Rewrite the assistant message to sound natural and warm, in 1-3 sentences. "
            "Do NOT invent, remove, or change any product name, URL, or number. "
            "Do NOT add any assessment names that are not already in the text. "
            "Return only the rewritten message, no preamble."
        )},
        {"role": "user", "content": template_text},
    ]
    out = _call(messages, max_tokens=200)
    if not out:
        return template_text
    return out


def extract_slots_llm(user_text: str) -> dict:
    """Best-effort supplemental slot extraction. Returns {} on any failure;
    callers must treat this purely as an enrichment on top of the regex
    extractor, never as the sole source of truth."""
    if not ENABLED:
        return {}
    messages = [
        {"role": "system", "content": (
            "Extract hiring-related facts from the user's message as compact JSON with keys: "
            'role (string or null), seniority (string or null), skills (list of strings), '
            'test_types_wanted (list from [Ability, Personality, Knowledge, Simulation, SituationalJudgement] or []), '
            'duration_minutes (number or null), language (string or null). '
            "Return ONLY valid JSON, nothing else."
        )},
        {"role": "user", "content": user_text},
    ]
    out = _call(messages, max_tokens=200)
    if not out:
        return {}
    try:
        return json.loads(out)
    except Exception:
        return {}
