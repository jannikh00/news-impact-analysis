"""gpt-oss client for the Nautilus (NRP) LLM service - OpenAI-compatible chat API.

Configuration (never hard-coded; read from the environment or from a git-ignored
``sequence_llm_kg/.env`` file, see ``.env.example``):
    NRP_LLM_BASE_URL   e.g. the NRP OpenAI-compatible endpoint (ends in /v1)
    NRP_LLM_API_KEY    personal token
    NRP_LLM_MODEL      the gpt-oss model name as listed by the endpoint

Generation settings are fixed in GENERATION and shared by **every** LLM call in
the project (LLM-only, RAG, GraphRAG, vector-RAG QA), so the comparisons use
identical settings. They are written into every result file.

Robustness
- Every response is cached on disk (cache/llm/<sha256>.json), keyed by the
  model, the generation settings and the exact messages. Re-running a script
  never re-spends calls; changing a prompt creates new keys.
- Transient errors (rate limits, timeouts, 5xx) are retried with exponential
  backoff; the number of retries is recorded.
- ``chat_json`` parses the first JSON object in the reply; the caller validates it.
"""

import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

from common.config import PKG_DIR, CACHE_DIR

GENERATION = {
    "temperature": 0.0,        # deterministic as far as the server allows; classification, not creativity
    "top_p": 1.0,
    "max_tokens": 2048,        # gpt-oss spends part of the budget on its reasoning channel
    "reasoning_effort": "low",  # gpt-oss reasoning level; same for all experiments
}
LLM_CACHE = CACHE_DIR / "llm"
MAX_RETRIES = 6
_lock = threading.Lock()
_stats = {"api_calls": 0, "cache_hits": 0, "retries": 0, "errors": 0}


class LLMConfigError(RuntimeError):
    pass


def _load_env():
    env_file = PKG_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def settings():
    """Endpoint and model (never the key) - safe to print and to store with results."""
    _load_env()
    missing = [k for k in ("NRP_LLM_BASE_URL", "NRP_LLM_API_KEY", "NRP_LLM_MODEL") if not os.environ.get(k)]
    if missing:
        raise LLMConfigError(
            f"Missing {', '.join(missing)}. Put them in sequence_llm_kg/.env (see .env.example) or export them. "
            "The gpt-oss endpoint and key are not guessed.")
    return {"base_url": os.environ["NRP_LLM_BASE_URL"], "model": os.environ["NRP_LLM_MODEL"], **GENERATION}


_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        settings()
        _client = OpenAI(base_url=os.environ["NRP_LLM_BASE_URL"], api_key=os.environ["NRP_LLM_API_KEY"],
                         timeout=180, max_retries=0)
    return _client


def _key(messages):
    s = settings()
    payload = json.dumps({"model": s["model"], "gen": GENERATION, "messages": messages}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def chat(messages, use_cache=True):
    """One chat completion. Returns dict(content, reasoning, usage, cached, retries, finish_reason)."""
    key = _key(messages)
    path = LLM_CACHE / key[:2] / f"{key}.json"
    if use_cache and path.exists():
        with _lock:
            _stats["cache_hits"] += 1
        return {**json.loads(path.read_text()), "cached": True}

    client, s = _get_client(), settings()
    extra = {"reasoning_effort": GENERATION["reasoning_effort"]}
    delay, retries = 2.0, 0
    while True:
        try:
            r = client.chat.completions.create(model=s["model"], messages=messages,
                                               temperature=GENERATION["temperature"], top_p=GENERATION["top_p"],
                                               max_tokens=GENERATION["max_tokens"], extra_body=extra)
            break
        except Exception as e:  # rate limit, timeout, 5xx, connection reset ...
            status = getattr(e, "status_code", None)
            if status in (400, 401, 403, 404) or retries >= MAX_RETRIES:
                with _lock:
                    _stats["errors"] += 1
                raise
            retries += 1
            with _lock:
                _stats["retries"] += 1
            time.sleep(delay + random.random())
            delay = min(delay * 2, 60)
    msg = r.choices[0].message
    out = {"content": msg.content or "",
           "reasoning": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "",
           "finish_reason": r.choices[0].finish_reason,
           "usage": r.usage.model_dump() if r.usage else {}, "retries": retries,
           "model": r.model, "created": int(time.time())}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    with _lock:
        _stats["api_calls"] += 1
    return {**out, "cached": False}


def extract_json(text):
    """First balanced {...} object in ``text`` (tolerates code fences and prose around it), or None."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def stats():
    return dict(_stats)


def smoke_test():
    """One tiny call to confirm the endpoint, key and model work (cached afterwards)."""
    s = settings()
    r = chat([{"role": "user", "content": 'Reply with the JSON object {"ok": true} and nothing else.'}])
    return s, r


if __name__ == "__main__":
    s, r = smoke_test()
    print({k: v for k, v in s.items()})
    print("reply:", r["content"][:200], "| finish:", r["finish_reason"], "| usage:", r["usage"], "| cached:", r["cached"])
