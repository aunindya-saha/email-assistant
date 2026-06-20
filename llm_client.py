"""
llm_client.py — multi-provider LLM router with rate limiting + a persistent cache.

Routing (by model string):
  * starts with "gemini"  -> Google Gemini REST API   (uses GEMINI_API_KEY)
  * everything else        -> OpenRouter chat API       (uses OPENROUTER_API_KEY)

Rate limiting: a per-provider minimum gap between calls so we stay under each
provider's free-tier limits (Gemini 15 RPM, OpenRouter free ~20 RPM).

Caching: every successful call is cached to .llm_cache.json keyed by a hash of
(model, messages, temperature, max_tokens, response_format). This makes a full
run RESUMABLE — if the OpenRouter free daily cap (50/day) is hit mid-run, just
re-run later and only the uncompleted calls fire again.

Set OPENROUTER_API_KEY and GEMINI_API_KEY (e.g. in a .env file).
"""
from __future__ import annotations
import os, json, time, hashlib
from pathlib import Path
from typing import Optional, Dict

import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional; env vars may be set another way

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Minimum seconds between calls to the same provider (with a little headroom).
_MIN_INTERVAL = {"gemini": 4.2, "openrouter": 6.0}
_last_call: Dict[str, float] = {}

_CACHE_PATH = Path(__file__).parent / ".llm_cache.json"
_cache: Optional[Dict[str, str]] = None


# --------------------------- cache + throttle ----------------------------- #
def _load_cache() -> Dict[str, str]:
    global _cache
    if _cache is None:
        if _CACHE_PATH.exists():
            try:
                _cache = json.loads(_CACHE_PATH.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                _cache = {}
        else:
            _cache = {}
    assert _cache is not None
    return _cache


def _cache_key(model: str, messages: list, temperature: float,
               max_tokens: int, response_format: Optional[dict]) -> str:
    blob = json.dumps({"model": model, "messages": messages,
                       "temperature": temperature, "max_tokens": max_tokens,
                       "response_format": response_format},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_store(key: str, value: str) -> None:
    cache = _load_cache()
    cache[key] = value
    _CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=0),
                           encoding="utf-8")


def _throttle(provider: str) -> None:
    wait = _MIN_INTERVAL.get(provider, 0.0) - (time.time() - _last_call.get(provider, 0.0))
    if wait > 0:
        time.sleep(wait)
    _last_call[provider] = time.time()


def _provider_for(model: str) -> str:
    return "gemini" if model.lower().startswith("gemini") else "openrouter"


# ------------------------------ providers --------------------------------- #
def _call_openrouter(messages: list, model: str, temperature: float,
                     max_tokens: int, response_format: Optional[dict]) -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not set.")
    payload: Dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format:
        payload["response_format"] = response_format
    else:
        # gpt-oss-120b is a reasoning model. Only hint low effort on free-form
        # generation calls. For structured JSON (judge) calls, omit reasoning
        # entirely — it corrupts the json_object output on the free tier.
        payload["reasoning"] = {"effort": "low"}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=90)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"OpenRouter error: {data['error']}")
    return data["choices"][0]["message"].get("content") or ""


def _call_gemini(messages: list, model: str, temperature: float,
                 max_tokens: int, response_format: Optional[dict]) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set.")
    system_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    gen_cfg: Dict = {
        "temperature": temperature,
        "maxOutputTokens": max_tokens,
        # Disable "thinking": emails don't need it, and it would otherwise eat
        # the output-token budget and truncate the email.
        "thinkingConfig": {"thinkingBudget": 0},
    }
    if response_format and response_format.get("type") == "json_object":
        gen_cfg["responseMimeType"] = "application/json"
    body: Dict = {"contents": contents, "generationConfig": gen_cfg}
    if system_txt:
        body["systemInstruction"] = {"parts": [{"text": system_txt}]}
    url = GEMINI_URL.format(model=model) + f"?key={api_key}"
    r = requests.post(url, json=body, timeout=120)
    r.raise_for_status()
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"Gemini error: {data['error']}")
    cands = data.get("candidates", [])
    if not cands:
        return ""
    parts = cands[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if "text" in p)


# ------------------------------- public API ------------------------------- #
def complete(messages: list, model: str, temperature: float = 0.5,
             max_tokens: int = 800, response_format: Optional[dict] = None) -> str:
    """Route to the right provider, with caching + per-provider rate limiting.

    Returns the response text, or "" on failure (so the eval loop never crashes).
    """
    # Offline plumbing test.
    if os.environ.get("LLM_BACKEND") == "dummy":
        if response_format and response_format.get("type") == "json_object":
            return ('{"fact_checks": [], "hallucinations": [], '
                    '"detected_tone": "neutral", "rating": 5, "justification": "dummy"}')
        return "Subject: Dummy Response\n\nHi,\n\nThis is a test of the pipeline.\n\nBest,\n[Your Name]"

    key = _cache_key(model, messages, temperature, max_tokens, response_format)
    cache = _load_cache()
    if key in cache:
        return cache[key]

    provider = _provider_for(model)
    _RETRY_DELAYS = [15, 30]   # seconds to wait before attempt 2 and 3
    out = ""
    last_exc: Optional[Exception] = None
    for attempt in range(len(_RETRY_DELAYS) + 1):
        try:
            _throttle(provider)
            if provider == "gemini":
                out = _call_gemini(messages, model, temperature, max_tokens, response_format)
            else:
                out = _call_openrouter(messages, model, temperature, max_tokens, response_format)
            last_exc = None
            break
        except Exception as e:
            last_exc = e
            if attempt < len(_RETRY_DELAYS):
                wait = _RETRY_DELAYS[attempt]
                print(f"  [{model}] attempt {attempt + 1} failed: {e} — retrying in {wait}s...")
                time.sleep(wait)

    if last_exc is not None:
        print(f"  [{model}] all attempts failed: {last_exc}")
        if response_format and response_format.get("type") == "json_object":
            return '{"error": "api_failure"}'
        return ""

    # Only cache real, non-empty answers so failures retry on the next run.
    # For JSON calls, also validate the response is parseable before caching —
    # otherwise garbage gets permanently stuck and blocks retries.
    if out.strip():
        if response_format and response_format.get("type") == "json_object":
            try:
                json.loads(out)
                _cache_store(key, out)
            except json.JSONDecodeError:
                print(f"  [{model}] response is not valid JSON — not caching, will retry.")
        else:
            _cache_store(key, out)
        return out

    # Empty response — not cached, so the call retries on the next run.
    # For JSON judge calls return a safe full-schema fallback so the eval loop
    # never crashes with an empty-string parse error.
    if response_format and response_format.get("type") == "json_object":
        print(f"  WARNING: {model} returned empty content for a JSON call — using fallback (score=0).")
        return ('{"fact_checks":[],"hallucinations":[],'
                '"detected_tone":"unknown","rating":1,"justification":"empty_response"}')
    return ""
