"""xAI (Grok) API istemcisi: JSON semali sohbet cagrisi, yeniden deneme, disk onbellegi, kullanim kaydi.

Anahtar .env / .env.txt dosyasindan okunur (bkz. nefis.config.load_xai_key) ve hicbir yere yazdirilmaz.
Onbellek: ayni (model, sistem, kullanici, sema) cagrisi ikinci kez ucret odemeden diskten doner.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path

import httpx

from .config import PROCESSED, load_xai_key

API_URL = "https://api.x.ai/v1/chat/completions"
CACHE_DIR = PROCESSED / "llm_cache"
USAGE_LOG = PROCESSED / "llm_usage.jsonl"

# Hizli/ucuz toplu is, bilgi gerektiren is, gorsel
MODEL_FAST = "grok-4.20-0309-non-reasoning"
MODEL_SMART = "grok-4.7"
MODEL_VISION = "grok-4.7"

# USD / 1M token (xAI /v1/language-models, 30 Kasim 2026). cost_in_usd_ticks donmezse tahmin icin.
PRICES = {
    "grok-4.20-0309-non-reasoning": (1.25, 2.50), "grok-4.20-0309-reasoning": (1.25, 2.50), "grok-4.3": (1.25, 2.50),
    "grok-4.5": (2.0, 6.0), "grok-4.6": (2.0, 6.0), "grok-4.7": (2.0, 6.0),
}
_lock = threading.Lock()


class GrokError(RuntimeError):
    pass


def _cache_path(key: str) -> Path:
    return CACHE_DIR / key[:2] / f"{key}.json"


def _log_usage(tag: str, model: str, usage: dict, seconds: float, cached: bool) -> None:
    pin, pout = PRICES.get(model, (2.0, 6.0))
    ticks = usage.get("cost_in_usd_ticks") or 0
    est = (usage.get("prompt_tokens", 0) * pin + (usage.get("completion_tokens", 0)
           + (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)) * pout) / 1e6
    rec = {"t": round(time.time()), "tag": tag, "model": model, "cached": cached, "sec": round(seconds, 1),
           "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
           "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
           "usd_reported": round(ticks / 1e10, 6), "usd_estimated": round(est, 6)}
    with _lock:
        USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(USAGE_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


def chat_json(system: str, user, schema: dict, *, model: str = MODEL_FAST, tag: str = "", temperature: float = 0.0,
              max_retries: int = 5, timeout: float = 300.0, use_cache: bool = True, images: list[bytes] | None = None,
              image_mime: str = "image/jpeg") -> dict:
    """JSON semasina uyan bir cevap dondurur. `user` str ya da JSON'a cevrilebilir nesne olabilir."""
    key = load_xai_key()
    if not key:
        raise GrokError("xAI anahtari bulunamadi (.env.txt icine anahtari ya da XAI_API_KEY=... satirini koyun)")
    user_text = user if isinstance(user, str) else json.dumps(user, ensure_ascii=False)
    h = hashlib.sha256()
    for part in (model, system, user_text, json.dumps(schema, sort_keys=True), str(temperature)):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    for img in images or []:
        h.update(hashlib.sha256(img).digest())
    ckey = h.hexdigest()
    cpath = _cache_path(ckey)
    if use_cache and cpath.exists():
        try:
            data = json.loads(cpath.read_text(encoding="utf-8"))
            _log_usage(tag, model, {}, 0.0, cached=True)
            return data
        except Exception:
            pass

    if images:
        content = [{"type": "image_url", "image_url": {"url": f"data:{image_mime};base64," + base64.b64encode(img).decode("ascii"),
                                                       "detail": "high"}} for img in images]
        content.append({"type": "text", "text": user_text})
    else:
        content = user_text
    body = {
        "model": model, "temperature": temperature,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "cevap", "schema": schema, "strict": True}},
    }
    last = ""
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            r = httpx.post(API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=timeout)
            if r.status_code == 200:
                d = r.json()
                text = d["choices"][0]["message"]["content"]
                data = json.loads(text)
                _log_usage(tag, model, d.get("usage") or {}, time.time() - t0, cached=False)
                if use_cache:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
                return data
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (400, 401, 403, 404, 422):
                break                                  # tekrar denemek ise yaramaz
        except (httpx.HTTPError, json.JSONDecodeError, KeyError) as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(min(60, 2 ** attempt * 3))
    raise GrokError(f"Grok cagrisi basarisiz ({tag}): {last}")


def usage_summary() -> dict:
    """Kullanim kaydinin ozeti: etikete gore cagri, token ve dolar."""
    out: dict[str, dict] = {}
    if not USAGE_LOG.exists():
        return out
    with open(USAGE_LOG, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            o = out.setdefault(r.get("tag") or "-", {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                    "reasoning_tokens": 0, "usd_reported": 0.0, "usd_estimated": 0.0})
            if r.get("cached"):
                o["cached"] += 1
                continue
            o["calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "usd_reported", "usd_estimated"):
                o[k] += r.get(k, 0)
    return out
