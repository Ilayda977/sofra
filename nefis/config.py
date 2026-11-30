"""Proje yollari ve gizli anahtar okuma. Anahtar hicbir zaman loglanmaz / yazdirilmaz."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
DATASET = DATA / "dataset"

_ENV_FILES = (".env", ".env.txt", ".env.local")
_KEY_NAMES = ("XAI_API_KEY", "GROK_API_KEY", "GROK_KEY", "XAI_KEY")


def load_xai_key() -> str | None:
    """Once ortam degiskeni, sonra .env / .env.txt. Dosyada 'AD=deger' ya da yalnizca anahtarin kendisi olabilir."""
    for name in _KEY_NAMES:
        v = os.environ.get(name)
        if v and v.strip():
            return v.strip()
    for fname in _ENV_FILES:
        p = ROOT / fname
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8-sig", errors="ignore")
        bare = None
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*[=:]\s*(.+)$", line)
            if m:
                if m.group(1).upper() in _KEY_NAMES or "XAI" in m.group(1).upper() or "GROK" in m.group(1).upper():
                    return m.group(2).strip().strip("'\"")
            elif re.fullmatch(r"xai-[A-Za-z0-9_\-]{20,}", line):
                bare = line
        if bare:
            return bare
    return None
