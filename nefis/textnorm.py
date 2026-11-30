"""Turkce metin normalizasyonu: kucuk harf, ascii'ye indirgeme, baslik/yemek adi eslestirme yardimcilari."""
from __future__ import annotations

import re
import unicodedata

_TR_FOLD = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiucgiosuaiu")


def tr_lower(s: str) -> str:
    """Turkce kurallariyla kucuk harf (İ->i, I->ı)."""
    return unicodedata.normalize("NFC", str(s)).replace("İ", "i").replace("I", "ı").lower()


def fold(s: str) -> str:
    """Kucuk harf + Turkce karakterleri ascii yap + harf/rakam disini bosluga cevir."""
    s = tr_lower(s).translate(_TR_FOLD)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


_SOFT = {"k": "g", "p": "b", "t": "d"}


def phrase_variants(phrase: str) -> list[str]:
    """Ek alinca yumusayan son harf icin varyant uretir: 'karniyarik' -> ['karniyarik', 'karniyarig'] (karnıyarığı)."""
    out = [phrase]
    if phrase and phrase[-1] in _SOFT and len(phrase) > 3:
        out.append(phrase[:-1] + _SOFT[phrase[-1]])
    return out


def phrase_regex(phrases: list[str]) -> re.Pattern:
    """Sozcuk basinda baslayan, sonuna ek alabilen ifade deseni (fold edilmis metin uzerinde calisir)."""
    alts: list[str] = []
    for p in phrases:
        for v in phrase_variants(fold(p)):
            if v and v not in alts:
                alts.append(v)
    alts.sort(key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a in alts) + ")")
