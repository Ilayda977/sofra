"""Ayristirilmis malzeme satirlarini grama cevirme kurallari ve kuyruk adlarini kanonik malzemeye baglama.

Sabitler tek yerde durur; hem toplu hesap (scripts/calories/04_compute_recipes.py) hem arayuz kullanir.
"""
from __future__ import annotations

from .textnorm import fold

# Hacim olculerinin su bardagina (200 ml) ve yemek kasigina orani
CUP_RATIO = {"su_bardagi": 1.0, "cay_bardagi": 0.5, "kahve_fincani": 0.35, "kepce": 0.6, "kase": 1.25}
SPOON_RATIO = {"yemek_kasigi": 1.0, "tatli_kasigi": 0.5, "cay_kasigi": 0.25}
SIZE_FACTOR = {"buyuk": 1.3, "orta": 1.0, "kucuk": 0.7}
HEAP_FACTOR_SPOON = {"tepeleme": 1.5, "silme": 0.75}
HEAP_FACTOR_CUP = {"tepeleme": 1.12, "silme": 1.0}
# Malzemeden bagimsiz sabit olculer (gram)
FIXED_UNIT_G = {"kibrit_kutusu": 30.0, "ceviz_buyuklugu": 20.0, "damla": 0.05, "top": 60.0, "cubuk": 3.0}
# Birim agirligi tabloda yoksa (0) sirayla denenecek alanlar / son care sabit gram
UNIT_FIELD = {"adet": "g_adet", "paket": "g_paket", "demet": "g_demet", "dis": "g_dis", "dilim": "g_dilim", "dal": "g_dal",
              "yaprak": "g_yaprak", "bas": "g_bas", "avuc": "g_avuc", "tutam": "g_tutam", "kase": "g_kase", "kutu": "g_kutu",
              "sise": "g_sise", "parca": "g_parca"}
UNIT_FALLBACK_FIELDS = {"adet": ["g_paket", "g_bas"], "bas": ["g_adet"], "dis": ["g_adet"], "parca": ["g_adet", "g_dilim"],
                        "kutu": ["g_paket"], "paket": ["g_kutu"], "dilim": [], "sise": ["g_kutu"]}
UNIT_FALLBACK_G = {"demet": 50.0, "dal": 3.0, "yaprak": 2.0, "tutam": 1.0, "dilim": 20.0, "sise": 200.0, "kutu": 200.0}
AVUC_CUP_RATIO = 0.2            # 1 avuc ~ su bardaginin beste biri
# Kizartma yagi: yemege gecen yag, diger malzemelerin agirliginin bu orani kadar varsayilir
FRY_ABSORB = 0.08
FRY_MIN_G, FRY_MAX_G = 10.0, 150.0
GREASE_G = 5.0                  # "yağlamak için" tereyagi / yag
COAT_G = 40.0                   # "bulamak için" un / galeta
# Model tablosundaki degerlerin elle duzeltildigi yerler (gerekcesiyle)
MANUAL_OVERRIDES = {
    # tariflerde "2 adet sarımsak" bir bas degil, dis anlaminda kullanilir (bas icin "1 baş sarımsak" yazilir)
    "sarımsak": {"g_adet": 5.0},
}


class TailMatcher:
    """LLM eslemesine girmemis seyrek adlari, icerdikleri bilinen malzemeye baglar.

    "az tuzlu taze beyaz peynir" -> "beyaz peynir" (cok sozcuklu eslesme her yerde; tek sozcuklu eslesme yalnizca sonda).
    """

    def __init__(self, known: dict[str, str]):
        # known: ad -> kanonik (bos kanonikler haric). Anahtar fold edilmis sozcuk dizisi.
        self.by_tokens: dict[tuple[str, ...], str] = {}
        for name, canon in known.items():
            if not canon:
                continue
            toks = tuple(fold(name).split())
            if toks and toks not in self.by_tokens:
                self.by_tokens[toks] = canon
        for canon in set(known.values()):
            if canon:
                self.by_tokens.setdefault(tuple(fold(canon).split()), canon)
        self.max_len = min(4, max((len(k) for k in self.by_tokens), default=1))

    def match(self, name: str) -> str:
        toks = fold(name).split()
        n = len(toks)
        if n == 0:
            return ""
        for size in range(min(self.max_len, n), 1, -1):          # cok sozcuklu: sagdan sola
            for start in range(n - size, -1, -1):
                hit = self.by_tokens.get(tuple(toks[start:start + size]))
                if hit:
                    return hit
        hit = self.by_tokens.get((toks[-1],))                     # tek sozcuk: yalnizca bas sozcuk (sondaki)
        if hit:
            return hit
        if n >= 2:                                                # "soğanı", "peyniri" gibi iyelik eki: sondan 1-2 harf at
            last = toks[-1]
            for cut in (1, 2):
                if len(last) - cut >= 3:
                    hit = self.by_tokens.get((last[:-cut],))
                    if hit:
                        return hit
        return ""
