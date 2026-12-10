"""Her yemek icin FIZIKSEL servis bilgisi: tabaktaki bicimi, ortalama yuksekligi, yigin yogunlugu, adet agirligi, porsiyon araligi.

Fotograftan gram tahmininde (nefis/portion.py) kullanilir: maskeden olculen alan (cm2) x yukseklik x yogunluk = gram.
Bu degerler Grok'un genel bilgisinden gelir (tek seferlik, onbellekli); olcum degildir. Tutarlilik denetimi yapilir:
    porsiyon_tipik ~ yogunluk x yukseklik x taban_cm2
tutmuyorsa satir "tutarsiz" diye isaretlenir ve nefis/portion.py o yemekte grup varsayimina doner.

Cikti: data/processed/calories/dish_physics.json
Kullanim: python scripts/calories/06_dish_physics.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis.config import PROCESSED  # noqa: E402
from nefis.dishes import COOK_GROUPS, DISHES  # noqa: E402
from nefis.grok import MODEL_SMART, chat_json, usage_summary  # noqa: E402
from nefis.portion import FORMS, GROUP_PHYSICS  # noqa: E402

OUT = PROCESSED / "calories"

SYSTEM = """Türkiye'de bir kalori uygulaması için yemeklerin FİZİKSEL servis bilgilerini çıkarıyorsun. Bu bilgiler, fotoğraftaki
yemeğin kapladığı alandan (cm²) gramını hesaplamak için kullanılacak. Her girdi için aşağıdaki alanları doldur. Gerçekçi ol;
ev ve lokanta servisini birlikte düşün. Girdideki "porsiyonlar" bizim tablomuzdaki porsiyon tanımlarıdır, onlarla çelişme.

- "bicim": yemeğin tabaktaki fiziksel biçimi, şunlardan biri:
    "yayvan"   = ince/düz serilmiş tek parça ya da dilim (lahmacun, pide, pizza dilimi, omlet, gözleme, dilim ekmek, biftek)
    "yigin"    = kaşıkla/maşayla tabağa yığılmış, şekli serbest (pilav, makarna, salata, sulu yemek, püre, kısır, patates kızartması, mantı)
    "sivi"     = kase ya da çukur tabakta sıvı/akışkan (çorba, cacık, sütlaç, yoğurt, humus)
    "adetli"   = tek tek sayılabilen parçalar (köfte, sarma, dolma, baklava dilimi, kurabiye, lokum, zeytin, karides)
    "bardakta" = bardak/fincan/kutu içinde içecek (çay, ayran, kola, Türk kahvesi)
    "butun"    = bütün meyve/sebze ya da elde yenen tek parça kalın yiyecek (elma, haşlanmış yumurta, hamburger, simit, dürüm)
- "yukseklik_cm": tipik porsiyon servis edildiğinde yiyeceğin KAPLADIĞI ALAN ÜZERİNDEKİ ORTALAMA yüksekliği/kalınlığı (cm).
    Tepe yüksekliği değil ortalama: 4 cm tepeli bir pilav yığınının ortalaması ~2,2 cm'dir. Sıvılarda kasedeki ortalama derinlik.
    "bardakta" için bardaktaki sıvı yüksekliği. "butun"/"adetli" için tek parçanın kalınlığı (masaya dik ölçü).
- "yogunluk": servis edildiği haliyle YIĞIN yoğunluğu, g/cm³ (aradaki hava boşlukları dahil). Örnek: çorba ~1,02; pişmiş pirinç
    pilavı ~0,80; haşlanmış makarna yığını ~0,60; yeşil salata ~0,30; patates kızartması yığını ~0,45; ekmek ~0,28; kek ~0,45;
    köfte/et ~1,0; şerbetli tatlı ~1,15.
- "taban_cm2": tipik porsiyonun tabakta/kasede kapladığı alan (yukarıdan bakınca, cm²). Örnek: 26 cm tabakta bir porsiyon pilav
    ~110 cm²; 25 cm çapında bir lahmacun ~490 cm²; 12 cm çapında kase yüzeyi ~113 cm². "adetli" yemeklerde tipik porsiyondaki
    TÜM parçaların toplam alanı. "bardakta" için bardağın ağız alanı.
- "birim_g": sayılabilir yiyecekte TEK parçanın ağırlığı (g); sayılamıyorsa 0. Girdideki porsiyon tanımında adet varsa ona uy.
- "birim_ad": o parçanın adı ("adet", "dilim", "tane", "top"...); yoksa "".
- "porsiyon_dusuk_g" / "porsiyon_tipik_g" / "porsiyon_yuksek_g": bir kişinin bir oturuşta yediği miktarın küçük / tipik / büyük
    değerleri (yaklaşık 10., 50., 90. yüzdelik). Yan yemek olarak yenen şeylerde (salata, turşu, cacık, ekmek) yan porsiyonu ver.
- "kap": tipik servis kabı: "duz_tabak", "cukur_tabak", "kase", "bardak", "fincan", "tepsi", "elde".

TUTARLILIK: porsiyon_tipik_g ≈ yogunluk × yukseklik_cm × taban_cm2 olmalı (en çok ±%20 fark). "bardakta" için de aynı kural geçerli
(çay bardağı: ağız alanı ~20 cm², sıvı yüksekliği ~5 cm, ~100 g). Her girdi için "i" numarasını aynen geri ver."""

SCHEMA = {
    "type": "object",
    "properties": {"sonuc": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "i": {"type": "integer"}, "bicim": {"type": "string", "enum": list(FORMS)},
            "yukseklik_cm": {"type": "number"}, "yogunluk": {"type": "number"}, "taban_cm2": {"type": "number"},
            "birim_g": {"type": "number"}, "birim_ad": {"type": "string"},
            "porsiyon_dusuk_g": {"type": "number"}, "porsiyon_tipik_g": {"type": "number"}, "porsiyon_yuksek_g": {"type": "number"},
            "kap": {"type": "string", "enum": ["duz_tabak", "cukur_tabak", "kase", "bardak", "fincan", "tepsi", "elde"]},
        },
        "required": ["i", "bicim", "yukseklik_cm", "yogunluk", "taban_cm2", "birim_g", "birim_ad", "porsiyon_dusuk_g",
                     "porsiyon_tipik_g", "porsiyon_yuksek_g", "kap"],
        "additionalProperties": False}}},
    "required": ["sonuc"], "additionalProperties": False,
}


def main() -> None:
    from concurrent.futures import ThreadPoolExecutor

    cat = {}
    p = PROCESSED / "calories" / "dish_calories.json"
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = raw if isinstance(raw, list) else raw.get("yemekler", list(raw.values()))
        cat = {o["key"]: o for o in rows if isinstance(o, dict) and "key" in o}
    keys = list(DISHES)
    batches = [keys[s:s + 28] for s in range(0, len(keys), 28)]

    def run(batch):
        user = {"girdiler": [{"i": i, "ad": DISHES[k].ad, "tur": COOK_GROUPS[DISHES[k].grup]["ad"],
                              "porsiyonlar": [f'{q["etiket"]} = {q["gram"]} g' for q in (cat.get(k, {}).get("porsiyonlar") or [])]}
                             for i, k in enumerate(batch)]}
        data = chat_json(SYSTEM, user, SCHEMA, model=MODEL_SMART, tag="yemek-fizik", timeout=900)
        return {batch[o["i"]]: o for o in data.get("sonuc", []) if isinstance(o.get("i"), int) and 0 <= o["i"] < len(batch)}

    out: dict[str, dict] = {}
    with ThreadPoolExecutor(6) as ex:
        for n, res in enumerate(ex.map(run, batches), 1):
            out.update(res)
            print(f"  parti {n}/{len(batches)}", flush=True)
    missing = [k for k in keys if k not in out]
    if missing:
        out.update(run(missing))

    res, bad = {}, []
    for k in keys:
        o = out.get(k)
        if not o:
            bad.append((k, "yanit yok"))
            continue
        h, rho, a, pt = float(o["yukseklik_cm"]), float(o["yogunluk"]), float(o["taban_cm2"]), float(o["porsiyon_tipik_g"])
        ok = h > 0 and 0.05 <= rho <= 1.6 and a > 0 and pt > 0
        implied = rho * h * a if ok else 0.0
        ratio = implied / pt if ok else 0.0
        tutarli = ok and 0.7 <= ratio <= 1.43 and float(o["porsiyon_dusuk_g"]) <= pt <= float(o["porsiyon_yuksek_g"])
        if not tutarli:
            bad.append((k, f"oran {ratio:.2f}" if ok else "aralik disi"))
        g = GROUP_PHYSICS[DISHES[k].grup]
        res[k] = {"key": k, "bicim": o["bicim"], "yukseklik_cm": round(h, 2), "yogunluk": round(rho, 2), "taban_cm2": round(a, 1),
                  "birim_g": round(float(o["birim_g"]), 1), "birim_ad": o["birim_ad"].strip(),
                  "porsiyon_dusuk_g": round(float(o["porsiyon_dusuk_g"])), "porsiyon_tipik_g": round(pt),
                  "porsiyon_yuksek_g": round(float(o["porsiyon_yuksek_g"])), "kap": o["kap"],
                  "tutarli": bool(tutarli), "oran": round(ratio, 2), "grup_bicim": g["bicim"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dish_physics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(f"{len(res)} yemek yazildi; tutarsiz/eksik: {len(bad)}")
    for k, why in bad:
        print("   ", k, why)
    forms = {}
    for o in res.values():
        forms[o["bicim"]] = forms.get(o["bicim"], 0) + 1
    print("bicim dagilimi:", forms)
    u = usage_summary().get("yemek-fizik", {})
    print("Grok kullanimi (yemek-fizik):", {k: u.get(k) for k in ("calls", "cached", "usd_reported", "usd_estimated")})


if __name__ == "__main__":
    main()
