"""Fotograftan gram tahmini (karma yontem).

Tek bir fotograftan gram bulmak eksik tanimli bir problemdir: goruntude olcek ve derinlik yoktur. Bu yuzden tek bir kaynaga
guvenmek yerine birbirinden farkli hata yapan dort kaynak birlestirilir:

  grok   : gorsel dil modelinin dogrudan gram tahmini (butunsel, ama yayinlarda tek basina %35-60 hata)
  alan   : YEREL olcum. Maskenin alani, tabagin kenarindan bulunan olcekle cm2'ye cevrilir; yemegin bicimine gore
           (yayvan / yigin / sivi / butun) yukseklik ve yigin yogunluguyla grama donusturulur.
  adet   : sayilabilir yemeklerde parca sayisi x tek parcanin agirligi
  onsel  : o yemegin tipik porsiyonu (fotograftan bagimsiz; olcum zayifsa tahmini makul aralikta tutar)

Birlestirme: logaritmik uzayda, her kaynagin hatasinin (sigma) tersinin karesiyle agirlikli ortalama. Sonuc tek sayi degil,
aralikla verilir. Hata paylari (SIGMA) ve alan hesabinin duzeltme carpanlari (KALIB), grami tartiyla olculmus 193 tabakla
(Nutrition5k ve NutritionVerse-Real) OLCULDU; bkz. scripts/portion/eval_gt.py ve fit_calibration.py. O setlerde Turk yemegi
yok; Turk yemeklerindeki dogruluk ayrica olculmedi.

Bu dosyadaki hesap fonksiyonlari saf sayisaldir (goruntu gerektirmez), boylece kullanici arayuzde tabak capini ya da yemegi
degistirince ayni olcumlerle yeniden hesaplanabilir. Goruntuye dokunan tek fonksiyon fit_containers'tir.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache

from .config import PROCESSED
from .dishes import DISHES

FORMS = ("yayvan", "yigin", "sivi", "adetli", "bardakta", "butun")

# Pisirme grubu -> varsayilan bicim, ortalama yukseklik (cm), yigin yogunlugu (g/cm3), tipik porsiyon (g).
# Yemege ozel deger yoksa (scripts/calories/06_dish_physics.py ciktisi) bunlar kullanilir.
GROUP_PHYSICS: dict[str, dict] = {
    "corba":           {"bicim": "sivi",    "h": 2.3, "rho": 1.02, "porsiyon": 250},
    "sulu_yemek":      {"bicim": "yigin",   "h": 2.2, "rho": 1.00, "porsiyon": 250},
    "sote":            {"bicim": "yigin",   "h": 2.2, "rho": 0.90, "porsiyon": 200},
    "firin_sebze":     {"bicim": "yigin",   "h": 2.5, "rho": 0.90, "porsiyon": 250},
    "izgara_kizartma": {"bicim": "adetli",  "h": 1.8, "rho": 1.00, "porsiyon": 150},
    "derin_kizartma":  {"bicim": "yigin",   "h": 2.5, "rho": 0.50, "porsiyon": 150},
    "dolma_sarma":     {"bicim": "adetli",  "h": 2.5, "rho": 1.00, "porsiyon": 200},
    "pilav":           {"bicim": "yigin",   "h": 2.4, "rho": 0.80, "porsiyon": 180},
    "makarna":         {"bicim": "yigin",   "h": 2.8, "rho": 0.65, "porsiyon": 220},
    "hamur_firin":     {"bicim": "yayvan",  "h": 1.2, "rho": 0.60, "porsiyon": 150},
    "tatli_serbetli":  {"bicim": "adetli",  "h": 2.5, "rho": 1.10, "porsiyon": 120},
    "tatli_sutlu":     {"bicim": "sivi",    "h": 3.0, "rho": 1.05, "porsiyon": 180},
    "kek_pasta":       {"bicim": "butun",   "h": 5.0, "rho": 0.50, "porsiyon": 100},
    "kurabiye":        {"bicim": "adetli",  "h": 1.2, "rho": 0.60, "porsiyon": 40},
    "salata_meze":     {"bicim": "yigin",   "h": 2.5, "rho": 0.45, "porsiyon": 120},
    "kahvaltilik":     {"bicim": "yayvan",  "h": 1.5, "rho": 0.90, "porsiyon": 120},
    "icecek":          {"bicim": "bardakta", "h": 8.0, "rho": 1.00, "porsiyon": 200},
    "ham":             {"bicim": "butun",   "h": 5.0, "rho": 0.95, "porsiyon": 150},
}

# Egik bakista gorunen alan, tabak duzlemindeki gercek alandan (kisa eksen / uzun eksen) orani kadar kuculur. Duz yemeklerde
# duzeltme tamdir; yuksekligi olan yemekte yan yuzey de gorundugu icin kismidir; kure gibi butun yiyeceklerde hic yoktur.
# (Yigin icin 0.4: yaricapinin ucte biri ile ucte ikisi arasi yukseklikte bir tepenin 50 derecelik bakistaki izdusumunden.)
TILT_EXP = {"yayvan": 1.0, "sivi": 1.0, "yigin": 0.4, "adetli": 0.4, "butun": 0.0, "bardakta": 0.0}
# Sivi: kaptaki ortalama derinlik / sivi yuzeyinin capi. Yayvan corba kasesinde ~0.20, kulplu derin kasede ~0.35; kabin
# derinligi tepeden gorulemedigi icin ortada bir deger alinir ve belirsizligi yuksek tutulur.
LIQUID_DEPTH = {"kase": 0.20, "cukur_tabak": 0.11}
# Yiginin ortalama yuksekligi alanla degismez sayilir (us = 0). Buyuk porsiyonda yukseklik artar ama ayni miktar tabaga
# yayilinca azalir; hangisinin baskin oldugu tartili veriyle olculene kadar en sade varsayim bu.
YIGIN_EXP = 0.0
INNER_RIM = 0.90            # maskeden gelen elips Grok'un kap kutusunun bu oranindan kucukse ic cukura oturmus sayilir
VIEW_TILT = {"tepeden": 0.95, "egik": 0.70, "yandan": 0.45}   # kabin seklinden egim okunamadiginda bakisa gore varsayim
BUTUN_K = 2.0 / 3.0         # kure/elipsoit: ortalama yukseklik = 2/3 x kalinlik (Grok fotograf icin kalinlik verir, tablo ortalama tutar)
GROK_H_WEIGHT = 0.4         # yukseklikte Grok'un o fotografa ozel tahmininin agirligi (kalan: yemegin tipik yuksekligi)

DEFAULT_CAP = {"duz_tabak": 26.0, "cukur_tabak": 22.0, "kase": 14.0, "tava": 26.0, "tepsi": 35.0, "bardak": 7.0, "fincan": 7.0}
CAP_RANGE = {"duz_tabak": (14.0, 38.0), "cukur_tabak": (15.0, 32.0), "kase": (7.0, 30.0), "tava": (12.0, 45.0), "tepsi": (18.0, 80.0),
             "bardak": (4.0, 12.0), "fincan": (4.0, 12.0)}
ROUND_KINDS = ("duz_tabak", "cukur_tabak", "kase", "tava")
SCALE_KINDS = ROUND_KINDS + ("tepsi",)      # olcek alinabilen kaplar; bardak/fincan yandan gorunur, agiz capi kutudan okunamaz

# Log-olcekte standart hatalar (0.5 ~ tipik %40 mutlak hata). 1 Aralik 2026'da tartili veriyle OLCULDU (258 oge, iki set):
#   Grok'un dogrudan tahmini 0,54 | duzeltilmis alan hesabi 0,53 | adet x birim 0,49 | tipik porsiyon 1,06
# Tabak toplaminda: Grok 0,45, alan 0,48, ikisinin birlesimi 0,38-0,39; ogrenilen birlesim agirligi alan icin 0,43.
# Yani Grok ile alan hesabi yaklasik esit guvenilir; tipik porsiyon bu veride cok zayif (porsiyonlar tipik degil), agirligi dusuk.
# Alan hesabinin hatasi bilesenlerine ayrilir ki zayif kosullarda (kesik tabak, ust uste yemek) kendiliginden buyusun.
SIGMA = {
    "grok": 0.50, "adet": 0.50, "onsel_min": 1.0,
    "maske": 0.12, "maske_zayif": 0.25, "yukseklik": 0.40, "yukseklik_sivi": 0.40, "yogunluk": 0.12,
    "ust_uste": 0.30,           # kutusu baska yemeklerle ortusen oge: altta kalan kisim gorunmez
    "olcek_kullanici": 0.04, "olcek_grok": 0.10, "olcek_kutu": 0.16, "olcek_kesik": 0.25, "olcek_sahne": 0.30,
}
# Tartili veriyle OLCULEN sistematik sapmalarin duzeltmesi (scripts/portion/fit_calibration.py ogrenir, buraya elle islenir).
#   grok:  g' = exp(grok_a) * g^grok_b        alan:  alan' = alan_k[bicim] * alan
# KALIB_YOK = duzeltme yok (ham tahminler); kalibrasyon betigi ham degerleri almak icin gecici olarak buna doner.
KALIB_YOK = {"grok_a": 0.0, "grok_b": 1.0, "alan_k": {}}
# 1 Aralik 2026 kalibrasyonu: 193 tartili tabak (Nutrition5k 100 + NutritionVerse-Real 93), Grok grok-4.7, maske SAM 2.1.
#   - Grok'un dogrudan tahmininde ogrenilen duzeltme birim donusume cikti (a = 0,00, b = 1,00): duzeltme yok.
#   - Alan hesabi yiginlari fazla, butun/kalin yiyecekleri eksik tahmin ediyor. Iki set ayri ayri ogrenilince carpanlar
#     celisiyor (yigin: 0,53 ve 1,75; butun: 0,71 ve 1,55) cunku setlerin yemekleri cok farkli (kucuk daginik kafeterya
#     porsiyonlari / iri tek parca yiyecekler). Bu yuzden birlikte ogrenilen degerler (yigin 0,56, adetli 0,89, butun 1,46,
#     yayvan 0,95) aynen degil, 1'e dogru cekilerek alindi. Sivi icin veri yok (1 oge): duzeltme yok.
KALIB = {"grok_a": 0.0, "grok_b": 1.0, "alan_k": {"yigin": 0.75, "adetli": 0.90, "butun": 1.30}}
CORR_INFLATE = 1.25         # kaynaklar tam bagimsiz degil; birlesik belirsizlik bu kadar sisirilir
SIGMA_FLOOR = 0.15
HUBER_K = 1.0               # digerlerinden bu kadar standart hata uzaklasan kaynagin agirligi kirpilir (saglam birlestirme)
OVERLAP_STACK = 0.35        # kutusunun bu oranindan fazlasi baska kutularla ortusen oge "ust uste" sayilir
FILL_SUSPECT = 0.85         # maske, kabinin bu oranindan fazlasini kapliyorsa olcek supheli (yakin cekim / kesik kap)
ADET_ALAN_ORAN = (0.4, 2.5)  # parca basina olculen alan / birimin beklenen alani bu araligin disindaysa adet hesabi atilir


@dataclass
class Physics:
    bicim: str
    h: float                          # ortalama yukseklik, cm
    rho: float                        # yigin yogunlugu, g/cm3
    taban_cm2: float | None           # tipik porsiyonun kapladigi alan
    birim_g: float                    # tek parcanin agirligi (sayilamiyorsa 0)
    birim_ad: str
    porsiyon: tuple[float, float, float] | None   # dusuk, tipik, yuksek (g)
    kaynak: str                       # yemek | grup | genel


@lru_cache(maxsize=1)
def _dish_physics() -> dict:
    p = PROCESSED / "calories" / "dish_physics.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def physics_for(key: str, porsiyonlar: list[dict] | None = None, grok_bicim: str = "", grok_h: float = 0.0, grok_rho: float = 0.0) -> Physics:
    """Yemegin fiziksel bilgisi: once yemege ozel (tutarliysa), yoksa pisirme grubunun varsayimi.

    Katalogda olmayan yiyecekte tablo yoktur: bicim, yukseklik ve yogunluk Grok'un o fotograf icin verdigi degerlerden alinir
    (makul araliga kirpilir); onlar da yoksa genel bir varsayim (2 cm, 0,85 g/cm3) kullanilir.
    """
    d = DISHES.get(key)
    if d is None:
        b = grok_bicim if grok_bicim in FORMS else "yigin"
        h = min(12.0, max(0.3, float(grok_h))) if grok_h and grok_h > 0 else 2.0
        if b == "butun" and grok_h and grok_h > 0:
            h *= BUTUN_K                                # Grok kalinlik verir; tablo ortalama yukseklik tutar
        rho = min(1.4, max(0.1, float(grok_rho))) if grok_rho and grok_rho > 0 else 0.85
        return Physics(b, h, rho, None, 0.0, "", None, "grok" if (grok_h or grok_rho) else "genel")
    g = GROUP_PHYSICS[d.grup]
    first = float((porsiyonlar or [{}])[0].get("gram") or 0)
    o = _dish_physics().get(key)
    if o and o.get("tutarli"):
        return Physics(o["bicim"], float(o["yukseklik_cm"]), float(o["yogunluk"]), float(o["taban_cm2"]), float(o.get("birim_g") or 0),
                       o.get("birim_ad") or "", (float(o["porsiyon_dusuk_g"]), float(o["porsiyon_tipik_g"]), float(o["porsiyon_yuksek_g"])), "yemek")
    typ = first or float(g["porsiyon"])
    por = (typ * 0.6, typ, typ * 1.6)
    if o:                                              # tutarsiz satir: porsiyon araligi ve adet agirligi yine de kullanilabilir
        lo, t, hi = float(o["porsiyon_dusuk_g"]), float(o["porsiyon_tipik_g"]), float(o["porsiyon_yuksek_g"])
        if 0 < lo <= t <= hi:
            por = (lo, t, hi)
        return Physics(g["bicim"], g["h"], g["rho"], None, float(o.get("birim_g") or 0), o.get("birim_ad") or "", por, "grup")
    return Physics(g["bicim"], g["h"], g["rho"], None, 0.0, "", por, "grup")


def _blend_height(h_dish: float, h_grok: float) -> float:
    """Yemegin tipik yuksekligi ile Grok'un o fotografa ozel tahminini (varsa, makul araliga kirpilmis) geometrik ortalar."""
    if not h_grok or h_grok <= 0:
        return h_dish
    hg = min(max(h_grok, 0.4 * h_dish), 2.5 * h_dish)
    return math.exp((1 - GROK_H_WEIGHT) * math.log(h_dish) + GROK_H_WEIGHT * math.log(hg))


def geometric_grams(ph: Physics, area_cm2: float, *, h_grok: float = 0.0, kap_tur: str = "") -> tuple[float, float] | None:
    """Alandan gram. (gram, kullanilan_yukseklik_cm) dondurur; bicim buna elverisli degilse None."""
    if area_cm2 <= 0 or ph.bicim == "bardakta":
        return None
    d_eq = math.sqrt(4 * area_cm2 / math.pi)
    if ph.bicim == "sivi" and kap_tur in LIQUID_DEPTH:
        h = _blend_height(LIQUID_DEPTH[kap_tur] * d_eq, h_grok)
        vol = area_cm2 * h
    elif ph.bicim == "yigin":
        h0 = ph.h
        if ph.taban_cm2:
            h0 *= min(1.5, max(0.7, (area_cm2 / ph.taban_cm2) ** YIGIN_EXP))
        h = _blend_height(h0, h_grok)
        vol = area_cm2 * h
    elif ph.bicim == "butun":
        h = _blend_height(ph.h, h_grok * BUTUN_K)
        vol = area_cm2 * h
    else:                                              # yayvan, adetli, kasesiz sivi
        h = _blend_height(ph.h, h_grok)
        vol = area_cm2 * h
    return vol * ph.rho, h


def area_cm2(area_px: float, px_per_cm: float, tilt: float, bicim: str) -> float:
    """Maske alani (piksel) -> tabak duzleminde cm2. tilt = tabak elipsinin kisa/uzun eksen orani (1 = tam tepeden)."""
    if area_px <= 0 or px_per_cm <= 0:
        return 0.0
    t = min(1.0, max(0.3, tilt or 1.0))
    return area_px / (px_per_cm ** 2 * t ** TILT_EXP.get(bicim, 0.6))


def fuse(estimates: list[dict]) -> dict | None:
    """[{kaynak, gram, sigma}] -> birlesik gram, aralik ve her kaynagin agirligi.

    Log uzayda 1/sigma^2 agirlikli ortalama; digerlerinden cok ayrisan kaynagin agirligi Huber kuraliyla kirpilir
    (yanlis olcek ya da tasan maske tek basina sonucu bozamasin).
    """
    es = [e for e in estimates if e.get("gram") and e["gram"] > 0 and e.get("sigma") and e["sigma"] > 0]
    if not es:
        return None
    logs = [math.log(e["gram"]) for e in es]
    base = [1.0 / e["sigma"] ** 2 for e in es]
    ws = list(base)
    mu = sum(w * x for w, x in zip(ws, logs)) / sum(ws)
    if len(es) >= 3:
        for _ in range(4):
            ws = [w * min(1.0, HUBER_K / max(1e-9, abs(x - mu) / e["sigma"])) for w, x, e in zip(base, logs, es)]
            mu = sum(w * x for w, x in zip(ws, logs)) / sum(ws)
    sw = sum(ws)
    spread = math.sqrt(sum(w * (x - mu) ** 2 for w, x in zip(ws, logs)) / sw)
    sigma = max(SIGMA_FLOOR, math.sqrt(1.0 / sw) * (CORR_INFLATE if len(es) > 1 else 1.0), 0.6 * spread)
    for w, w0, e in zip(ws, base, es):
        e["agirlik"] = round(w / sw, 3)
        e["kirpildi"] = bool(w < 0.999 * w0)
    return {"gram": math.exp(mu), "dusuk": math.exp(mu - sigma), "yuksek": math.exp(mu + sigma), "sigma": round(sigma, 3),
            "ayrisma": round(spread, 3)}


def _tr(text: str) -> str:
    """Ondalik ayirici olarak virgul (Turkce yazim)."""
    return text.replace(".", ",")


def nice(g: float) -> int:
    """Gramlari okunur yuvarla: 100 g ustu 5'e, 30 g ustu 1'e."""
    if g >= 100:
        return int(round(g / 5.0) * 5)
    return int(round(g))


def estimate_item(m: dict, kap: dict | None, porsiyonlar: list[dict] | None = None, scene_scale: dict | None = None) -> dict:
    """Bir ogenin olcumlerinden gram tahmini.

    m (olcum):  key, alan_px, maske_guven, maske_yontem, adet, grok_gram, grok_h, grok_bicim
    kap:        o ogenin kabinin geometrisi {tur, cap_cm, cap_kaynak, uzun_px, egim, kalite} (yoksa None)
    scene_scale: kabi olmayan ogeler icin sahnedeki diger kaplardan turetilen olcek {px_cm, egim}
    """
    ph = physics_for(m.get("key") or "", porsiyonlar, m.get("grok_bicim") or "", float(m.get("grok_h") or 0), float(m.get("grok_rho") or 0))
    ests: list[dict] = []
    out: dict = {"bicim": ph.bicim, "fizik_kaynak": ph.kaynak, "alan_cm2": None, "olcek": None}

    gg = float(m.get("grok_gram") or 0)
    if gg > 0:
        gk = math.exp(KALIB["grok_a"]) * gg ** KALIB["grok_b"]
        duz = abs(gk - gg) >= 0.5
        ests.append({"kaynak": "grok", "gram": gk, "ham": gg, "sigma": SIGMA["grok"],
                     "aciklama": (f"Grok {gg:g} g dedi; tartılı veride ölçülen sapmasına göre düzeltildi" if duz
                                  else "Grok'un fotoğraftan doğrudan tahmini")})

    # --- olcek
    px_cm, tilt, s_scale, olcek = 0.0, 1.0, None, None
    if kap and kap.get("uzun_px") and kap.get("cap_cm") and kap.get("tur") in SCALE_KINDS:
        px_cm = float(kap["uzun_px"]) / float(kap["cap_cm"])
        tilt = float(kap.get("egim") or 1.0)
        if kap.get("kesik"):                           # kap kadraja sigmiyor: uzun eksen gercek capi gostermez
            s_scale = SIGMA["olcek_kesik"]
        elif kap.get("cap_kaynak") == "kullanici":
            s_scale = SIGMA["olcek_kullanici"]
        else:
            s_scale = SIGMA["olcek_grok"] if kap.get("yontem") == "maske" else SIGMA["olcek_kutu"]   # kutu, kutu+maske
        olcek = {"px_cm": round(px_cm, 2), "egim": round(tilt, 3), "kaynak": "kap", "cap_cm": round(float(kap["cap_cm"]), 1),
                 "cap_kaynak": kap.get("cap_kaynak") or "grok", "kap_tur": kap.get("tur"), "kesik": bool(kap.get("kesik"))}
    elif scene_scale and scene_scale.get("px_cm"):
        px_cm, tilt, s_scale = float(scene_scale["px_cm"]), float(scene_scale.get("egim") or 1.0), SIGMA["olcek_sahne"]
        olcek = {"px_cm": round(px_cm, 2), "egim": round(tilt, 3), "kaynak": "sahne"}
    out["olcek"] = olcek

    # --- alan
    apx = float(m.get("alan_px") or 0)
    if px_cm > 0 and apx > 0 and m.get("maske_yontem") not in ("yok", "ortak"):
        a = area_cm2(apx, px_cm, tilt, ph.bicim)
        out["alan_cm2"] = round(a, 1)
        geo = geometric_grams(ph, a, h_grok=float(m.get("grok_h") or 0), kap_tur=(kap or {}).get("tur") or "")
        if geo:
            g, h = geo
            k_alan = float(KALIB["alan_k"].get(ph.bicim, 1.0))
            g *= k_alan
            notes = []
            weak = m.get("maske_yontem") == "kutu" or float(m.get("maske_guven") or 0) < 0.6
            kap_px = float((kap or {}).get("alan_px") or 0)
            if kap_px > 0 and apx > FILL_SUSPECT * kap_px:
                weak = True
                notes.append("yemek kabın neredeyse tamamını kaplıyor; ölçek şüpheli")
            s_mask = SIGMA["maske_zayif"] if weak else SIGMA["maske"]
            s_stack = SIGMA["ust_uste"] if float(m.get("ortusme") or 0) >= OVERLAP_STACK else 0.0
            if s_stack:
                notes.append("başka yemekle üst üste; alttaki kısım görünmüyor")
            if (kap or {}).get("kesik"):
                notes.append("kap kadraja sığmıyor")
            s_h = SIGMA["yukseklik_sivi"] if (ph.bicim == "sivi" and (kap or {}).get("tur") in LIQUID_DEPTH) else SIGMA["yukseklik"]
            exp_a = 1.0 + (YIGIN_EXP if ph.bicim == "yigin" else 0.5 if (ph.bicim == "sivi" and (kap or {}).get("tur") in LIQUID_DEPTH) else 0.0)
            s = math.sqrt((2 * exp_a * s_scale) ** 2 + s_mask ** 2 + s_h ** 2 + SIGMA["yogunluk"] ** 2 + s_stack ** 2)
            ests.append({"kaynak": "alan", "gram": g, "sigma": round(s, 3), "yukseklik_cm": round(h, 2), "yogunluk": ph.rho,
                         "aciklama": _tr(f"{a:.0f} cm² × {h:.1f} cm × {ph.rho:g} g/cm³" + (f" × {k_alan:.2f} (ölçülen düzeltme)" if abs(k_alan - 1) > 0.005 else "")),
                         "uyari": notes})

    # --- adet
    n = float(m.get("adet") or 0)
    if n >= 1 and ph.birim_g > 0:
        s = SIGMA["adet"] + (0.08 if n > 12 else 0.0)
        # Grok'un saydigi parca, tablodaki birimle ayni sey mi? (Kavunu kup kup sayar, tablo dilim agirligi tutar.)
        # Olcek varsa parca basina alan, birimin beklenen alaniyla karsilastirilir; cok farkliysa adet hesabi kullanilmaz.
        ok = True
        if out["alan_cm2"] and ph.h > 0 and ph.rho > 0:
            ratio = (out["alan_cm2"] / n) / (ph.birim_g / (ph.rho * ph.h))
            ok = ADET_ALAN_ORAN[0] <= ratio <= ADET_ALAN_ORAN[1]
        else:
            s += 0.10                                   # olcek yok: birim uyusmasi denetlenemedi
        if ok:
            ests.append({"kaynak": "adet", "gram": n * ph.birim_g, "sigma": s,
                         "aciklama": _tr(f"{n:g} {ph.birim_ad or 'adet'} × {ph.birim_g:g} g")})

    # --- onsel (tipik porsiyon). Icecekte porsiyon = bir bardak; birden cok bardak varsa sayiyla carpilir.
    if ph.porsiyon:
        lo, typ, hi = ph.porsiyon
        k = n if (ph.bicim == "bardakta" and n >= 1 and not ph.birim_g) else 1.0
        s = max(SIGMA["onsel_min"], math.log(max(hi, lo * 1.01) / lo) / 2.56)
        ests.append({"kaynak": "onsel", "gram": typ * k, "sigma": round(s, 3),
                     "aciklama": (f"{k:g} bardak × " if k > 1 else "") + f"küçük–büyük porsiyon: {lo:g}–{hi:g} g"})

    f = fuse(ests)
    out["tahminler"] = [{**e, "gram": nice(e["gram"])} for e in ests]
    if f:
        out.update(gram=nice(f["gram"]), gram_dusuk=nice(f["dusuk"]), gram_yuksek=nice(f["yuksek"]), sigma=f["sigma"], ayrisma=f["ayrisma"])
    else:
        out.update(gram=0, gram_dusuk=0, gram_yuksek=0, sigma=None, ayrisma=None)
    return out


# --------------------------------------------------------------------------- kap geometrisi (goruntu gerektirir)
def _shape_from_mask(mask, border_margin: int = 2) -> dict | None:
    """Kap maskesinin dis cevresine elips VE dikdortgen oturtur; hangisi daha iyi uyuyorsa onu dondurur.

    Donus: {sekil: "elips" | "dortgen", merkez, uzun, kisa (tam eksen / kenar, px), aci, kalite (0-1), kesik, rr (cv2 RotatedRect),
    kose (dortgende 4 kose)}. Kare tabaga elips oturtmak uzun ekseni kosegene yaklastirip olcegi bozar (Nutrition5k'de goruldu).
    """
    import cv2
    import numpy as np

    H, W = mask.shape
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c)[:, 0, :]
    if len(hull) < 3:
        return None
    # kadrajin kenarina dayanan noktalar gercek kap kenari degildir
    ok = (hull[:, 0] > border_margin) & (hull[:, 0] < W - 1 - border_margin) & (hull[:, 1] > border_margin) & (hull[:, 1] < H - 1 - border_margin)
    cut = bool((~ok).any())
    # dislibukey zarfin kenarlari boyunca esit aralikli nokta: fitEllipse kose noktalarina asiri agirlik vermesin
    dense = []
    P = hull.astype(np.float32)
    for k in range(len(P)):
        p0, p1 = P[k], P[(k + 1) % len(P)]
        n = max(1, int(np.linalg.norm(p1 - p0) // 4))
        for t in np.linspace(0, 1, n, endpoint=False):
            q = p0 + (p1 - p0) * t
            if border_margin < q[0] < W - 1 - border_margin and border_margin < q[1] < H - 1 - border_margin:
                dense.append(q)
    pts = np.array(dense, np.float32) if len(dense) >= 8 else P[ok] if ok.sum() >= 5 else P
    hull_mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(hull_mask, hull.astype(np.int32), 1)
    hull_area = float(hull_mask.sum())
    best = None
    try:
        if len(pts) < 5:
            raise cv2.error("elips icin en az 5 nokta gerekir")
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(pts)
        if all(map(math.isfinite, (cx, cy, d1, d2, ang))) and min(d1, d2) >= 4:
            em = np.zeros((H, W), np.uint8)
            cv2.ellipse(em, ((cx, cy), (d1, d2), ang), 1, -1)
            union = float((hull_mask | em).sum())
            q = float((hull_mask & em).sum()) / union if union else 0.0
            best = {"sekil": "elips", "merkez": [float(cx), float(cy)], "uzun": float(max(d1, d2)), "kisa": float(min(d1, d2)), "aci": float(ang),
                    "kalite": q, "rr": [float(cx), float(cy), float(d1), float(d2), float(ang)], "kose": None}
    except cv2.error:
        pass
    (rcx, rcy), (rw, rh), rang = cv2.minAreaRect(hull.astype(np.float32))
    if min(rw, rh) >= 4 and not cut:
        qr = hull_area / (rw * rh)                     # zarf dikdortgenin icindedir: alan orani = ortusme
        if qr >= 0.90 and (best is None or qr > best["kalite"] + 0.03):
            kose = cv2.boxPoints(((rcx, rcy), (rw, rh), rang))
            best = {"sekil": "dortgen", "merkez": [float(rcx), float(rcy)], "uzun": float(max(rw, rh)), "kisa": float(min(rw, rh)),
                    "aci": float(rang), "kalite": float(qr), "rr": [float(rcx), float(rcy), float(rw), float(rh), float(rang)],
                    "kose": [[float(x), float(y)] for x, y in kose]}
    if best is None:
        return None
    best["kesik"] = cut
    if cut:                                            # kap kadraj disina tasiyor: sekil eksik kenardan oturtuldu
        best["kalite"] *= 0.9
    return best


def fit_containers(rgb, kaplar: list[dict], feats=None, user_cap: dict | None = None, backend: str = "dino", view: str = "") -> dict[int, dict]:
    """Grok'un verdigi kap kutularindan kap geometrisi: uzun eksen/kenar (px), egim, cap (cm), kalite.

    Kap, yemeklerle ayni yontemle maskelenir ve maskenin dis cevresine elips ya da dikdortgen oturtulur (hangisi uyuyorsa).
    Uzun eksen (yuvarlak) ya da uzun kenar (kare/dikdortgen) Grok'un cap tahminine karsilik gelir -> piksel/cm.
    Egim (kameranin tabaga bakis acisinin sinusu) yuvarlak kapta kisa/uzun eksen oranidir; dikdortgen kapta okunamaz, o zaman
    sahnedeki yuvarlak kaplarin ortancasi, o da yoksa Grok'un bakis bilgisine gore varsayim kullanilir.
    Sekil oturmazsa Grok kutusuna dusulur (kalite dusuk -> belirsizlik buyur).
    """
    import numpy as np

    from . import segment

    H, W = rgb.shape[:2]
    out: dict[int, dict] = {}
    user_cap = {int(k): float(v) for k, v in (user_cap or {}).items() if v}
    todo = [k for k in kaplar if k.get("box") and k.get("tur") in CAP_RANGE]
    segs = [None] * len(todo)
    seg_idx = [i for i, k in enumerate(todo) if k["tur"] in SCALE_KINDS]
    if seg_idx:
        try:
            res, _ = segment.segment_boxes(rgb, [todo[i]["box"] for i in seg_idx], feats=feats, refine=False, backend=backend)
            for i, sg in zip(seg_idx, res):
                segs[i] = sg
        except Exception:
            pass
    for k, sg in zip(todo, segs):
        no = int(k["no"])
        tur = k["tur"]
        lo, hi = CAP_RANGE[tur]
        cap = float(k.get("cap_cm") or 0)
        kaynak = "grok"
        if not (lo <= cap <= hi):
            cap, kaynak = DEFAULT_CAP[tur], "varsayilan"
        if no in user_cap:
            cap, kaynak = min(max(user_cap[no], 3.0), 120.0), "kullanici"
        x1, y1, x2, y2 = k["box"]
        bw, bh = (x2 - x1) * W, (y2 - y1) * H
        geom = {"no": no, "tur": tur, "cap_cm": round(cap, 1), "cap_kaynak": kaynak, "cap_grok": round(float(k.get("cap_cm") or 0), 1),
                "sekil": "elips", "uzun_px": float(max(bw, bh)), "kisa_px": float(min(bw, bh)), "aci": 0.0 if bw >= bh else 90.0,
                "merkez": [float((x1 + x2) / 2 * W), float((y1 + y2) / 2 * H)], "kalite": 0.5, "yontem": "kutu", "tam": bool(k.get("tam", True)),
                "elips": [float((x1 + x2) / 2 * W), float((y1 + y2) / 2 * H), float(bw), float(bh), 0.0], "kose": None}   # cv2 RotatedRect
        egim = None
        if sg is not None and sg.method in ("dino", "sam") and tur in SCALE_KINDS:
            e = _shape_from_mask(sg.mask)
            if e and e["kalite"] >= 0.8:
                # maskeden gelen sekil Grok kutusundan cok sapmamali (yanlis maske: masanin bir parcasi, komsu tabak...)
                if e["sekil"] == "dortgen":
                    kx = np.array(e["kose"])
                    ratio = float(max(np.ptp(kx[:, 0]), np.ptp(kx[:, 1]))) / max(1.0, max(bw, bh))
                    if 0.75 <= ratio <= 1.25:
                        geom.update(sekil="dortgen", uzun_px=e["uzun"], kisa_px=e["kisa"], aci=e["aci"], merkez=e["merkez"],
                                    kalite=round(e["kalite"], 3), yontem="maske", tam=not e["kesik"], elips=None, kose=e["kose"])
                else:
                    ratio = e["uzun"] / max(1.0, max(bw, bh))
                    if INNER_RIM <= ratio <= 1.25:
                        geom.update(uzun_px=e["uzun"], kisa_px=e["kisa"], aci=e["aci"], merkez=e["merkez"], kalite=round(e["kalite"], 3),
                                    yontem="maske", tam=not e["kesik"], elips=e["rr"])
                        egim = e["kisa"] / max(1.0, e["uzun"])
                    elif 0.6 <= ratio < INNER_RIM:
                        # Maske tabagin desenli/renkli kenarini disarida birakip ic cukura oturmus: dis cap icin Grok'un kutusu,
                        # egim ve merkez icin elips kullanilir (ic ve dis kenar ayni egime sahiptir).
                        k_ = max(bw, bh) / e["uzun"]
                        rr = e["rr"]
                        geom.update(uzun_px=e["uzun"] * k_, kisa_px=e["kisa"] * k_, aci=e["aci"], merkez=e["merkez"], kalite=round(e["kalite"] * 0.8, 3),
                                    yontem="kutu+maske", tam=not e["kesik"], elips=[rr[0], rr[1], rr[2] * k_, rr[3] * k_, rr[4]])
                        egim = e["kisa"] / max(1.0, e["uzun"])
        if geom["yontem"] == "kutu" and tur in ROUND_KINDS:
            egim = geom["kisa_px"] / max(1.0, geom["uzun_px"])      # kutudan kaba egim; asagida iyi oturan kap varsa onunki alinir
        geom["_egim"] = egim
        geom["alan_px"] = round((1.0 if geom["sekil"] == "dortgen" else math.pi / 4) * geom["uzun_px"] * geom["kisa_px"], 1)
        # kap kadraja sigmiyor mu: Grok "tam degil" dediyse ya da kutusu goruntu kenarina dayaniyorsa
        edge = sum([x1 <= 0.012, y1 <= 0.012, x2 >= 0.988, y2 >= 0.988])
        geom["kesik"] = bool((not geom["tam"]) or edge >= 2 or (edge >= 1 and (x2 - x1) * (y2 - y1) > 0.6))
        geom["px_cm"] = round(geom["uzun_px"] / cap, 3)
        out[no] = geom
    # Egim: iyi oturan yuvarlak kaplardan okunur; okunamayanlara (dikdortgen kap, kutuya dusen) ayni sahnedeki iyi kaplarin
    # ortancasi, o da yoksa Grok'un bakis bilgisine gore varsayim verilir.
    good = [g["_egim"] for g in out.values() if g["_egim"] is not None and g["yontem"] in ("maske", "kutu+maske")]
    fallback = float(np.median(good)) if good else VIEW_TILT.get(view or "", 0.8)
    for g in out.values():
        e = g.pop("_egim")
        if e is None or g["yontem"] == "kutu":
            e = fallback if (good or e is None) else e
        g["egim"] = round(min(1.0, max(0.3, float(e))), 3)
    return out


def scene_scale(geoms: dict[int, dict]) -> dict | None:
    """Kabi olmayan ogeler icin: sahnedeki kaplarin olceginin ortancasi (perspektif yuzunden kaba bir yaklasim)."""
    import numpy as np

    gs = [g for g in geoms.values() if g.get("px_cm") and g["tur"] in SCALE_KINDS]
    if not gs:
        return None
    return {"px_cm": float(np.median([g["px_cm"] for g in gs])), "egim": float(np.median([g["egim"] for g in gs]))}
