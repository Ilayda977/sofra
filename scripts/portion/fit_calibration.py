"""Gram tahmininin kalibrasyonu: tartili veri setlerinden (Nutrition5k + NutritionVerse-Real) ogrenilir, GORMEDIGI tabaklarda sinanir.

Girdi: scripts/portion/eval_gt.py run ile uretilen kayitlar (Grok ciktisi + yerel olcumler + gercek gram).
Ogrenilen (az sayida) parametre:
  - Grok'un dogrudan tahmini icin duzeltme:  g' = exp(a) * g^b      (kucuk porsiyonu buyuk, buyugu kucuk gorme egilimi)
  - alan hesabi icin bicim basina carpan:    alan' = k_bicim * alan  (yukseklik/yogunluk varsayimlarindaki sistematik sapma)
  - iki kaynagin birlesim agirligi w:        log(sonuc) = w * log(alan') + (1 - w) * log(g')
Hedef: tabak basina toplam gramin log hatasi (saglam kayip). Parametreler 1'e (duzeltme yok) dogru cekilir (ridge).

Dogrulama: tabaklar 5 parcaya bolunur; her parca, diger dordunden ogrenilen parametrelerle tahmin edilir (3 tekrar).
Raporlanan hatalar bu GORULMEMIS tahminlerin hatasidir. Sonra tum veriyle bir kez daha ogrenilip parametreler yazdirilir;
nefis/portion.py icindeki KALIB sozlugune elle islenir (kod icinde, kaynagi ve tarihiyle).

Kullanim:  python scripts/portion/fit_calibration.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_gt as E  # noqa: E402
from nefis import portion  # noqa: E402
from nefis.config import PROCESSED  # noqa: E402

FORMS = ("yigin", "adetli", "butun", "yayvan", "sivi")
NV_BAD = E.NV_BAD


def build(sets: list[str], raw: bool = True) -> list[dict]:
    """Her tabak icin: gercek toplam ve ogelerin ham kaynak tahminleri (kalibrasyon UYGULANMAMIS)."""
    cat = E.catalog()
    out, dropped = [], 0
    saved = dict(portion.KALIB)
    if raw:
        portion.KALIB.update(portion.KALIB_YOK)          # ham tahminler: duzeltmeler kapali
    try:
        for s in sets:
            for rec in E.load_records([s]):
                if s == "nv" and any(g["ad"] in NV_BAD for g in rec["gt"]["items"]):
                    dropped += 1
                    continue
                rows = E.recompute(rec, cat)
                items = [{"G": r["grok"], "alan": float(r["alan"]) if r["alan"] is not None else None, "form": r["bicim"],
                          "A": float(r["alan_cm2"] or 0), "h": float(r["alan_h"] or 0), "fizik": r["fizik"],
                          "birlesik": r["birlesik"], "kcal100": r["kcal100"]} for r in rows if r["grok"] > 0 or r["alan"]]
                if not items or rec["gt"]["gram"] <= 0:
                    continue
                out.append({"set": s, "id": rec["id"], "T": rec["gt"]["gram"], "kcal": rec["gt"]["kcal"], "items": items})
    finally:
        portion.KALIB.clear()
        portion.KALIB.update(saved)
    if dropped:
        print(f"  (NutritionVerse: etiketi hatali {dropped} tabak cikarildi: {sorted(NV_BAD)})")
    return out


USE_EXP = False          # --model kexp: alan ve yukseklik uslerini de ogren (alan' = k * alan * (A/100)^dA * (h/2)^dh)


def unpack(theta: np.ndarray) -> dict:
    n = len(FORMS)
    return {"a": float(theta[0]), "b": float(theta[1]), "k": {f: float(math.exp(theta[2 + i])) for i, f in enumerate(FORMS)}, "w": float(theta[2 + n]),
            "dA": float(theta[3 + n]) if USE_EXP else 0.0, "dh": float(theta[4 + n]) if USE_EXP else 0.0}


def alan_cal(it: dict, p: dict) -> float:
    v = p["k"].get(it["form"], 1.0) * it["alan"]
    if p.get("dA") and it["A"] > 0:
        v *= (it["A"] / 100.0) ** p["dA"]
    if p.get("dh") and it["h"] > 0:
        v *= (it["h"] / 2.0) ** p["dh"]
    return v


def predict(d: dict, p: dict, mode: str = "birlesik") -> float:
    """mode: grok | grok_k | alan | alan_k | birlesik (ogrenilen) | uretim (kayittaki birlesik)."""
    tot = 0.0
    for it in d["items"]:
        G = max(it["G"], 1.0)
        g1 = math.exp(p["a"]) * G ** p["b"]
        al = it["alan"]
        if mode == "grok":
            v = G
        elif mode == "grok_k":
            v = g1
        elif mode == "alan":
            v = al if al else G
        elif mode == "alan_k":
            v = alan_cal(it, p) if al else g1
        elif mode == "uretim":
            v = it["birlesik"] or G
        else:
            v = math.exp(p["w"] * math.log(alan_cal(it, p)) + (1 - p["w"]) * math.log(g1)) if al else g1
        tot += v
    return tot


def fit(train: list[dict], lam_k: float, lam_b: float) -> dict:
    from scipy.optimize import least_squares

    def resid(theta):
        p = unpack(theta)
        r = [math.log(max(predict(d, p), 1e-6) / d["T"]) for d in train]
        r += [math.sqrt(lam_k) * t for t in theta[2:2 + len(FORMS)]]             # log k -> 0
        r += [math.sqrt(lam_b) * (theta[1] - 1.0), math.sqrt(lam_b * 0.25) * theta[0]]
        if USE_EXP:
            r += [math.sqrt(lam_b) * theta[3 + len(FORMS)], math.sqrt(lam_b) * theta[4 + len(FORMS)]]
        return np.array(r)

    x0 = np.array([0.0, 1.0] + [0.0] * len(FORMS) + [0.5] + ([0.0, 0.0] if USE_EXP else []))
    lo = np.array([-2.0, 0.6] + [-1.5] * len(FORMS) + [0.0] + ([-0.8, -0.8] if USE_EXP else []))
    hi = np.array([2.0, 1.5] + [1.5] * len(FORMS) + [1.0] + ([0.8, 0.8] if USE_EXP else []))
    sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.5)
    return unpack(sol.x)


def metrics(pairs: list[tuple[float, float]]) -> dict:
    return E.stats(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=["n5k", "nv"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--lam-k", type=float, default=0.5)
    ap.add_argument("--lam-b", type=float, default=2.0)
    ap.add_argument("--model", default="k", choices=["k", "kexp"])
    a = ap.parse_args()
    global USE_EXP
    USE_EXP = a.model == "kexp"

    data = build(a.sets)
    print(f"{len(data)} tabak: " + ", ".join(f"{s}={sum(d['set'] == s for d in data)}" for s in a.sets))
    modes = ("grok", "grok_k", "alan", "alan_k", "birlesik", "uretim")
    held = {m: {s: [] for s in a.sets} for m in modes}
    params = []
    for rep in range(a.repeats):
        rng = np.random.default_rng(100 + rep)
        fold_of = {}
        for s in a.sets:                                   # veri setine gore katmanli bolme
            idx = [i for i, d in enumerate(data) if d["set"] == s]
            rng.shuffle(idx)
            for j, i in enumerate(idx):
                fold_of[i] = j % a.folds
        for f in range(a.folds):
            train = [d for i, d in enumerate(data) if fold_of[i] != f]
            test = [d for i, d in enumerate(data) if fold_of[i] == f]
            p = fit(train, a.lam_k, a.lam_b)
            params.append(p)
            for d in test:
                for m in modes:
                    held[m][d["set"]].append((predict(d, p, m), d["T"]))
    names = {"grok": "Grok (ham)", "grok_k": "Grok (duzeltilmis)", "alan": "alan (ham; yoksa Grok)", "alan_k": "alan (duzeltilmis)",
             "birlesik": "BIRLESIK (ogrenilen)", "uretim": "birlesik (kalibrasyonsuz kod)"}
    print(f"\nGORULMEMIS tabaklarda toplam gram hatasi ({a.folds} parca x {a.repeats} tekrar):")
    for s in a.sets + ["hepsi"]:
        print(f" [{s}]")
        for m in modes:
            pr = held[m][s] if s != "hepsi" else [x for t in a.sets for x in held[m][t]]
            print(E.line(names[m], metrics(pr)))
    ks = {f: [p["k"][f] for p in params] for f in FORMS}
    print("\nparca parca ogrenilen parametrelerin yayilimi (kararlilik):")
    print("  a  %.2f ± %.2f | b  %.2f ± %.2f | w  %.2f ± %.2f" % (np.mean([p["a"] for p in params]), np.std([p["a"] for p in params]),
          np.mean([p["b"] for p in params]), np.std([p["b"] for p in params]), np.mean([p["w"] for p in params]), np.std([p["w"] for p in params])))
    print("  k: " + " | ".join(f"{f} {np.mean(v):.2f} ± {np.std(v):.2f}" for f, v in ks.items()))
    if USE_EXP:
        print("  dA %.2f ± %.2f | dh %.2f ± %.2f" % (np.mean([p["dA"] for p in params]), np.std([p["dA"] for p in params]),
              np.mean([p["dh"] for p in params]), np.std([p["dh"] for p in params])))
    full = fit(data, a.lam_k, a.lam_b)
    n_form = {f: sum(1 for d in data for it in d["items"] if it["form"] == f and it["alan"]) for f in FORMS}
    res = {m: [math.log(predict(d, full, m) / d["T"]) for d in data] for m in ("grok_k", "alan_k", "birlesik")}
    out = {"n_tabak": len(data), "setler": {s: sum(d["set"] == s for d in data) for s in a.sets}, "parametreler": full, "alan_ogesi_sayisi": n_form,
           "tabak_log_rms": {m: round(float(np.sqrt(np.mean(np.square(v)))), 3) for m, v in res.items()},
           "cv": {m: {s: {k: round(v, 3) for k, v in metrics(held[m][s]).items()} for s in a.sets} for m in modes}}
    p = PROCESSED / "portion" / "kalibrasyon.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nTUM VERIYLE ogrenilen parametreler (nefis/portion.py KALIB'e islenecek):")
    print("  grok: a=%.3f b=%.3f  -> g' = %.2f * g^%.2f" % (full["a"], full["b"], math.exp(full["a"]), full["b"]))
    print("  alan carpanlari: " + ", ".join(f"{f}={full['k'][f]:.2f} (n={n_form[f]})" for f in FORMS))
    print("  agirlik w (alan) = %.2f" % full["w"])
    print("  tabak duzeyi log-rms (egitim verisinde):", out["tabak_log_rms"])
    print("yazildi:", p)


if __name__ == "__main__":
    main()
