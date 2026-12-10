"""Tartilmis fotograflarla gram tahminini olcer ve kalibre eder.

Girdi: arayuzde "Tartı ölçümü olarak kaydet" ile biriken kayitlar (data/feedback/*/kayit.json). Her kayitta her yemegin
gercek grami, o andaki kaynak tahminleri (Grok, alan, adet, tipik porsiyon) ve birlesik tahmin bulunur.

Cikti (ekrana):
  - her kaynagin ve birlesik tahminin hatasi: n, yanlilik (tahmin / gercek ortancasi), ortalama mutlak yuzde hata, log hatanin
    standart sapmasi (nefis/portion.py SIGMA degerlerinin olculmus karsiligi)
  - araliklarin isabeti: gercek gram, verilen araligin icine yuzde kac dusuyor (hedef ~%68)
  - tabak capi: Grok'un cap tahmini / kullanicinin girdigi cap

Kullanim: python scripts/portion/calibrate.py [--min 5]
Az kayitla (ornegin 20'nin altinda) cikan sayilar gurultuludur; SIGMA'yi ancak yeterli kayit birikince degistirin.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis.config import DATA  # noqa: E402
from nefis.portion import SIGMA  # noqa: E402


def stats(pairs: list[tuple[float, float]]) -> dict:
    """pairs: (tahmin, gercek). Log hata = ln(tahmin / gercek)."""
    logs = sorted(math.log(p / t) for p, t in pairs if p > 0 and t > 0)
    n = len(logs)
    if not n:
        return {"n": 0}
    med = logs[n // 2] if n % 2 else (logs[n // 2 - 1] + logs[n // 2]) / 2
    mape = sum(abs(p - t) / t for p, t in pairs if p > 0 and t > 0) / n
    mean = sum(logs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / max(1, n - 1)) if n > 1 else float("nan")
    rms = math.sqrt(sum(x * x for x in logs) / n)          # yanlilik dahil toplam log hata (SIGMA'nin karsiligi)
    return {"n": n, "yanlilik": math.exp(med), "mape": mape * 100, "sd_log": sd, "rms_log": rms}


def load_records(root: Path) -> list[dict]:
    out = []
    for p in sorted(root.glob("*/kayit.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:
            print("okunamadi:", p, type(e).__name__)
    return out


def analyze(records: list[dict]) -> dict:
    by: dict[str, list] = defaultdict(list)
    inside = total = 0
    caps = []
    for r in records:
        for it in r.get("items", []):
            t = float(it.get("gercek_gram") or 0)
            if t <= 0:
                continue
            for e in it.get("tahminler") or []:
                if e.get("gram"):
                    by[e["kaynak"]].append((float(e["gram"]), t))
            if it.get("tahmin_gram"):
                by["birlesik"].append((float(it["tahmin_gram"]), t))
                lo, hi = it.get("tahmin_dusuk"), it.get("tahmin_yuksek")
                if lo and hi:
                    total += 1
                    inside += lo <= t <= hi
        for c in r.get("containers", []):
            if c.get("cap_kaynak") == "kullanici" and c.get("cap_grok") and c.get("cap_cm"):
                caps.append((float(c["cap_grok"]), float(c["cap_cm"])))
    return {"kaynak": {k: stats(v) for k, v in by.items()}, "aralik": (inside, total), "cap": stats(caps)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DATA / "feedback"))
    ap.add_argument("--min", type=int, default=5, help="bir kaynak icin en az kac olcum olunca satir yazilsin")
    a = ap.parse_args()
    recs = load_records(Path(a.dir))
    n_items = sum(1 for r in recs for it in r.get("items", []) if float(it.get("gercek_gram") or 0) > 0)
    print(f"{len(recs)} fotograf, {n_items} tartilmis oge  ({a.dir})")
    if not n_items:
        print("Henuz kayit yok. Arayuzde yemekleri tartip gramlari girdikten sonra 'Tartı ölçümü olarak kaydet' dugmesine basin.")
        return
    res = analyze(recs)
    print(f"\n{'kaynak':10s} {'n':>4s} {'yanlilik':>9s} {'ort. mutlak % hata':>19s} {'log sd':>7s} {'log rms':>8s}   su anki SIGMA")
    for k in ("grok", "alan", "adet", "onsel", "birlesik"):
        s = res["kaynak"].get(k) or {"n": 0}
        if s["n"] < a.min:
            print(f"{k:10s} {s['n']:4d}   (yetersiz)")
            continue
        cur = {"grok": SIGMA["grok"], "adet": SIGMA["adet"], "onsel": SIGMA["onsel_min"]}.get(k)
        print(f"{k:10s} {s['n']:4d} {s['yanlilik']:9.2f} {s['mape']:18.0f}% {s['sd_log']:7.2f} {s['rms_log']:8.2f}   {cur if cur else ''}")
    ins, tot = res["aralik"]
    if tot:
        print(f"\ngercek gram verilen araligin icinde: {ins}/{tot} (%{ins / tot * 100:.0f}; hedef ~%68)")
    c = res["cap"]
    if c.get("n", 0) >= 3:
        print(f"tabak capi (Grok / gercek): n={c['n']} yanlilik {c['yanlilik']:.2f}, log sd {c['sd_log']:.2f}  (SIGMA olcek_grok = {SIGMA['olcek_grok']})")
    print("\nOkuma: yanlilik 1'den kucukse kaynak dusuk tahmin ediyor. 'log rms' o kaynagin olculmus toplam hatasidir; "
          "yeterli kayit (>= 30 oge) birikince nefis/portion.py icindeki SIGMA degerleri bunlara cekilmelidir.")


if __name__ == "__main__":
    main()
