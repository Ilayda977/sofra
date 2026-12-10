"""Gram tahminini, grami TARTIYLA olculmus fotograflarda olcer.

Veri setleri (indirme: scripts/download_nutrition5k.py ve scripts/download_kaggle.py portion):
  n5k : Nutrition5k (Google). Kafeterya tabaklari, tepeden cekim, tabak basina toplam gram ve kalori. Kamera yuksekligi sabit
        oldugu icin gercek olcek de bilinir (12,96 piksel/cm): olcek hatasi ayrica olculebilir.
  nv  : NutritionVerse-Real. Telefonla egik acidan cekilmis tabaklar; her yiyecegin maskesi ve grami var.

Iki asama:
  run    : Grok + yerel olcum (maske, kap, alan). Her fotograf icin bir kayit yazar. Grok cagrilari onbelleklidir.
  report : kayitlardaki HAM olcumlerden gramlari nefis/portion.py'nin su anki ayarlariyla yeniden hesaplar ve hata tablosunu
           basar. Goruntuye ve Grok'a dokunmaz; ayar degistirip saniyeler icinde yeniden olcmek icin.

Kullanim:
    python scripts/portion/eval_gt.py run --set n5k --n 100
    python scripts/portion/eval_gt.py run --set nv --n 100
    python scripts/portion/eval_gt.py report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis import recognize  # noqa: E402
from nefis.config import DATA, PROCESSED, RAW  # noqa: E402

N5K = RAW / "portion" / "nutrition5k"
NV = RAW / "portion" / "kaggle__nutritionverse__nutritionverse-real"
NV_IMG = NV / "nutritionverse-manual" / "nutritionverse-manual" / "images"
OUT = PROCESSED / "portion" / "eval"
N5K_PX_CM = 1.0 / math.sqrt(5.957e-3)        # Nutrition5k: cekim duzleminde piksel basina 5,957e-3 cm2 (resmi belge)
# NutritionVerse'te "meatloaf" her tabakta 701 g kayitli (butun rostonun agirligi); fotograflarda ise dilim var. Etiket hatasi
# oldugu icin bu yiyecegi iceren tabaklar olcumden cikarilir.
NV_BAD = {"meatloaf"}


# ----------------------------------------------------------------------------- veri setleri
def load_n5k(n: int, seed: int) -> list[dict]:
    rows = list(csv.DictReader(open(N5K / "secim.csv", encoding="utf-8")))
    out = []
    for r in rows[:n]:                                  # secim.csv zaten tohumlu rastgele sirada
        out.append({"id": r["dish_id"], "set": "n5k", "image": str(N5K / "imagery" / "realsense_overhead" / r["dish_id"] / "rgb.png"),
                    "gt": {"gram": float(r["gram"]), "kcal": float(r["kcal"]),
                           "items": [{"ad": p.rsplit(" ", 2)[0], "gram": float(p.rsplit(" ", 2)[1])} for p in r["malzemeler"].split("; ") if p]}})
    return out


def _nv_coco():
    c = json.loads((NV_IMG / "_annotations.coco.json").read_text(encoding="utf-8"))
    cat = {x["id"]: x["name"] for x in c["categories"]}
    anns = defaultdict(list)
    for a in c["annotations"]:
        anns[a["image_id"]].append(a)
    return c["images"], cat, anns


def load_nv(n: int, seed: int) -> list[dict]:
    meta = {r["dish_id"]: r for r in csv.DictReader(open(NV / "nutritionverse_dish_metadata3.csv", encoding="utf-8"))}
    images, cat, anns = _nv_coco()
    by_dish = defaultdict(list)
    for im in images:
        dish = im["file_name"].split("_")[1]
        if dish in meta and anns.get(im["id"]) and (NV_IMG / im["file_name"]).exists():   # etiket dosyasinda olup klasorde olmayan 16 fotograf var
            by_dish[dish].append(im)
    rng = random.Random(seed)
    dishes = sorted(by_dish, key=int)
    rng.shuffle(dishes)
    out = []
    for dish in dishes[:n]:                             # tabak basina tek fotograf (ayni tabagin acilari ayni olcumu tekrarlar)
        im = rng.choice(sorted(by_dish[dish], key=lambda x: x["file_name"]))
        r = meta[dish]
        items = defaultdict(lambda: {"gram": 0.0, "kcal": 0.0})
        for k in range(1, 8):
            t = r.get(f"food_item_type_{k}")
            if t:
                items[t]["gram"] += float(r.get(f"food_weight_g_{k}") or 0)
                items[t]["kcal"] += float(r.get(f"calories(kCal)_{k}") or 0)
        polys = [{"ad": cat[a["category_id"]], "seg": a["segmentation"], "bbox": a["bbox"]} for a in anns[im["id"]]]
        out.append({"id": f"{dish}_{im['id']}", "set": "nv", "image": str(NV_IMG / im["file_name"]), "size": [im["width"], im["height"]],
                    "gt": {"gram": float(r["total_food_weight"]), "kcal": float(r["total_calories"]),
                           "items": [{"ad": k, **v} for k, v in items.items()]}, "_polys": polys})
    return out


def nv_gt_masks(rec: dict, W: int, H: int) -> dict[str, np.ndarray]:
    """Kategori adi -> o kategorinin tum parcalarinin birlesik maskesi (hazirlanan goruntu boyutunda)."""
    import cv2

    sx, sy = W / rec["size"][0], H / rec["size"][1]
    out: dict[str, np.ndarray] = {}
    for p in rec["_polys"]:
        m = out.setdefault(p["ad"], np.zeros((H, W), np.uint8))
        for seg in p["seg"]:
            pts = (np.array(seg, np.float32).reshape(-1, 2) * (sx, sy)).round().astype(np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(m, [pts], 1)
    return {k: v.astype(bool) for k, v in out.items()}


# ----------------------------------------------------------------------------- run
def catalog() -> dict:
    p = DATA / "app" / "catalog.json"
    return {o["key"]: o for o in json.loads(p.read_text(encoding="utf-8"))} if p.exists() else {}


def cmd_run(a) -> None:
    from nefis.grok import MODEL_FAST, MODEL_VISION, usage_summary

    recs = load_n5k(a.n, a.seed) if a.set == "n5k" else load_nv(a.n, a.seed)
    out = OUT / a.set
    out.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    model = MODEL_FAST if a.engine == "grok_hizli" else MODEL_VISION

    def grok(rec):
        jpeg, w, h = recognize.prepare_image(Path(rec["image"]).read_bytes())
        try:
            return rec, jpeg, recognize.analyze_grok(jpeg, model=model), None
        except Exception as e:
            return rec, jpeg, None, f"{type(e).__name__}: {e}"

    print(f"{a.set}: {len(recs)} fotograf; Grok ({model}, {a.workers} paralel)...", flush=True)
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for rec, jpeg, res, err in ex.map(grok, recs):
            done += 1
            if err or res is None:
                print(f"  HATA {rec['id']}: {err}", flush=True)
                continue
            res = recognize.measure(jpeg, res, porsiyon_of=lambda k: (cat.get(k) or {}).get("porsiyonlar"))
            masks = res.get("_masks") or []
            H, W = recognize.decode_rgb(jpeg).shape[:2]
            if a.set == "nv":                           # her ogeyi, maskesinin en cok ortustugu gercek kategoriye bagla
                gtm = nv_gt_masks(rec, W, H)
                for it, m in zip(res["items"], masks):
                    best, iou = "", 0.0
                    if m is not None and m.any():
                        for name, g in gtm.items():
                            u = (m | g).sum()
                            v = (m & g).sum() / u if u else 0.0
                            if v > iou:
                                best, iou = name, float(v)
                    it["gt_kategori"], it["gt_iou"] = best, round(iou, 3)
                    it["gt_alan_px"] = float(gtm[best].sum()) if best else 0.0
            rec_out = {k: v for k, v in rec.items() if not k.startswith("_")}
            rec_out["image_size"] = [W, H]
            rec_out["engine"] = a.engine
            rec_out["result"] = recognize.strip_private(res)
            (out / f"{rec['id']}.json").write_text(json.dumps(rec_out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            if done % 10 == 0:
                print(f"  {done}/{len(recs)}", flush=True)
    u = usage_summary().get("gorsel", {})
    print("bitti. Grok (gorsel, toplam):", {k: u.get(k) for k in ("calls", "cached", "usd_estimated")})


# ----------------------------------------------------------------------------- report
def stats(pairs: list[tuple[float, float]]) -> dict:
    """pairs: (tahmin, gercek)."""
    pairs = [(p, t) for p, t in pairs if p is not None and t and t > 0 and p > 0]
    n = len(pairs)
    if not n:
        return {"n": 0}
    ape = sorted(abs(p - t) / t for p, t in pairs)
    logs = [math.log(p / t) for p, t in pairs]
    mae = sum(abs(p - t) for p, t in pairs) / n
    return {"n": n, "oran": math.exp(float(np.median(logs))), "mape": 100 * sum(ape) / n, "medape": 100 * ape[n // 2],
            "pmae": 100 * mae / (sum(t for _, t in pairs) / n), "mae": mae, "rms_log": math.sqrt(sum(x * x for x in logs) / n),
            "sd_log": float(np.std(logs, ddof=1)) if n > 1 else float("nan")}


def line(name: str, s: dict) -> str:
    if not s.get("n"):
        return f"  {name:26s}   (veri yok)"
    return (f"  {name:26s} n={s['n']:3d}  tahmin/gercek {s['oran']:.2f}  ort.mutlak%hata {s['mape']:5.1f}  ortanca%hata {s['medape']:5.1f}  "
            f"MAE {s['mae']:6.1f} (ortalamanin %{s['pmae']:.0f}'i)  log-rms {s['rms_log']:.2f}")


def recompute(rec: dict, cat: dict, oracle_scale: bool = False, drop: tuple = ()) -> list[dict]:
    """Kayittaki ham olcumlerden her oge icin kaynak tahminleri ve birlesik gram (portion.py'nin su anki ayarlariyla)."""
    from nefis import portion

    res = rec["result"]
    conts = [dict(c) for c in res.get("containers") or []]
    if oracle_scale and rec["set"] == "n5k":            # gercek olcek: kabin capi = uzun eksen (px) / bilinen px-cm
        for c in conts:
            if c.get("uzun_px"):
                c["cap_cm"], c["cap_kaynak"] = c["uzun_px"] / N5K_PX_CM, "kullanici"
    items = [{"id": it["id"], "container": it.get("container"), "olcum": it.get("olcum")} for it in res.get("items", []) if it.get("olcum")]
    por = lambda k: (cat.get(k) or {}).get("porsiyonlar")  # noqa: E731
    if drop:                                             # bir kaynagi cikararak yeniden birlestir (kaynagin katkisini gormek icin)
        geoms = {int(c.get("no") or 0): {**c, "px_cm": (c["uzun_px"] / c["cap_cm"]) if c.get("uzun_px") and c.get("cap_cm") else None} for c in conts}
        sc = portion.scene_scale(geoms) if geoms else None
        out = []
        for it in items:
            kap = geoms.get(int(it.get("container") or 0))
            t = portion.estimate_item(it["olcum"], kap, por(it["olcum"].get("key")) if it["olcum"].get("key") else None, None if kap else sc)
            es = [e for e in t["tahminler"] if e["kaynak"] not in drop]
            f = portion.fuse([dict(e) for e in es])
            t["gram"] = round(f["gram"]) if f else 0
            t["gram_dusuk"], t["gram_yuksek"] = (round(f["dusuk"]), round(f["yuksek"])) if f else (0, 0)
            out.append({"id": it["id"], "tahmin": t})
        est = out
    else:
        est = recognize.reestimate(items, conts, porsiyon_of=por)
    by = {e["id"]: e["tahmin"] for e in est}
    rows = []
    for it in res.get("items", []):
        t = by.get(it["id"]) or {}
        src = {e["kaynak"]: e for e in t.get("tahminler") or []}
        key = it.get("key") or ""
        kcal100 = (cat.get(key) or {}).get("kcal_100g") if key else it.get("kcal_100g_model")
        rows.append({"ad": it.get("ad"), "key": key, "kcal100": float(kcal100 or 0), "bicim": t.get("bicim"),
                     "grok": float((it.get("olcum") or {}).get("grok_gram") or it.get("grams_grok") or 0),
                     "alan": (src.get("alan") or {}).get("gram"), "alan_sigma": (src.get("alan") or {}).get("sigma"),
                     "alan_h": (src.get("alan") or {}).get("yukseklik_cm"), "alan_rho": (src.get("alan") or {}).get("yogunluk"),
                     "fizik": t.get("fizik_kaynak"),
                     "adet": (src.get("adet") or {}).get("gram"), "onsel": (src.get("onsel") or {}).get("gram"),
                     "birlesik": float(t.get("gram") or 0), "dusuk": t.get("gram_dusuk"), "yuksek": t.get("gram_yuksek"),
                     "alan_cm2": t.get("alan_cm2"), "olcek": t.get("olcek"), "gt_kategori": it.get("gt_kategori"), "gt_iou": it.get("gt_iou"),
                     "maske_px": float((it.get("olcum") or {}).get("alan_px") or 0), "gt_alan_px": it.get("gt_alan_px"),
                     "uyari": (src.get("alan") or {}).get("uyari") or []})
    return rows


def load_records(sets: list[str]) -> list[dict]:
    recs = []
    for s in sets:
        for p in sorted((OUT / s).glob("*.json")):
            recs.append(json.loads(p.read_text(encoding="utf-8")))
    return recs


def cmd_report(a) -> None:
    cat = catalog()
    for s in a.set:
        recs = load_records([s])
        if not recs:
            print(f"{s}: kayit yok (once: eval_gt.py run --set {s})")
            continue
        print(f"\n=== {s}: {len(recs)} fotograf" + ("  [GERCEK OLCEKLE]" if a.oracle_scale else "") + " ===")
        tot = defaultdict(list)
        kc = defaultdict(list)
        item_pairs = defaultdict(list)
        inside = n_range = 0
        cap_pairs = []
        n_items = n_alan = 0
        for rec in recs:
            if s == "nv" and any(g["ad"] in NV_BAD for g in rec["gt"]["items"]):
                continue                                  # etiketi hatali tabaklar (bkz. NV_BAD)
            rows = recompute(rec, cat, a.oracle_scale, tuple(a.drop))
            if not rows:
                continue
            gt = rec["gt"]
            n_items += len(rows)
            n_alan += sum(r["alan"] is not None for r in rows)
            g_grok = sum(r["grok"] for r in rows)
            g_fused = sum(r["birlesik"] for r in rows)
            g_alan = sum(r["alan"] if r["alan"] is not None else r["grok"] for r in rows)
            cover = sum(r["grok"] for r in rows if r["alan"] is not None) / g_grok if g_grok else 0
            tot["grok"].append((g_grok, gt["gram"]))
            tot["birlesik"].append((g_fused, gt["gram"]))
            if cover >= 0.8:                              # alan hesabi tabagin cogunu kapsiyorsa
                tot["alan (yoksa grok)"].append((g_alan, gt["gram"]))
                tot["grok (ayni tabaklar)"].append((g_grok, gt["gram"]))
                tot["birlesik (ayni tabaklar)"].append((g_fused, gt["gram"]))
            kc["grok"].append((sum(r["grok"] * r["kcal100"] / 100 for r in rows), gt["kcal"]))
            kc["birlesik"].append((sum(r["birlesik"] * r["kcal100"] / 100 for r in rows), gt["kcal"]))
            lo, hi = sum(r["dusuk"] or 0 for r in rows), sum(r["yuksek"] or 0 for r in rows)
            if lo and hi:
                n_range += 1
                inside += lo <= gt["gram"] <= hi
            if s == "n5k":
                for c in rec["result"].get("containers") or []:
                    if c.get("uzun_px") and c.get("cap_grok") and c.get("tur") in ("duz_tabak", "cukur_tabak", "kase") and not c.get("kesik"):
                        cap_pairs.append((float(c["cap_grok"]), c["uzun_px"] / N5K_PX_CM))
            if s == "nv":                                 # oge duzeyi: maskesi gercek kategoriyle ortusen ogeler
                gi = {g["ad"]: g["gram"] for g in gt["items"]}
                agg = defaultdict(lambda: defaultdict(float))
                for r in rows:
                    if r["gt_kategori"] and (r["gt_iou"] or 0) >= 0.3:
                        for k in ("grok", "birlesik"):
                            agg[r["gt_kategori"]][k] += r[k]
                        if r["alan"] is not None:
                            agg[r["gt_kategori"]]["alan"] += r["alan"]
                        agg[r["gt_kategori"]]["n"] += 1
                for name, v in agg.items():
                    if gi.get(name, 0) > 0 and v["n"] == 1:   # tek ogeyle bire bir eslesenler
                        for k in ("grok", "birlesik", "alan"):
                            if v.get(k):
                                item_pairs[k].append((v[k], gi[name]))
        print(f" toplam gram (tabak basina) | {n_items} oge, {n_alan} tanesinde alan hesabi var")
        for k in ("grok", "birlesik", "grok (ayni tabaklar)", "alan (yoksa grok)", "birlesik (ayni tabaklar)"):
            print(line(k, stats(tot[k])))
        print(" toplam kalori")
        for k in ("grok", "birlesik"):
            print(line(k, stats(kc[k])))
        if n_range:
            print(f" gercek gram verilen araligin icinde: {inside}/{n_range} (%{100 * inside / n_range:.0f}; hedef ~%68)")
        if cap_pairs:
            print(" tabak capi: Grok tahmini / gercek (bilinen olcekten)")
            print(line("cap", stats(cap_pairs)))
        if item_pairs:
            print(" oge duzeyi (maskesi gercek maskeyle eslesen, bire bir ogeler)")
            for k in ("grok", "alan", "birlesik"):
                print(line(k, stats(item_pairs[k])))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--set", required=True, choices=["n5k", "nv"])
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--seed", type=int, default=5)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--engine", default="grok", choices=["grok", "grok_hizli"])
    p = sub.add_parser("report")
    p.add_argument("--set", nargs="*", default=["n5k", "nv"])
    p.add_argument("--oracle-scale", action="store_true", help="n5k: Grok'un cap tahmini yerine bilinen gercek olcegi kullan")
    p.add_argument("--drop", nargs="*", default=[], help="birlestirmeden cikarilacak kaynaklar (onsel, adet, alan, grok): katkilarini gormek icin")
    a = ap.parse_args()
    (cmd_run if a.cmd == "run" else cmd_report)(a)


if __name__ == "__main__":
    main()
