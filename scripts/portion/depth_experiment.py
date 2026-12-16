"""Derinlik bilgisi gram tahminini ne kadar iyilestirir? (Nutrition5k: her tabagin GERCEK derinlik haritasi var.)

Soru 1 (ust sinir): yukseklik Grok'un tahmini yerine gercek derinlikten olculseydi alan hesabi ne kadar duzelirdi?
Soru 2: ayni is tek fotograftan derinlik TAHMIN eden modelle (Depth Anything V2 Metric) yapilabilir mi?

Yontem: her yemegin maskesi (kayittaki cokgenlerden) uzerinde, maskenin hemen cevresindeki tabak yuzeyi referans alinir;
yukseklik = referans derinlik - piksel derinligi. Hacim = yuksekliklerin toplami x piksel alani. Gram = hacim x yogunluk.
Olcek icin Nutrition5k'nin bilinen kamera geometrisi kullanilir (derinlik birimi 0,1 mm; 35,9 cm'de piksel basina 5,957e-3 cm2).

Kullanim:  python scripts/portion/depth_experiment.py [--model]   (--model: tahmini derinligi de dene)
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

DEPTH_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
PX_AREA_AT = (5.957e-3, 35.9)          # cm2 / piksel, bu uzaklikta (cm)


def poly_mask(polys: list, W: int, H: int) -> np.ndarray:
    import cv2

    m = np.zeros((H, W), np.uint8)
    for p in polys or []:
        pts = (np.array(p, np.float32) * (W, H)).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def heights_cm(depth_cm: np.ndarray, mask: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Maskedeki her pikselin, cevresindeki tabak yuzeyine gore yuksekligi (cm) ve referans derinlik."""
    import cv2

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    ring = (cv2.dilate(mask.astype(np.uint8), k2) > 0) & ~(cv2.dilate(mask.astype(np.uint8), k1) > 0) & ~others & (depth_cm > 0)
    if ring.sum() < 30:
        return None
    ref = float(np.percentile(depth_cm[ring], 70))            # halka icinde tabak yuzeyi (kenar kabartisi degil, daha uzak olan)
    valid = mask & (depth_cm > 0)
    if valid.sum() < 20:
        return None
    h = np.clip(ref - depth_cm[valid], 0.0, 12.0)
    return h, ref


def predicted_depth_cm(rgb: np.ndarray) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    if "m" not in predicted_depth_cm.__dict__:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        predicted_depth_cm.p = AutoImageProcessor.from_pretrained(DEPTH_ID, local_files_only=True)
        predicted_depth_cm.m = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID, local_files_only=True).to(dev).eval()
        predicted_depth_cm.dev = dev
    inp = predicted_depth_cm.p(images=rgb, return_tensors="pt").to(predicted_depth_cm.dev)
    with torch.no_grad():
        out = predicted_depth_cm.m(**inp).predicted_depth
    d = torch.nn.functional.interpolate(out[None], size=rgb.shape[:2], mode="bicubic", align_corners=False)[0, 0]
    return d.float().cpu().numpy() * 100.0                      # metre -> cm


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="tahmini derinligi (Depth Anything V2 Metric) de dene")
    a = ap.parse_args()
    cat = E.catalog()
    saved = dict(portion.KALIB)
    portion.KALIB.update(portion.KALIB_YOK)                     # karsilastirma ham alan hesabiyla yapilir
    rows, dishes = [], []
    try:
        for rec in E.load_records(["n5k"]):
            ddir = Path(rec["image"]).parent
            dr = cv2.imread(str(ddir / "depth_raw.png"), cv2.IMREAD_UNCHANGED)
            if dr is None:
                continue
            depth = dr.astype(np.float32) / 100.0               # 0,1 mm -> cm
            H, W = depth.shape
            res = rec["result"]
            est = E.recompute(rec, cat)
            masks = [poly_mask(it.get("polygons"), W, H) for it in res["items"]]
            allm = np.zeros((H, W), bool)
            for m in masks:
                allm |= m
            pred = None
            if a.model:
                rgb = cv2.cvtColor(cv2.imread(rec["image"]), cv2.COLOR_BGR2RGB)
                pred = predicted_depth_cm(rgb)
            d_items = []
            for it, r, m in zip(res["items"], est, masks):
                if not m.any() or r["alan"] is None or not r["alan_h"]:
                    d_items.append(None)
                    continue
                hr = heights_cm(depth, m, allm & ~m)
                if hr is None:
                    d_items.append(None)
                    continue
                h, ref = hr
                px_area = PX_AREA_AT[0] * (ref / PX_AREA_AT[1]) ** 2
                area_true = float(m.sum()) * px_area             # gercek olcekle maske alani
                rho = float(r["alan_rho"] or 0.85)
                one = {"ad": r["ad"], "bicim": r["bicim"], "h_derinlik": float(h.mean()), "h_tahmin": float(r["alan_h"]), "alan_cm2": area_true,
                       "g_derinlik": float(h.sum()) * px_area * rho, "g_alan_gercek_olcek": area_true * float(r["alan_h"]) * rho,
                       "g_alan": float(r["alan"]), "g_grok": r["grok"]}
                if pred is not None:
                    hp = heights_cm(pred, m, allm & ~m)
                    if hp is not None:
                        hpv, refp = hp
                        one["h_model"] = float(hpv.mean())
                        one["ref_model"], one["ref_gercek"] = refp, ref
                        one["g_model"] = float(hpv.sum()) * px_area * rho
                d_items.append(one)
                rows.append(one)
            if d_items and all(x is not None for x in d_items):
                dishes.append({"T": rec["gt"]["gram"], "items": d_items})
    finally:
        portion.KALIB.clear()
        portion.KALIB.update(saved)

    hs = np.array([(r["h_derinlik"], r["h_tahmin"]) for r in rows])
    print(f"{len(rows)} oge, {len(dishes)} tabak (tum ogeleri olculebilen)")
    print(f"ortalama yukseklik: gercek derinlikten ortanca {np.median(hs[:, 0]):.2f} cm | alan hesabinin kullandigi (Grok/tablo) ortanca {np.median(hs[:, 1]):.2f} cm")
    print(f"  kullanilan / gercek yukseklik orani: ortanca {np.median(hs[:, 1] / np.maximum(hs[:, 0], 0.05)):.2f}; log iliski (korelasyon) "
          f"{np.corrcoef(np.log(np.maximum(hs[:, 0], 0.05)), np.log(hs[:, 1]))[0, 1]:.2f}")
    for b in sorted({r["bicim"] for r in rows}):
        v = np.array([(r["h_derinlik"], r["h_tahmin"]) for r in rows if r["bicim"] == b])
        if len(v) >= 5:
            print(f"    {b:8s} n={len(v):3d}  gercek {np.median(v[:, 0]):.2f} cm  kullanilan {np.median(v[:, 1]):.2f} cm")
    keys = [("g_grok", "Grok"), ("g_alan", "alan hesabi (Grok olcegi, Grok yuksekligi)"), ("g_alan_gercek_olcek", "alan (gercek olcek, Grok yuksekligi)"),
            ("g_derinlik", "hacim (gercek olcek, GERCEK derinlik)")] + ([("g_model", "hacim (gercek olcek, TAHMINI derinlik)")] if a.model else [])
    print("\ntabak toplami; her yontem tek bir carpanla yansizlastirildiktan sonra (yontemlerin en iyi halini kiyaslamak icin):")
    for k, name in keys:
        ds = [d for d in dishes if all(k in it for it in d["items"])]
        raw = [(sum(it[k] for it in d["items"]), d["T"]) for d in ds]
        raw = [(p, t) for p, t in raw if p > 0]
        c = math.exp(-float(np.median([math.log(p / t) for p, t in raw])))
        st = E.stats([(p * c, t) for p, t in raw])
        print(f"  {name:44s} n={st['n']:3d}  ham oran {1 / c:.2f}  -> ort.mutlak%hata {st['mape']:5.1f}  ortanca%hata {st['medape']:5.1f}  log-rms {st['rms_log']:.2f}")
    if a.model:
        v = np.array([(r["h_model"], r["h_derinlik"], r["ref_model"], r["ref_gercek"]) for r in rows if "h_model" in r])
        print(f"\ntahmini derinlik: kameradan tabaga uzaklik ortanca {np.median(v[:, 2]):.1f} cm (gercek {np.median(v[:, 3]):.1f} cm); "
              f"yukseklik ortanca {np.median(v[:, 0]):.2f} cm (gercek {np.median(v[:, 1]):.2f}); log korelasyon "
              f"{np.corrcoef(np.log(np.maximum(v[:, 0], 0.05)), np.log(np.maximum(v[:, 1], 0.05)))[0, 1]:.2f}")
    out = E.PROCESSED / "portion" / "derinlik_deneyi.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
