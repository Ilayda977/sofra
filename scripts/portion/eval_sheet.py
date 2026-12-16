"""Tartili veri setlerinden ornek fotograflari, maskeleri ve "tahmin / gercek" gramlariyla tek sayfaya dizer (gozle kontrol icin).

Grok cagrilari onbellekten gelir (once scripts/portion/eval_gt.py run calismis olmali).
Kullanim:  python scripts/portion/eval_sheet.py --set nv --n 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_gt as E  # noqa: E402
from nefis import recognize, viz  # noqa: E402


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="nv", choices=["nv", "n5k"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    cat = E.catalog()
    recs = [r for r in E.load_records([a.set]) if not (a.set == "nv" and any(g["ad"] in E.NV_BAD for g in r["gt"]["items"]))]
    random.Random(a.seed).shuffle(recs)
    tiles = []
    for rec in recs[:a.n]:
        jpeg, w, h = recognize.prepare_image(Path(rec["image"]).read_bytes())
        res = recognize.analyze_grok(jpeg)                       # onbellekten
        res = recognize.measure(jpeg, res, porsiyon_of=lambda k: (cat.get(k) or {}).get("porsiyonlar"))
        saved = {it["id"]: it for it in rec["result"]["items"]}
        gi = {g["ad"]: g["gram"] for g in rec["gt"]["items"]}
        cnt = defaultdict(int)
        for it in saved.values():
            if it.get("gt_kategori") and (it.get("gt_iou") or 0) >= 0.3:
                cnt[it["gt_kategori"]] += 1
        labels = []
        total = 0
        for it in res["items"]:
            g = (it.get("tahmin") or {}).get("gram") or it.get("grams") or 0
            total += g
            s = saved.get(it["id"]) or {}
            k = s.get("gt_kategori")
            true = f" (gerçek {gi[k]:.0f})" if k and (s.get("gt_iou") or 0) >= 0.3 and cnt[k] == 1 and gi.get(k) else ""
            labels.append(f'{it["ad"]}: {g} g{true}')
        rgb = recognize.decode_rgb(jpeg)
        img = viz.overlay(rgb, res.get("_masks") or [], None, labels, alpha=0.35,
                          extra_ellipses=[g for g in res.get("containers") or [] if g.get("tur") in ("duz_tabak", "cukur_tabak", "kase", "tava", "tepsi")])
        bar = viz.banner(img.shape[1], f'Toplam: tahmin {total:.0f} g · gerçek {rec["gt"]["gram"]:.0f} g')
        tiles.append(np.vstack([bar, img]))
    sheet = viz.grid(tiles, cols=3, cell=760)
    out = E.PROCESSED / "portion" / f"ornek_{a.set}.jpg"
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print("yazildi:", out)


if __name__ == "__main__":
    main()
