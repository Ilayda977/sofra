"""Kutudan maske yontemini, veri setindeki ELLE ETIKETLENMIS kutularla dener (Grok cagrisi yok, ucretsiz).

Iki is yapar:
  1. Gorsel kontrol: N gorselin maskelerini bir kontrol sayfasina dizer.
  2. "Kutuya oturma" olcumu: gercek kutu bilerek bozulur (kaydirilir/genisletilir), maske o bozuk kutudan cikarilir ve maskeyi
     saran kutunun gercek kutuya ne kadar yaklastigi olculur (IoU). Maske etiketi olmadan yapilabilen tek nicel kontrol bu:
     maske yemegin gercek sinirina oturuyorsa bozuk kutudan gercek kutuya geri donmesi gerekir.

Kullanim:
    python scripts/portion/seg_gt_boxes.py --n 24 --min-boxes 2            # kontrol sayfasi
    python scripts/portion/seg_gt_boxes.py --n 300 --measure               # olcum
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis import segment, viz  # noqa: E402
from nefis.config import DATASET, PROCESSED, RAW  # noqa: E402

OUT = PROCESSED / "portion"


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def jitter(b, rng, amount: float):
    """Kutuyu kendi boyutuna oranla kaydirir ve olcekler (tespit modelinin hatasini taklit eder)."""
    w, h = b[2] - b[0], b[3] - b[1]
    dx, dy = rng.uniform(-amount, amount, 2) * (w, h)
    sw, sh = 1 + rng.uniform(-amount, amount * 1.5, 2)
    cx, cy = (b[0] + b[2]) / 2 + dx, (b[1] + b[3]) / 2 + dy
    nb = [cx - w * sw / 2, cy - h * sh / 2, cx + w * sw / 2, cy + h * sh / 2]
    return [float(min(1, max(0, v))) for v in nb]


def main() -> None:
    import cv2
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--min-boxes", type=int, default=1)
    ap.add_argument("--min-side", type=int, default=400)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--name", default="gt_kutular")
    a = ap.parse_args()

    df = pd.read_csv(DATASET / "v1" / "images.csv")
    df = df[df.boxes.notna() & (df[["width", "height"]].min(axis=1) >= a.min_side)].copy()
    df["bx"] = df.boxes.map(json.loads)
    df = df[df.bx.map(len) >= a.min_boxes]
    # kadraji tamamen kaplayan tek kutular (0,0,1,1) maske icin bilgi tasimaz
    df = df[df.bx.map(lambda bs: any((b[2] - b[0]) * (b[3] - b[1]) < 0.85 for b in bs))]
    df = df.sample(min(a.n, len(df)), random_state=a.seed)
    print(f"{len(df)} gorsel secildi")
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    tiles, rows = [], []
    for r in df.itertuples():
        bgr = cv2.imread(str(RAW / "images" / r.path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        feats = segment.dense_features(rgb)
        gt = r.bx
        if a.measure:
            jb = [jitter(b, rng, a.jitter) for b in gt]
            segs, info = segment.segment_boxes(rgb, jb, feats=feats)
            for b, j, s in zip(gt, jb, segs):
                if s is None or s.bbox is None or (b[2] - b[0]) * (b[3] - b[1]) >= 0.85:
                    continue
                rows.append({"image_id": r.image_id, "class_key": r.class_key, "iou_bozuk": iou(j, b), "iou_maske": iou(s.bbox, b),
                             "fill": s.fill, "conf": s.confidence, "method": s.method, "bg": info["bg_seed"], "n_kutu": len(gt)})
        else:
            segs, info = segment.segment_boxes(rgb, gt, feats=feats)
            lab = [f"{i + 1}" for i in range(len(gt))]
            tiles.append(viz.overlay(rgb, [s.mask if s else None for s in segs], gt, lab))
    if a.measure:
        d = pd.DataFrame(rows)
        d.to_csv(OUT / f"{a.name}_olcum.csv", index=False)
        print(f"kutu sayisi: {len(d)}")
        print(f"bozuk kutunun gercek kutuyla IoU ortancasi : {d.iou_bozuk.median():.3f}")
        print(f"maskeyi saran kutunun gercek kutuyla IoU    : {d.iou_maske.median():.3f}  (ortalama {d.iou_maske.mean():.3f})")
        print(f"maske kutuyu iyilestirdi (IoU artti)        : {(d.iou_maske > d.iou_bozuk).mean() * 100:.1f}%")
        print(f"IoU >= 0.75 orani  bozuk: {(d.iou_bozuk >= 0.75).mean() * 100:.1f}%   maske: {(d.iou_maske >= 0.75).mean() * 100:.1f}%")
        print(d.groupby("bg").iou_maske.agg(["median", "count"]).to_string())
        print(d.method.value_counts().to_string())
    else:
        for k in range(0, len(tiles), 12):
            sheet = viz.grid(tiles[k:k + 12], cols=4, cell=480)
            p = OUT / f"{a.name}_{k // 12 + 1}.jpg"
            cv2.imwrite(str(p), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("yazildi:", p)


if __name__ == "__main__":
    main()
