"""Maske yontemlerini ELLE CIZILMIS maskelerle kiyaslar (NutritionVerse-Real; Grok cagrisi yok).

Her yiyecek icin gercek kutu (ya da tespit modelinin hatasini taklit etmek icin bilerek bozulmus kutu) verilir, cikan maske gercek
maskeyle karsilastirilir. Olculenler:
  IoU        : maskenin gercek maskeyle ortusmesi (1 = ayni)
  alan orani : maske alani / gercek alan. Gram hesabi alana dayandigi icin sistematik sisme ya da buzulme dogrudan grama yansir.

Kullanim:
    python scripts/portion/eval_masks.py --n 120
    python scripts/portion/eval_masks.py --n 120 --jitter 0.12
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis import segment  # noqa: E402
from nefis.config import PROCESSED, RAW  # noqa: E402

NV_IMG = RAW / "portion" / "kaggle__nutritionverse__nutritionverse-real" / "nutritionverse-manual" / "nutritionverse-manual" / "images"
METHODS = {"dino": ("dino", None), "sam-kucuk": ("sam", "facebook/sam2.1-hiera-small"), "sam-orta": ("sam", "facebook/sam2.1-hiera-base-plus")}


def jitter(b, rng, amount: float):
    w, h = b[2] - b[0], b[3] - b[1]
    dx, dy = rng.uniform(-amount, amount, 2) * (w, h)
    sw, sh = 1 + rng.uniform(-amount, amount * 1.5, 2)
    cx, cy = (b[0] + b[2]) / 2 + dx, (b[1] + b[3]) / 2 + dy
    return [float(min(1, max(0, v))) for v in (cx - w * sw / 2, cy - h * sh / 2, cx + w * sw / 2, cy + h * sh / 2)]


def main() -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--side", type=int, default=1280, help="islem cozunurlugu (uzun kenar); arayuz de 1280 kullanir")
    a = ap.parse_args()

    c = json.loads((NV_IMG / "_annotations.coco.json").read_text(encoding="utf-8"))
    anns = defaultdict(list)
    for x in c["annotations"]:
        anns[x["image_id"]].append(x)
    images = [im for im in c["images"] if anns.get(im["id"])]
    random.Random(a.seed).shuffle(images)
    images = images[:a.n]
    rng = np.random.default_rng(a.seed)
    rows = []
    secs = defaultdict(float)
    for k, im in enumerate(images, 1):
        bgr = cv2.imread(str(NV_IMG / im["file_name"]))
        if bgr is None:
            continue
        s = a.side / max(bgr.shape[:2])
        rgb = cv2.cvtColor(cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        gts, boxes = [], []
        for x in anns[im["id"]]:
            g = np.zeros((H, W), np.uint8)
            for seg in x["segmentation"]:
                pts = (np.array(seg, np.float32).reshape(-1, 2) * s).round().astype(np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(g, [pts], 1)
            if g.sum() < 50:
                continue
            ys, xs = np.where(g)
            b = [xs.min() / W, ys.min() / H, (xs.max() + 1) / W, (ys.max() + 1) / H]
            gts.append(g.astype(bool))
            boxes.append(jitter(b, rng, a.jitter) if a.jitter else b)
        if not gts:
            continue
        for name in a.methods:
            backend, model = METHODS[name]
            t = time.time()
            segs, _ = segment.segment_boxes(rgb, boxes, backend=backend, sam_model=model)
            secs[name] += time.time() - t
            for g, sg in zip(gts, segs):
                if sg is None:
                    rows.append((name, 0.0, 0.0, "yok"))
                    continue
                inter, union = (sg.mask & g).sum(), (sg.mask | g).sum()
                rows.append((name, float(inter / union) if union else 0.0, float(sg.mask.sum() / g.sum()), sg.method))
        if k % 30 == 0:
            print(f"  {k}/{len(images)}", flush=True)
    print(f"\n{len(images)} fotograf, kutu bozma: {a.jitter}")
    print(f"{'yontem':10s} {'n':>5s} {'IoU ort':>8s} {'IoU ortanca':>12s} {'IoU>=0.75':>10s} {'IoU>=0.90':>10s} {'alan orani ortanca':>19s} {'alan log-sd':>12s} {'sn/foto':>8s}")
    out = {}
    for name in a.methods:
        r = [x for x in rows if x[0] == name]
        iou = np.array([x[1] for x in r])
        ar = np.array([x[2] for x in r if x[2] > 0])
        out[name] = {"n": len(r), "iou_ort": float(iou.mean()), "iou_ortanca": float(np.median(iou)), "alan_ortanca": float(np.median(ar)),
                     "alan_log_sd": float(np.std(np.log(ar)))}
        print(f"{name:10s} {len(r):5d} {iou.mean():8.3f} {np.median(iou):12.3f} {100 * (iou >= 0.75).mean():9.1f}% {100 * (iou >= 0.9).mean():9.1f}% "
              f"{np.median(ar):19.3f} {np.std(np.log(ar)):12.3f} {secs[name] / len(images):8.2f}")
    p = PROCESSED / "portion" / f"maske_olcum_jitter{a.jitter:g}.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
