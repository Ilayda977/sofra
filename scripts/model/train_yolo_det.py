"""Nesne tespiti (cok yemekli sahne) modeli egitimi: ultralytics YOLO, data/dataset/v1/yolo uzerinde.

Mozaik artirma acik: tek yemekli fotograflardan dort tanesi tek karede birlesir, model bir karede birden cok yemek gormeyi ogrenir.

Kullanim:
  python scripts/model/train_yolo_det.py --smoke                      # 1 epoch, verinin %1'i: hattin calistigini dogrular
  python scripts/model/train_yolo_det.py --model yolo11s.pt --epochs 60 --imgsz 640
Not: ".pt" ile biten model adi onceden egitilmis agirlik demektir; bilgisayarda yoksa ultralytics onu internetten indirir.
     ".yaml" ile biten ad sifirdan egitim demektir (indirme yok, ama belirgin bicimde daha dusuk basari).
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "dataset" / "v1" / "yolo" / "data.yaml"


def ensure_font() -> None:
    """ultralytics etiket yazisi icin Arial.ttf arar, bulamazsa indirir; sistemdeki kopyayi yerine koyup indirmeyi onle."""
    try:
        from ultralytics.utils import USER_CONFIG_DIR
        dst = Path(USER_CONFIG_DIR) / "Arial.ttf"
        src = Path("C:/Windows/Fonts/arial.ttf")
        if not dst.exists() and src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.yaml")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name", default="sofra_det")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.epochs, a.fraction, a.imgsz, a.batch, a.name = 1, 0.01, 320, 32, "smoke"
    ensure_font()
    from ultralytics import YOLO

    model = YOLO(a.model)
    res = model.train(data=str(DATA), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, fraction=a.fraction, workers=a.workers,
                      project=str(ROOT / "runs"), name=a.name, exist_ok=True, amp=not a.smoke, plots=not a.smoke, cache=False,
                      mosaic=1.0, close_mosaic=0 if a.smoke else 10, patience=20, seed=20261130, verbose=not a.smoke,
                      val=not a.smoke)
    print("BITTI:", getattr(res, "save_dir", None))


if __name__ == "__main__":
    sys.exit(main())
