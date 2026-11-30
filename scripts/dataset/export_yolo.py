"""Veri seti v1'i nesne tespiti egitimi icin YOLO bicimine cevirir (gorseller kopyalanmaz, sabit baglanti / hardlink kurulur).

Cikti: data/dataset/v1/yolo/
    images/{train,val,test}/<image_id>.jpg     ham dosyaya sabit baglanti (ek disk alani kullanmaz)
    labels/{train,val,test}/<image_id>.txt     "sinif cx cy w h" (0-1 arasi)
    data.yaml                                  ultralytics veri tanimi (sinif adlari ascii anahtarlardir)
    weak_boxes.txt                             kutusu OLMAYAN, tum cerceve kutusu verilen gorsellerin listesi

Kutular: alpsahin setinden gelen kutular (48 bin gorsel, cogu tek yemek) oldugu gibi kullanilir. Kutusu olmayan gorsellere
(Food-101 kokenli siniflar vb.) "zayif kutu" olarak cercevenin %94'u yazilir; --no-weak ile bunlar disarida birakilir.
Egitimde mozaik artirma dort gorseli tek karede birlestirir: tek yemekli fotograflardan cok tabakli sahne ogrenmenin ucuz yolu.
Kullanim: python -I scripts/dataset/export_yolo.py [--no-weak]
"""
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data" / "raw" / "images"
V1 = ROOT / "data" / "dataset" / "v1"
OUT = V1 / "yolo"
WEAK = (0.5, 0.5, 0.94, 0.94)


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    use_weak = "--no-weak" not in sys.argv
    df = pd.read_csv(V1 / "images.csv", keep_default_na=False)
    classes = pd.read_csv(V1 / "classes.csv", keep_default_na=False).sort_values("class_index")
    cidx = dict(zip(classes.class_key, classes.class_index))
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    n = {"kutulu": 0, "zayif": 0, "atlanan": 0}
    weak_ids = []
    for r in df.itertuples():
        boxes = json.loads(r.boxes) if r.boxes else None
        if not boxes and not use_weak:
            n["atlanan"] += 1
            continue
        ext = Path(r.path).suffix.lower() or ".jpg"
        link(IMG / r.path, OUT / "images" / r.split / f"{r.image_id}{ext}")
        c = cidx[r.class_key]
        if boxes:
            lines = []
            for x1, y1, x2, y2 in boxes:
                lines.append(f"{c} {(x1 + x2) / 2:.5f} {(y1 + y2) / 2:.5f} {x2 - x1:.5f} {y2 - y1:.5f}")
            n["kutulu"] += 1
        else:
            lines = [f"{c} {WEAK[0]} {WEAK[1]} {WEAK[2]} {WEAK[3]}"]
            weak_ids.append(r.image_id)
            n["zayif"] += 1
        (OUT / "labels" / r.split / f"{r.image_id}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    names = "\n".join(f"  {i}: {k}" for k, i in sorted(cidx.items(), key=lambda kv: kv[1]))
    (OUT / "data.yaml").write_text(
        f"# Sofra veri seti v1 - nesne tespiti (bkz. scripts/dataset/export_yolo.py)\npath: {OUT.as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n", encoding="utf-8")
    (OUT / "weak_boxes.txt").write_text("\n".join(weak_ids), encoding="ascii")
    print(f"yazildi: {OUT} | gercek kutulu {n['kutulu']:,} | zayif kutulu {n['zayif']:,} | atlanan {n['atlanan']:,} | sinif {len(cidx)}")


if __name__ == "__main__":
    main()
