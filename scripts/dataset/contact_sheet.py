"""Bir ya da birkac sinifin rastgele gorsellerinden tek sayfalik onizleme (kontak baski) uretir.

Kullanim: python -I scripts/dataset/contact_sheet.py <cikti.jpg> <sinif1> [sinif2 ...] [--n 12] [--split train]
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data" / "raw" / "images"


def main() -> None:
    args = sys.argv[1:]
    n, split = 12, None
    if "--n" in args:
        i = args.index("--n")
        n = int(args[i + 1])
        del args[i:i + 2]
    if "--split" in args:
        i = args.index("--split")
        split = args[i + 1]
        del args[i:i + 2]
    out, classes = Path(args[0]), args[1:]
    df = pd.read_csv(ROOT / "data" / "dataset" / "v1" / "images.csv", keep_default_na=False)
    if split:
        df = df[df.split == split]
    cell, label_w = 150, 190
    sheet = Image.new("RGB", (label_w + n * cell, len(classes) * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for r, key in enumerate(classes):
        d = df[df.class_key == key]
        draw.text((6, r * cell + 8), f"{key}\n{len(d)} gorsel", fill="black")
        for c, p in enumerate(d.sample(min(n, len(d)), random_state=5).path):
            try:
                im = Image.open(IMG / p).convert("RGB")
                im.thumbnail((cell - 4, cell - 4))
                sheet.paste(im, (label_w + c * cell + 2, r * cell + 2))
            except Exception:
                pass
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=85)
    print("yazildi:", out, sheet.size)


if __name__ == "__main__":
    main()
