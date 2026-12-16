"""Kaggle'daki acik veri setlerini (giris gerektirmeden) zip olarak indirir ve acar.

Tekrar calistirilabilir: zip varsa indirmeyi, klasor doluysa acmayi atlar.
Kullanim:  python -I scripts/download_kaggle.py [grup ...]   (grup: small, images, portion)
"""
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
ZIPS = RAW / "_zips"

# (grup, alt klasor, kaggle ref)
TARGETS = [
    ("small", "recipes", "ezgicinkilic/turkish-recipe-sharing-platform-dataset"),
    ("small", "recipes", "mehmetuslu/food-recipe-and-dataset-with-nutritional-values"),
    ("small", "recipes", "bit104/turkish-recipes-structured"),
    ("small", "nutrition", "berkebykkpr/yemek-veri-tabani"),
    ("small", "nutrition", "furkanenesdavarciolu/fast-food-menu-prices-and-nutrition-in-turkey-2026"),
    ("images", "images", "pulfic/turkishfood"),
    ("images", "images", "bingolo/turkishcuisinenet"),
    ("images", "images", "dietapp/turkish-food"),
    # Telefonla cekilmis, malzeme agirliklari tartilmis ve maskelenmis 889 fotograf (CC BY-NC-SA 4.0): gram tahminini olcmek icin
    ("portion", "portion", "nutritionverse/nutritionverse-real"),
]


def download(ref: str, out: Path) -> None:
    if out.exists() and zipfile.is_zipfile(out):
        print(f"SKIP indirme (var): {out.name}", flush=True)
        return
    url = f"https://www.kaggle.com/api/v1/datasets/download/{ref}"
    tmp = out.with_suffix(".part")
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "dataset-research/1.0"}) as r:
        r.raise_for_status()
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 << 20):
                f.write(chunk)
                done += len(chunk)
                if done % (400 << 20) < (4 << 20):
                    print(f"  {ref}: {done / 1e6:.0f} MB", flush=True)
    tmp.replace(out)
    print(f"OK  indirildi: {out.name} {out.stat().st_size / 1e6:.1f} MB", flush=True)


def extract(zpath: Path, dest: Path) -> None:
    if dest.exists() and any(dest.iterdir()):
        print(f"SKIP acma (dolu): {dest.name}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if root != target and root not in target.parents:  # zip-slip korumasi
                print(f"  ATLANDI (supheli yol): {info.filename}")
                continue
            z.extract(info, dest)
            n += 1
    print(f"OK  acildi: {dest.name} ({n} dosya)", flush=True)


def main() -> None:
    groups = set(sys.argv[1:]) or {"small"}
    ZIPS.mkdir(parents=True, exist_ok=True)
    for group, sub, ref in TARGETS:
        if group not in groups:
            continue
        name = "kaggle__" + ref.replace("/", "__")
        try:
            download(ref, ZIPS / f"{name}.zip")
            extract(ZIPS / f"{name}.zip", RAW / sub / name)
        except Exception as e:
            print(f"ERR {ref}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
