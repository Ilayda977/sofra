"""Tum yemek fotograflarinin parmak izini cikarir: md5 (birebir kopya), dHash + pHash (yeniden boyutlanmis ya da
yeniden sikistirilmis kopya).

Cok islemli, kaldigi yerden devam eder (cikti CSV dosyasina eklemeli yazar).
Cikti: data/dataset/v1/_hashes.csv
Kullanim: python -I scripts/dataset/hash_images.py [islem_sayisi]
"""
import csv
import hashlib
import io
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data" / "raw" / "images"
OUT = ROOT / "data" / "dataset" / "v1" / "_hashes.csv"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# (kaynak adi, kok klasor (IMG klasorune gore), alt-set adi)  -- sinif = dosyanin bulundugu klasor
SOURCES = [
    ("turkishdine", "kaggle__pulfic__turkishfood/CombinedFood/images", "all"),
    ("tcn_tf102", "kaggle__bingolo__turkishcuisinenet/TurkishFood102/Turkish Food/images", "all"),
    ("tcn_food24", "kaggle__bingolo__turkishcuisinenet/Food24/images", "all"),
    ("tcn_food24_clean", "kaggle__bingolo__turkishcuisinenet/SelectedFood24/imagesNew", "clean"),
    ("tcn_food15", "kaggle__bingolo__turkishcuisinenet/Food15/Food15/resimler", "all"),
    ("tcn_food15_train", "kaggle__bingolo__turkishcuisinenet/Food15/Food15/egitim", "train"),
    ("tcn_food15_test", "kaggle__bingolo__turkishcuisinenet/Food15/Food15/test", "test"),
    ("tcn_food15_clean", "kaggle__bingolo__turkishcuisinenet/Selected_Food15/imagesNew", "clean"),
    ("tcn_food4", "kaggle__bingolo__turkishcuisinenet/Food4/Food4/images", "all"),
    ("tcn_food4_clean", "kaggle__bingolo__turkishcuisinenet/Selected_Food4/imagesNew", "clean"),
    ("tcn_tf24_from102_clean", "kaggle__bingolo__turkishcuisinenet/Selected_Food24_from_TurkishFood102/TurkishFood_24", "clean"),
    ("dietapp", "kaggle__dietapp__turkish-food/Turkish Food", "all"),
    ("alpsahin", "alpsahin__Turkish-Food-Dataset-Combined/extracted", "all"),
]
FIELDS = ["path", "source", "subset", "class_raw", "bytes", "width", "height", "md5", "dhash", "phash", "ok"]


def work(item):
    rel, source, subset = item
    p = IMG / rel
    rec = {"path": rel, "source": source, "subset": subset, "class_raw": Path(rel).parent.name,
           "bytes": 0, "width": 0, "height": 0, "md5": "", "dhash": "", "phash": "", "ok": 0}
    try:
        import imagehash
        from PIL import Image

        b = p.read_bytes()
        rec["bytes"] = len(b)
        rec["md5"] = hashlib.md5(b).hexdigest()
        im = Image.open(io.BytesIO(b))
        rec["width"], rec["height"] = im.size
        try:
            im.draft("RGB", (256, 256))  # JPEG dosyasini kucuk cozer: cok daha hizli
        except Exception:
            pass
        im = im.convert("RGB")
        rec["dhash"] = str(imagehash.dhash(im))
        rec["phash"] = str(imagehash.phash(im))
        rec["ok"] = 1
    except Exception as e:
        rec["ok"] = 0
        rec["phash"] = f"ERR:{type(e).__name__}"
    return rec


def main() -> None:
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                done.add(r["path"])
    todo = []
    for source, root, subset in SOURCES:
        base = IMG / root
        if not base.is_dir():
            print(f"YOK {source}: {root}", flush=True)
            continue
        n = 0
        for f in base.rglob("*"):
            if f.suffix.lower() in EXTS and f.is_file():
                rel = f.relative_to(IMG).as_posix()
                n += 1
                if rel not in done:
                    todo.append((rel, source, subset))
        print(f"{source}: {n} dosya", flush=True)
    print(f"zaten islenmis: {len(done)} | islenecek: {len(todo)} | islem: {procs}", flush=True)
    new_file = not OUT.exists()
    with open(OUT, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        with Pool(procs) as pool:
            for i, rec in enumerate(pool.imap_unordered(work, todo, chunksize=128), 1):
                w.writerow(rec)
                if i % 20000 == 0:
                    fh.flush()
                    print(f"  {i}/{len(todo)}", flush=True)
    print("BITTI", flush=True)


if __name__ == "__main__":
    main()
