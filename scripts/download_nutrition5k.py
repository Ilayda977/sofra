"""Nutrition5k'den (Google, CC BY 4.0) gram tahminini olcmek icin gereken kadarini indirir.

Nutrition5k: bir kafeteryada 5 bin tabagin her malzemesi tartilarak kaydedilmis; tepeden RGB + derinlik fotograflari var.
Setin tamami ~180 GB (cogu yan aci videosu). Bu betik resmi depodan yalnizca sunlari alir:
  - metadata/ (tabak basina toplam gram, kalori, malzeme listesi) ve resmi egitim/test bolmeleri
  - secilen N tabagin tepeden fotografi (rgb.png) ve ham derinligi (depth_raw.png)

Kaynak: https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset/   (https://github.com/google-research-datasets/Nutrition5k)
Kullanim:  python -I scripts/download_nutrition5k.py [--n 200] [--split test] [--seed 5] [--no-depth]
Cikti:     data/raw/portion/nutrition5k/{metadata, dish_ids, imagery/realsense_overhead/dish_*/}, secim.csv
Tekrar calistirilabilir: var olan dosyalar yeniden indirilmez; --n buyutulurse yalnizca eksikler iner.
"""
import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "portion" / "nutrition5k"
BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
META = ["metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv", "metadata/ingredients_metadata.csv",
        "dish_ids/splits/rgb_train_ids.txt", "dish_ids/splits/rgb_test_ids.txt",
        "dish_ids/splits/depth_train_ids.txt", "dish_ids/splits/depth_test_ids.txt"]
UA = {"User-Agent": "dataset-research/1.0"}


def fetch(rel: str) -> tuple[str, int]:
    """Dosyayi indirir. (durum, bayt) dondurur; durum: var | ok | yok | hata."""
    dest = OUT / rel
    if dest.exists() and dest.stat().st_size > 0:
        return "var", dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(f"{BASE}/{rel}", timeout=90, headers=UA)
    except requests.RequestException:
        return "hata", 0
    if r.status_code == 404:
        return "yok", 0
    if r.status_code != 200:
        return "hata", 0
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return "ok", len(r.content)


def read_dishes() -> dict[str, dict]:
    """dish_id -> toplamlar ve malzemeler. Dosyada baslik satiri yok; satir uzunlugu malzeme sayisina gore degisir."""
    dishes = {}
    for name in ("dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"):
        with open(OUT / "metadata" / name, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if len(row) < 6:
                    continue
                ing = [{"ad": row[i + 1], "gram": float(row[i + 2] or 0), "kcal": float(row[i + 3] or 0)}
                       for i in range(6, len(row) - 6, 7) if row[i + 1]]
                dishes[row[0]] = {"kcal": float(row[1]), "gram": float(row[2]), "yag": float(row[3]), "karb": float(row[4]),
                                  "protein": float(row[5]), "malzemeler": ing}
    return dishes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--min-gram", type=float, default=1.0, help="bundan hafif tabaklar (bos tabak kayitlari) secilmez")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for rel in META:
        st, n = fetch(rel)
        print(f"  {st:4s} {rel}  {n / 1e3:.0f} KB", flush=True)
    dishes = read_dishes()
    ids = [x.strip() for x in (OUT / "dish_ids" / "splits" / f"rgb_{a.split}_ids.txt").read_text().split() if x.strip()]
    ids = [i for i in ids if i in dishes and dishes[i]["gram"] >= a.min_gram]
    print(f"{len(dishes)} tabak kaydi; rgb_{a.split} bolmesinde kullanilabilir {len(ids)} tabak")
    random.Random(a.seed).shuffle(ids)
    want = ids[:a.n]

    def one(did: str):
        st, n = fetch(f"imagery/realsense_overhead/{did}/rgb.png")
        m = 0
        if st in ("ok", "var") and not a.no_depth:
            _, m = fetch(f"imagery/realsense_overhead/{did}/depth_raw.png")
        return did, st, n + m

    got, total, missing = [], 0, 0
    with ThreadPoolExecutor(8) as ex:
        for k, (did, st, n) in enumerate(ex.map(one, want), 1):
            if st in ("ok", "var"):
                got.append(did)
                total += n
            else:
                missing += 1
            if k % 50 == 0:
                print(f"  {k}/{len(want)}  ({total / 1e6:.0f} MB)", flush=True)
    with open(OUT / "secim.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["dish_id", "gram", "kcal", "protein", "yag", "karb", "n_malzeme", "malzemeler"])
        for did in got:
            d = dishes[did]
            w.writerow([did, d["gram"], d["kcal"], d["protein"], d["yag"], d["karb"], len(d["malzemeler"]),
                        "; ".join(f'{i["ad"]} {i["gram"]:.0f} g' for i in d["malzemeler"])])
    print(f"{len(got)} tabak hazir ({total / 1e6:.0f} MB), {missing} tabagin tepeden fotografi yok -> {OUT}")


if __name__ == "__main__":
    main()
