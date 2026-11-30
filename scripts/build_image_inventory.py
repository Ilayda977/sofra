"""Tum yemek fotografi veri setlerinin sinif envanteri (hangi yemek, hangi sette, kac foto).

Zip'leri acmadan (merkezi dizinden) ve parquet'leri sadece etiket kolonundan okur; hizlidir.
Ciktilar (data/processed/images/):
  classes_by_dataset.csv   veri seti x sinif x foto sayisi (ham sinif adi + normalize anahtar)
  class_inventory.csv      normalize anahtar basina: toplam foto, hangi setlerde var
Kullanim: python -I scripts/build_image_inventory.py
"""
import collections
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "images"
OUT.mkdir(parents=True, exist_ok=True)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
TR = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")

# Ayni yemegin farkli setlerdeki yazimlarini tek anahtara baglar (elle; sinif listelerine bakilarak yazildi)
ALIASES = {
    "biber_dolma": "biber_dolmasi", "pilav": "pirinc_pilavi", "ispanak": "ispanak_yemegi",
    "kabak_mucver": "mucver", "sulu_kuru_fasulye_yemegi": "kuru_fasulye", "kuru_fasulye_yemegi": "kuru_fasulye",
    "canak_enginar": "enginar", "zeytinyagli_fasulye": "taze_fasulye", "hamsi": "hamsi_tava",
    "sulu_nohut_yemegi": "nohut_yemegi", "sulu_mercimek_yemegi": "mercimek_yemegi",
    "sulu_barbunya_yemegi": "barbunya", "sulu_bezelye_yemegi": "bezelye_yemegi",
    "sulu_patates_yemegi": "patates_yemegi", "sulu_bamya_yemegi": "bamya_yemegi",
    "french_fries": "patates_kizartmasi", "omelette": "omlet", "ice_cream": "dondurma",
    "chicken_wings": "tavuk_kanat", "steak": "biftek",
    "burger": "hamburger", "sosisli_sandvic": "hot_dog", "halka_corek": "donuts",
    "midye_dolmasi": "midye_dolma", "kiymali_boregi": "kiymali_borek", "peynirli_boregi": "peynirli_borek",
}


def norm(name: str) -> str:
    s = str(name).replace("İ", "i").replace("I", "ı").lower().translate(TR)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return ALIASES.get(s, s)


def from_zip(zpath: Path, dataset: str):
    """Sinif = gorsel dosyasinin bulundugu klasor. Alt-set = ondan onceki yol."""
    counts = collections.Counter()
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if not n.lower().endswith(IMG_EXT):
                continue
            parts = n.split("/")
            if len(parts) < 2:
                continue
            counts[("/".join(parts[:-2]), parts[-2])] += 1
    for (subset, cls), c in counts.items():
        yield {"veri_seti": dataset, "alt_set": subset, "sinif_ham": cls, "foto": c}


def from_hf_classlabel(d: Path, dataset: str):
    counts = collections.Counter()
    names = None
    for p in sorted((d / "data").glob("*.parquet")):
        pf = pq.ParquetFile(p)
        if names is None:
            meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
            names = meta["info"]["features"]["label"]["names"]
        split = p.name.split("-")[0]
        for v in pf.read(columns=["label"]).column("label").to_pylist():
            counts[(split, names[v])] += 1
    for (split, cls), c in counts.items():
        yield {"veri_seti": dataset, "alt_set": split, "sinif_ham": cls, "foto": c}


def from_hf_stringclass(d: Path, dataset: str):
    counts = collections.Counter()
    for p in sorted((d / "data").glob("*.parquet")):
        counts.update(pq.ParquetFile(p).read(columns=["class"]).column("class").to_pylist())
    for cls, c in counts.items():
        yield {"veri_seti": dataset, "alt_set": "train", "sinif_ham": cls, "foto": c}


def main() -> None:
    rows = []
    jobs = [
        ("zip", RAW / "_zips" / "kaggle__pulfic__turkishfood.zip", "TurkishDine (kaggle pulfic)"),
        ("zip", RAW / "_zips" / "kaggle__bingolo__turkishcuisinenet.zip", "TurkishCuisineNet (kaggle bingolo)"),
        ("zip", RAW / "_zips" / "kaggle__dietapp__turkish-food.zip", "Turkish Food (kaggle dietapp)"),
        ("hfcl", RAW / "images" / "yunusserhat__TurkishFoods-25", "TurkishFoods-25 (HF)"),
        ("hfcl", RAW / "images" / "yunusserhat__TurkishFoods-15", "TurkishFoods-15 (HF)"),
        ("hfstr", RAW / "images" / "alpsahin__Turkish-Food-Dataset-Combined", "alpsahin Combined bbox (HF)"),
    ]
    for kind, path, name in jobs:
        if not path.exists() or (kind == "zip" and not zipfile.is_zipfile(path)):
            print(f"YOK  {name} ({path.name}) - atlandi")
            continue
        try:
            got = list({"zip": from_zip, "hfcl": from_hf_classlabel, "hfstr": from_hf_stringclass}[kind](path, name))
            rows += got
            print(f"OK   {name}: {len({(r['alt_set'], r['sinif_ham']) for r in got})} (alt-set,sinif), {sum(r['foto'] for r in got):,} foto")
        except Exception as e:
            print(f"ERR  {name}: {type(e).__name__}: {e}")
    df = pd.DataFrame(rows)
    df["anahtar"] = df["sinif_ham"].map(norm)
    df.sort_values(["veri_seti", "alt_set", "anahtar"]).to_csv(OUT / "classes_by_dataset.csv", index=False, encoding="utf-8-sig")

    print("\nAlt-setler:")
    print(df.groupby(["veri_seti", "alt_set"]).agg(sinif=("anahtar", "nunique"), foto=("foto", "sum")).to_string())

    # veri seti basina sinif fotosu = alt-setler arasi en buyuk tek alt-set grubu degil, toplam (train/test bolunmeleri toplanir;
    # ayni setin 'temiz' kopyalari cift sayilmasin diye asagida veri seti bazinda MAX(alt-set koku) alinir)
    # HF setlerinde train/eval/test bolunmeleri toplanir; zip setlerinde her klasor ayri bir kopya/alt-set sayilir (en buyugu alinir)
    df["kok"] = [a if "kaggle" in v else "" for v, a in zip(df["veri_seti"], df["alt_set"])]
    per = df.groupby(["veri_seti", "kok", "anahtar"])["foto"].sum().reset_index()
    best = per.groupby(["veri_seti", "anahtar"])["foto"].max().reset_index()
    inv = best.pivot_table(index="anahtar", columns="veri_seti", values="foto", aggfunc="sum").fillna(0).astype(int)
    inv["set_sayisi"] = (inv > 0).sum(axis=1)
    inv["en_cok_foto_tek_sette"] = inv.drop(columns="set_sayisi").max(axis=1)
    inv = inv.sort_values(["set_sayisi", "en_cok_foto_tek_sette"], ascending=False)
    inv.to_csv(OUT / "class_inventory.csv", encoding="utf-8-sig")
    print(f"\nToplam benzersiz sinif anahtari: {len(inv)}")
    print(inv.to_string())


if __name__ == "__main__":
    main()
