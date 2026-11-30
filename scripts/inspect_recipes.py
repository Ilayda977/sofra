"""Indirilen tarif veri setlerine hizli bakis: satir sayisi, alanlar, doluluk, ornek."""
import collections
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data" / "raw" / "recipes"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 200, "display.max_colwidth", 90)


def filled(v) -> bool:
    if v is None:
        return False
    if isinstance(v, float) and v != v:
        return False
    if isinstance(v, (str, list, dict, tuple)) and len(v) == 0:
        return False
    try:
        import numpy as np
        if isinstance(v, np.ndarray) and v.size == 0:
            return False
    except Exception:
        pass
    return True


def summarize(name: str, df: pd.DataFrame, sample_cols=None) -> None:
    print(f"\n{'=' * 90}\n{name}: {len(df):,} satir, kolonlar={list(df.columns)}")
    for c in df.columns:
        fr = df[c].map(filled).mean()
        print(f"   {c:<24} doluluk %{fr * 100:5.1f}")
    row = df.iloc[1]
    for c in (sample_cols or df.columns):
        s = str(row[c])
        print(f"   ornek[{c}]: {s[:300]}")


def main() -> None:
    which = set(sys.argv[1:])

    if not which or "175k" in which:
        rows = []
        d = R / "mmkocak__turkish-recipes-175K" / "data"
        for f in ("train.jsonl", "validation.jsonl", "test.jsonl"):
            with open(d / f, encoding="utf-8") as fh:
                for line in fh:
                    o = json.loads(line)
                    o.pop("raw_text", None)
                    rows.append(o)
        df = pd.DataFrame(rows)
        summarize("mmkocak/turkish-recipes-175K", df)
        nk = collections.Counter()
        for n in df["nutrition"]:
            if isinstance(n, dict):
                nk.update(n.keys())
        print("   nutrition anahtarlari:", nk.most_common(15))
        print("   servings en sik:", df["servings"].value_counts().head(12).to_dict())
        print("   kategori sayisi:", df["category"].nunique(), "| en sik:", df["category"].value_counts().head(25).to_dict())
        print("   source:", df["source"].value_counts().to_dict())
        t = df["title"].str.strip().str.lower()
        print("   benzersiz baslik:", t.nunique(), "| tekrar eden baslik orani: %.1f%%" % ((1 - t.nunique() / len(t)) * 100))
        both = df["nutrition"].map(filled) & df["servings"].map(filled)
        print("   nutrition+servings birlikte dolu: %.1f%%" % (both.mean() * 100))
        print("   ornek nutrition:", [n for n in df["nutrition"] if isinstance(n, dict)][:3])

    if not which or "ethosoft" in which:
        d = R / "Ethosoft__Turkish-Recipe-Corpus" / "structured"
        df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))], ignore_index=True)
        summarize("Ethosoft/Turkish-Recipe-Corpus (structured)", df,
                  ["recipe_name", "ingredients", "category", "raw_ingredients"])
        print("   kategori:", df["category"].value_counts().head(20).to_dict())

    if not which or "anil" in which:
        df = pd.read_parquet(R / "AnIl-c__yemek_tarifleri" / "data" / "train-00000-of-00001.parquet")
        summarize("AnIl-c/yemek_tarifleri (nefisyemektarifleri.com)", df)
        print("   oy sayisi ozet:", df["Oy Sayısı"].describe().round(1).to_dict())

    if not which or "sedat" in which:
        df = pd.read_parquet(R / "SedatAl__Turkish_Recipe_v3" / "data" / "train-00000-of-00001.parquet")
        summarize("SedatAl/Turkish_Recipe_v3", df)
        print("   kac_kisilik:", df["kac_kisilik"].value_counts().head(10).to_dict())

    if not which or "uunan" in which:
        with open(R / "Uunan__turkish-cuisine-qa_raw" / "yemek_dataset_v3.json", encoding="utf-8") as fh:
            data = json.load(fh)
        print(f"\n{'=' * 90}\nUunan/turkish-cuisine-qa_raw: tip={type(data).__name__} n={len(data)}")
        first = data[0] if isinstance(data, list) else next(iter(data.items()))
        print("   ornek:", json.dumps(first, ensure_ascii=False)[:1500])

    if not which or "104bit" in which:
        with open(R / "104bit__turkish-recipe-dataset" / "recipes_groq_cleaned.json", encoding="utf-8") as fh:
            data = json.load(fh)
        print(f"\n{'=' * 90}\n104bit/turkish-recipe-dataset: tip={type(data).__name__} n={len(data)}")
        first = data[0] if isinstance(data, list) else next(iter(data.items()))
        print("   ornek:", json.dumps(first, ensure_ascii=False)[:1500])

    if not which or "mert" in which:
        df = pd.read_csv(R / "mertbozkurt__turkish-recipe" / "datav2.csv")
        summarize("mertbozkurt/turkish-recipe datav2.csv", df)

    if not which or "nypgd" in which:
        df = pd.read_parquet(R / "nypgd__nefis-yemek-tarifleri-dataset" / "data" / "train-00000-of-00001.parquet")
        summarize("nypgd/nefis-yemek-tarifleri-dataset", df)


if __name__ == "__main__":
    main()
