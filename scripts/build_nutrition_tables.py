"""Ham besin degeri kaynaklarini duz, temiz CSV tablolarina cevirir.

Ciktilar (data/processed/nutrition/):
  turkomp_foods.csv          TurKomp 645 gida, 100 g basina enerji + makrolar
  ingredients_tr_en.csv      Malzeme TR/EN adlari + 100 g basina besin (Kaggle mehmetuslu)
  foods_generic_467.csv      467 temel gida, 100 g basina (Kaggle berkebykkpr)
  dish_calories_curated.csv  Hazir yemek kalorileri + porsiyon gramlari (GitHub MYusufTOSUN, elle/LLM kurasyon)
  recipe_calories_175k.csv   175K setindeki kalori bilgisi olan tarifler (porsiyon basina kcal)
Kullanim: python -I scripts/build_nutrition_tables.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data" / "raw" / "nutrition"
R = ROOT / "data" / "raw" / "recipes"
OUT = ROOT / "data" / "processed" / "nutrition"
OUT.mkdir(parents=True, exist_ok=True)


def num(x):
    """'228 kalori', '12,5', 97 -> float; okunamazsa None."""
    if x is None:
        return None
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group(0).replace(",", ".")) if m else None


def turkomp() -> pd.DataFrame:
    df = pd.read_csv(N / "github__serdarildercaglar__turkomp" / "turkomp_gida_besinli_full.csv", low_memory=False)
    df = df.drop_duplicates("Kod")
    want = {
        ("Enerji", "kcal"): "kcal_100g",
        ("Su", "g"): "su_g",
        ("Protein", "g"): "protein_g",
        ("Yağ, toplam", "g"): "yag_g",
        ("Karbonhidrat", "g"): "karbonhidrat_g",
        ("Lif, toplam diyet", "g"): "lif_g",
        ("Tuz", "mg"): "tuz_mg",
        ("Sodyum, Na", "mg"): "sodyum_mg",
    }
    rows = []
    for _, r in df.iterrows():
        rec = {"kod": r["Kod"], "gida": r["Gıda"], "gruplar": r["Gruplar"], "link": r["Gıda Linki"]}
        try:
            comps = json.loads(r["Data"])
        except Exception:
            comps = []
        for c in comps:
            key = want.get((c.get("Bileşen"), c.get("Birim")))
            if key and key not in rec:
                rec[key] = c.get("Ortalama")
        rec["geleneksel"] = "Geleneksel" in str(r["Gruplar"])
        rows.append(rec)
    out = pd.DataFrame(rows).sort_values("gida")
    out.to_csv(OUT / "turkomp_foods.csv", index=False, encoding="utf-8-sig")
    return out


def ingredients_tr_en() -> pd.DataFrame:
    f = next((R / "kaggle__mehmetuslu__food-recipe-and-dataset-with-nutritional-values").glob("*.json"))
    j = json.load(open(f, encoding="utf-8"))
    rows = []
    for v in j["Ingredient"].values():
        rows.append({
            "malzeme_tr": (v.get("Turkish Name") or "").strip(),
            "malzeme_en": (v.get("English Name") or "").strip(),
            "olcu_g": num(v.get("Serving Size")),
            "kcal": num(v.get("Calorie")), "protein_g": num(v.get("Protein")), "yag_g": num(v.get("Fat")),
            "karbonhidrat_g": num(v.get("Carbohydrates")), "lif_g": num(v.get("Fiber")),
            "seker_g": num(v.get("Sugar")), "doymus_yag_g": num(v.get("Saturated Fat")),
            "sodyum_mg": num(v.get("Sodium")),
        })
    out = pd.DataFrame(rows).drop_duplicates("malzeme_tr").sort_values("malzeme_tr")
    out.to_csv(OUT / "ingredients_tr_en.csv", index=False, encoding="utf-8-sig")
    return out


def generic_467() -> pd.DataFrame:
    f = N / "kaggle__berkebykkpr__yemek-veri-tabani" / "Yemek_Veri_Tabani.csv"
    out = pd.read_csv(f)
    out.columns = ["gida", "porsiyon_g", "kcal", "yag_g", "karbonhidrat_g", "protein_g", "seker_g", "lif_g"]
    out.to_csv(OUT / "foods_generic_467.csv", index=False, encoding="utf-8-sig")
    return out


def curated_dishes() -> pd.DataFrame:
    j = json.load(open(N / "github__MYusufTOSUN__kalori" / "foods.json", encoding="utf-8"))
    rows = []
    for x in j["foods"]:
        if x.get("source") != "curated":
            continue
        p = x.get("per100g") or {}
        portions = x.get("portions") or []
        first = portions[0] if portions else {}
        rows.append({
            "id": x.get("id"), "ad": x.get("name"), "grup": x.get("group"),
            "kcal_100g": p.get("kcal"), "protein_g": p.get("prot"), "karbonhidrat_g": p.get("carb"),
            "yag_g": p.get("fat"), "lif_g": p.get("fiber"),
            "porsiyon_etiket": first.get("label"), "porsiyon_g": first.get("grams"),
            "kcal_porsiyon": round(p["kcal"] * first["grams"] / 100) if p.get("kcal") is not None and first.get("grams") else None,
            "diger_porsiyonlar": "; ".join(f"{q.get('label')}={q.get('grams')}g" for q in portions[1:]),
        })
    out = pd.DataFrame(rows).sort_values(["grup", "ad"])
    out.to_csv(OUT / "dish_calories_curated.csv", index=False, encoding="utf-8-sig")
    return out


def recipe_calories_175k() -> pd.DataFrame:
    rows = []
    d = R / "mmkocak__turkish-recipes-175K" / "data"
    for split in ("train", "validation", "test"):
        with open(d / f"{split}.jsonl", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                o = json.loads(line)
                n = o.get("nutrition")
                if not n:
                    continue
                rows.append({
                    "kaynak_satir": f"{split}:{i}", "baslik": o.get("title"), "kategori": o.get("category"),
                    "kisilik": num(o.get("servings")),
                    "kcal_porsiyon": num(n.get("calories") or n.get("kcal")),
                    "karbonhidrat_g": num(n.get("Karbonhidrat(g)")), "protein_g": num(n.get("Protein(g)")),
                    "yag_g": num(n.get("Yağ(g)")), "lif_g": num(n.get("Lif(g)")),
                    "tam_makro": "Protein(g)" in n,
                    "malzeme_sayisi": len(o.get("ingredients") or []),
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recipe_calories_175k.csv", index=False, encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    for name, fn in [("turkomp_foods", turkomp), ("ingredients_tr_en", ingredients_tr_en),
                     ("foods_generic_467", generic_467), ("dish_calories_curated", curated_dishes),
                     ("recipe_calories_175k", recipe_calories_175k)]:
        try:
            df = fn()
            print(f"OK  {name}: {len(df):,} satir | kolonlar: {list(df.columns)}")
            if "kcal_100g" in df:
                print("     kcal_100g dolu: %.1f%%" % (df["kcal_100g"].notna().mean() * 100))
            if name == "recipe_calories_175k":
                k = df["kcal_porsiyon"]
                print("     kcal/porsiyon ozet:", k.describe().round(0).to_dict(), "| tam makro:", int(df["tam_makro"].sum()))
            if name == "dish_calories_curated":
                print("     gruplar:", df["grup"].value_counts().head(30).to_dict())
        except Exception as e:
            print(f"ERR {name}: {type(e).__name__}: {e}")
