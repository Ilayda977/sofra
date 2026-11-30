"""Tarif veri setleri birbirinin kopyasi mi? 175K'ya gore ortusme oranlari.
Anahtar: normalize baslik + ilk 3 malzeme (ascii, kucuk harf, sadece harf/rakam)."""
import json, re, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data/raw/recipes"
TR = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")

def norm(s):
    s = str(s).replace("İ", "i").replace("I", "ı").lower().translate(TR)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def ntitle(s):
    s = norm(s)
    s = re.sub(r"\b(tarifi|nasil yapilir|videolu|video)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def key(title, ings):
    return ntitle(title) + "|" + "|".join(norm(i) for i in list(ings)[:3])

sets = {}
# 175K
t, k = set(), set()
for f in ("train", "validation", "test"):
    for line in open(R / f"mmkocak__turkish-recipes-175K/data/{f}.jsonl", encoding="utf-8"):
        o = json.loads(line); t.add(ntitle(o["title"])); k.add(key(o["title"], o["ingredients"]))
sets["mmkocak-175K"] = (t, k, 174975)

df = pd.read_parquet(R / "AnIl-c__yemek_tarifleri/data/train-00000-of-00001.parquet")
ings = df["Malzemeler"].fillna("").map(lambda s: [x for x in s.split("\n") if x.strip()])
sets["AnIl-c-102K (nefis)"] = (set(df["Yemek İsmi"].map(ntitle)), set(key(a, b) for a, b in zip(df["Yemek İsmi"], ings)), len(df))

d = R / "Ethosoft__Turkish-Recipe-Corpus/structured"
df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))])
sets["Ethosoft-75K"] = (set(df["recipe_name"].map(ntitle)), set(key(a, b) for a, b in zip(df["recipe_name"], df["ingredients"])), len(df))

df = pd.read_parquet(R / "SedatAl__Turkish_Recipe_v3/data/train-00000-of-00001.parquet")
sets["SedatAl-25K"] = (set(df["isim"].map(ntitle)), set(key(a, str(b).split(", ")) for a, b in zip(df["isim"], df["malzemeler"])), len(df))

df = pd.read_csv(R / "mertbozkurt__turkish-recipe/datav2.csv")
import ast
def lst(s):
    try: return ast.literal_eval(s)
    except Exception: return []
sets["mertbozkurt-5K"] = (set(df["Title"].map(ntitle)), set(key(a, lst(b)) for a, b in zip(df["Title"], df["Materials"])), len(df))

j = json.load(open(R / "104bit__turkish-recipe-dataset/recipes_groq_cleaned.json", encoding="utf-8"))
sets["104bit-3K"] = (set(ntitle(x["tarif_adi"]) for x in j), set(), len(j))

j = json.load(open(next((R / "kaggle__mehmetuslu__food-recipe-and-dataset-with-nutritional-values").glob("*.json")), encoding="utf-8"))
sets["mehmetuslu-685"] = (set(ntitle(x["Name"]) for x in j["Recipe"].values()), set(), len(j["Recipe"]))

j = json.load(open(R / "Uunan__turkish-cuisine-qa_raw/yemek_dataset_v3.json", encoding="utf-8"))
sets["Uunan-2.7K (yoresel)"] = (set(ntitle(x["isim"]) for x in j), set(), len(j))

df = pd.read_csv(R / "kaggle__ezgicinkilic__turkish-recipe-sharing-platform-dataset/recipes_anon.csv", usecols=["tarif_adi"])
sets["ezgicinkilic-800K (sadece baslik)"] = (set(df["tarif_adi"].map(ntitle)), set(), len(df))

bt, bk, _ = sets["mmkocak-175K"]
rows = []
for name, (t, k, n) in sets.items():
    rows.append({"veri_seti": name, "satir": n, "benzersiz_baslik": len(t),
                 "basligi_175Kda_olan_%": round(len(t & bt) / len(t) * 100, 1),
                 "baslik+3malzeme_175Kda_olan_%": round(len(k & bk) / len(k) * 100, 1) if k else None,
                 "175Kda_olmayan_baslik": len(t - bt)})
out = pd.DataFrame(rows)
print(out.to_string(index=False))
(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "data/processed/recipe_dataset_overlap.csv", index=False, encoding="utf-8-sig")
# AnIl-c vs Ethosoft
a = sets["AnIl-c-102K (nefis)"][1]; e = sets["Ethosoft-75K"][1]; s = sets["SedatAl-25K"][1]
print("Ethosoft anahtarlarinin AnIl-c'de olan %:", round(len(e & a) / len(e) * 100, 1))
print("SedatAl anahtarlarinin Ethosoft'ta olan %:", round(len(s & e) / len(s) * 100, 1))
print("Hepsinin birlesimi (baslik+3malzeme):", len(bk | a | e | s | sets["mertbozkurt-5K"][1]), "| 175K tek basina:", len(bk))
