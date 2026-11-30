"""175K setinde OLMAYAN tarifleri diger setlerden ayiklar; 175K ile ayni semada yazar.

Kaynaklar: AnIl-c/yemek_tarifleri (nefisyemektarifleri, CC BY-NC) ve Ethosoft/Turkish-Recipe-Corpus (CC BY 4.0).
Tekillestirme anahtari: normalize baslik + ilk 3 malzeme. Sadece malzemesi (>=3) ve yapilisi olanlar alinir;
elenenler sebebiyle sayilir. LLM yok, sadece kural.
Cikti: data/processed/recipes_extra_not_in_175k.jsonl (+ ozet)
Kullanim: python -I scripts/build_extra_recipes.py
"""
import collections, json, re, sys
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "data/raw/recipes"; P = ROOT / "data/processed"
TR = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")

def norm(s):
    s = str(s).replace("İ", "i").replace("I", "ı").lower().translate(TR)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()

def ntitle(s):
    s = re.sub(r"\b(tarifi|nasil yapilir|videolu|video)\b", " ", norm(s))
    return re.sub(r"\s+", " ", s).strip()

def key(title, ings):
    return ntitle(title) + "|" + "|".join(norm(i) for i in list(ings)[:3])

def clean_title(t):
    t = re.sub(r"\((?:videolu|video(?:lu)? tarif)\)", "", str(t), flags=re.I)
    t = re.sub(r"\s+Tarifi\s*$", "", t.strip(), flags=re.I)
    return re.sub(r"\s+", " ", t).strip()

def lines(s):
    return [x.strip(" \t•●-") for x in str(s or "").split("\n") if x.strip(" \t•●-")]

seen = set()
for f in ("train", "validation", "test"):
    for line in open(R / f"mmkocak__turkish-recipes-175K/data/{f}.jsonl", encoding="utf-8"):
        o = json.loads(line); seen.add(key(o["title"], o["ingredients"]))
base = len(seen)
stats = collections.Counter(); out = []

def consider(src, lic, title, ings, steps, category=None, url=None, rating=None, votes=None):
    stats[src, "toplam"] += 1
    ings = [i for i in ings if i]; steps = [s for s in steps if s]
    if not str(title or "").strip(): stats[src, "elendi: baslik yok"] += 1; return
    if len(ings) < 3: stats[src, "elendi: <3 malzeme"] += 1; return
    if sum(len(s) for s in steps) < 40: stats[src, "elendi: yapilis yok/cok kisa"] += 1; return
    k = key(title, ings)
    if k in seen: stats[src, "elendi: 175K'da ya da onceki kaynakta var"] += 1; return
    seen.add(k); stats[src, "eklendi"] += 1
    out.append({"title": clean_title(title), "ingredients": ings, "instructions": steps, "category": category,
                "servings": None, "nutrition": None, "source": src, "license": lic, "url": url,
                "rating": rating, "votes": votes})

df = pd.read_parquet(R / "AnIl-c__yemek_tarifleri/data/train-00000-of-00001.parquet")
for r in df.itertuples(index=False):
    consider("AnIl-c/yemek_tarifleri", "CC BY-NC 4.0", r[0], lines(r[4]), lines(r[5]), None, r[6],
             None if pd.isna(r[1]) else float(r[1]), None if pd.isna(r[2]) else int(r[2]))

d = R / "Ethosoft__Turkish-Recipe-Corpus/structured"
df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))])
for r in df.itertuples(index=False):
    consider("Ethosoft/Turkish-Recipe-Corpus", "CC BY 4.0", r.recipe_name, [str(x).strip() for x in r.ingredients],
             [str(x).strip() for x in r.steps], r.category)

with open(P / "recipes_extra_not_in_175k.jsonl", "w", encoding="utf-8") as fh:
    for o in out: fh.write(json.dumps(o, ensure_ascii=False) + "\n")
print(f"175K anahtar: {base:,} | eklenen yeni tarif: {len(out):,} | birlesik toplam: {len(seen):,}")
rows = [{"kaynak": s, "durum": k, "adet": v} for (s, k), v in sorted(stats.items())]
pd.DataFrame(rows).to_csv(P / "recipes_extra_summary.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).to_string(index=False))
print("ornek:", json.dumps(out[0], ensure_ascii=False)[:600])
print("ornek:", json.dumps(out[-1], ensure_ascii=False)[:600])
