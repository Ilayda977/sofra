"""Besin degeri kaynaklarina ve kucuk Kaggle setlerine hizli bakis."""
import json, sys, zipfile, io, collections
from pathlib import Path
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220, "display.max_colwidth", 70, "display.max_columns", 30)
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/raw/nutrition"; R = ROOT / "data/raw/recipes"

print("=== serdarildercaglar turkomp full csv")
df = pd.read_csv(N / "github__serdarildercaglar__turkomp/turkomp_gida_besinli_full.csv", low_memory=False)
print(df.shape); print(list(df.columns)[:40]); print(df.head(3).T.head(40))
df2 = pd.read_csv(N / "github__serdarildercaglar__turkomp/turkomp_gida_listesi.csv")
print("liste:", df2.shape, list(df2.columns)); print(df2.head(5))

print("\n=== MYusufTOSUN kalori foods.json")
foods = json.load(open(N / "github__MYusufTOSUN__kalori/foods.json", encoding="utf-8"))
items = foods if isinstance(foods, list) else foods.get("foods", foods)
print(type(foods).__name__, len(items))
if isinstance(foods, dict): print("keys:", list(foods.keys())[:10])
lst = items if isinstance(items, list) else list(items.values())
print(json.dumps(lst[0], ensure_ascii=False)[:600])
print(json.dumps(lst[len(lst)//2], ensure_ascii=False)[:600])
c = collections.Counter(); s = collections.Counter()
for x in lst:
    if isinstance(x, dict):
        c[str(x.get("category") or x.get("kategori") or x.get("cat"))] += 1; s[str(x.get("source") or x.get("kaynak") or x.get("src"))] += 1
print("kategori:", c.most_common(25)); print("kaynak:", s.most_common(10))
cur = json.load(open(N / "github__MYusufTOSUN__kalori/corbalar-anayemekler.json", encoding="utf-8"))
cl = cur if isinstance(cur, list) else list(cur.values())[0]
print("curated n:", len(cl)); print(json.dumps(cl[:3], ensure_ascii=False)[:900])
print("turkomp.jsonl ilk satir:", open(N / "github__MYusufTOSUN__kalori/turkomp.jsonl", encoding="utf-8").readline()[:700])
print("README:", open(N / "github__MYusufTOSUN__kalori/README.md", encoding="utf-8").read()[:1600])

print("\n=== USDA SR Legacy")
with zipfile.ZipFile(N / "usda_fdc/sr_legacy_csv.zip") as z:
    for i in z.infolist(): print("  ", i.filename, i.file_size)

print("\n=== Kaggle kucuk setler")
for d in sorted(list(R.glob("kaggle__*")) + list(N.glob("kaggle__*"))):
    print("\n---", d.name)
    for f in sorted(d.rglob("*")):
        if not f.is_file(): continue
        print("  dosya:", f.relative_to(d), f"{f.stat().st_size/1e6:.2f}MB")
        try:
            if f.suffix == ".csv":
                try: x = pd.read_csv(f, low_memory=False)
                except UnicodeDecodeError: x = pd.read_csv(f, low_memory=False, encoding="cp1254")
                print("  ", x.shape, list(x.columns)); print(x.head(4).to_string()[:1500])
            elif f.suffix == ".json":
                j = json.load(open(f, encoding="utf-8"))
                l = j if isinstance(j, list) else list(j.values())
                print("  ", type(j).__name__, len(j), (list(j.keys())[:8] if isinstance(j, dict) else ""))
                print("  ", json.dumps(l[0], ensure_ascii=False)[:1400])
        except Exception as e:
            print("   ERR", type(e).__name__, e)
