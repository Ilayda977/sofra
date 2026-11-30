"""Adim 1: tum tariflerin malzeme satirlarini ayristir.

Girdi : data/raw/recipes/mmkocak__turkish-recipes-175K/data/*.jsonl  (+ data/processed/recipes_extra_not_in_175k.jsonl)
Cikti : data/processed/calories/recipes_index.parquet   tarif basina bir satir (baslik, kisi sayisi, sitenin kalorisi...)
        data/processed/calories/parsed_lines.parquet    malzeme basina bir satir (miktar, birim, ad...)
        data/processed/calories/ingredient_names.csv    malzeme adlarinin siklik tablosu (LLM eslemesinin girdisi)
Akis halinde okur (bellek dostu). Kullanim: python -I scripts/calories/01_parse_recipes.py
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nefis.ingredients import parse_line  # noqa: E402

RAW = ROOT / "data" / "raw" / "recipes"
P = ROOT / "data" / "processed"
OUT = P / "calories"
OUT.mkdir(parents=True, exist_ok=True)

LINE_COLS = ["recipe_id", "line_no", "raw", "kind", "qty", "unit", "unit_explicit", "size", "heaped", "adjust", "name",
             "note_amount", "note_unit", "vague", "purpose"]
LINE_SCHEMA = pa.schema([
    ("recipe_id", pa.string()), ("line_no", pa.int16()), ("raw", pa.string()), ("kind", pa.string()),
    ("qty", pa.float32()), ("unit", pa.string()), ("unit_explicit", pa.bool_()), ("size", pa.string()),
    ("heaped", pa.string()), ("adjust", pa.float32()), ("name", pa.string()), ("note_amount", pa.float32()),
    ("note_unit", pa.string()), ("vague", pa.string()), ("purpose", pa.string()),
])


def num(x):
    if x is None:
        return None
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group(0).replace(",", ".")) if m else None


def recipes():
    d = RAW / "mmkocak__turkish-recipes-175K" / "data"
    for split in ("train", "validation", "test"):
        with open(d / f"{split}.jsonl", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                o = json.loads(line)
                n = o.get("nutrition") or {}
                yield {
                    "recipe_id": f"k175:{split}:{i}", "source": "mmkocak-175K", "title": o.get("title") or "",
                    "category": o.get("category"), "servings": num(o.get("servings")),
                    "site_kcal": num(n.get("calories") or n.get("kcal")) if n else None,
                    "site_protein": num(n.get("Protein(g)")) if n else None, "site_fat": num(n.get("Yağ(g)")) if n else None,
                    "site_carb": num(n.get("Karbonhidrat(g)")) if n else None,
                    "rating": None, "votes": None, "url": None, "license": "Apache-2.0",
                }, o.get("ingredients") or []
    extra = P / "recipes_extra_not_in_175k.jsonl"
    if extra.exists():
        with open(extra, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                o = json.loads(line)
                yield {
                    "recipe_id": f"extra:{i}", "source": o.get("source"), "title": o.get("title") or "",
                    "category": o.get("category"), "servings": None, "site_kcal": None, "site_protein": None,
                    "site_fat": None, "site_carb": None, "rating": o.get("rating"), "votes": o.get("votes"),
                    "url": o.get("url"), "license": o.get("license"),
                }, o.get("ingredients") or []


def main() -> None:
    writer = pq.ParquetWriter(OUT / "parsed_lines.parquet", LINE_SCHEMA, compression="zstd")
    buf: list[tuple] = []
    index_rows = []
    name_count = collections.Counter()
    name_recipes = collections.Counter()
    name_units: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    name_example: dict[str, str] = {}
    stats = collections.Counter()

    def flush():
        if not buf:
            return
        cols = list(zip(*buf))
        writer.write_table(pa.Table.from_arrays([pa.array(c, type=f.type) for c, f in zip(cols, LINE_SCHEMA)], schema=LINE_SCHEMA))
        buf.clear()

    for n_rec, (meta, ings) in enumerate(recipes(), 1):
        seen = set()
        n_ing = 0
        for line_no, raw in enumerate(ings):
            for p in parse_line(str(raw)):
                stats["kind:" + p.kind] += 1
                if p.kind != "ingredient":
                    continue
                n_ing += 1
                stats["qty_var" if p.qty is not None else "qty_yok"] += 1
                if p.unit:
                    stats["unit:" + p.unit] += 1
                if p.vague:
                    stats["vague:" + p.vague] += 1
                if p.note_amount is not None:
                    stats["parantezde_gram_ml"] += 1
                buf.append((meta["recipe_id"], line_no, p.raw[:300], p.kind, p.qty, p.unit, p.unit_explicit, p.size, p.heaped,
                            p.adjust, p.name[:120], p.note_amount, p.note_unit, p.vague, p.purpose))
                if p.name:
                    name_count[p.name] += 1
                    name_units[p.name][p.unit or "-"] += 1
                    name_example.setdefault(p.name, p.raw[:120])
                    seen.add(p.name)
        for nm in seen:
            name_recipes[nm] += 1
        meta["n_ingredients"] = n_ing
        index_rows.append(meta)
        if len(buf) >= 200_000:
            flush()
        if n_rec % 50_000 == 0:
            print(f"  {n_rec:,} tarif", flush=True)
    flush()
    writer.close()

    idx = pd.DataFrame(index_rows)
    idx.to_parquet(OUT / "recipes_index.parquet", index=False)

    total = sum(name_count.values())
    rows = []
    cum = 0
    for rank, (nm, c) in enumerate(name_count.most_common(), 1):
        cum += c
        units = name_units[nm].most_common(4)
        rows.append({"rank": rank, "name": nm, "count": c, "n_recipes": name_recipes[nm], "cum_share": round(cum / total, 5),
                     "units": "; ".join(f"{u}={k}" for u, k in units), "example": name_example.get(nm, "")})
    names = pd.DataFrame(rows)
    names.to_csv(OUT / "ingredient_names.csv", index=False, encoding="utf-8-sig")

    n_lines = stats["kind:ingredient"]
    print(f"\ntarif: {len(idx):,} | malzeme satiri: {n_lines:,} | baslik satiri: {stats['kind:header']:,} | bos: {stats['kind:empty']:,}")
    print(f"miktari okunan: {stats['qty_var']:,} (%{stats['qty_var'] / n_lines * 100:.1f}) | miktarsiz: {stats['qty_yok']:,} (%{stats['qty_yok'] / n_lines * 100:.1f})")
    print("birimler:", {k[5:]: v for k, v in stats.most_common() if k.startswith("unit:")})
    print("belirsiz:", {k[6:]: v for k, v in stats.items() if k.startswith("vague:")})
    print("parantezde acik gram/ml:", stats["parantezde_gram_ml"])
    print(f"farkli malzeme adi: {len(names):,}")
    for n in (200, 500, 1000, 2000, 3000, 5000, 10000, 20000):
        if n <= len(names):
            print(f"  ilk {n:>6} ad -> satirlarin %{names['cum_share'].iloc[n - 1] * 100:.1f}'i")
    print("\nilk 80 ad:", ", ".join(f"{r.name_}({r.count})" for r in names.head(80).rename(columns={"name": "name_"}).itertuples()))


if __name__ == "__main__":
    main()
