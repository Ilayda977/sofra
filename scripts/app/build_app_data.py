"""Arayuzun okudugu verileri uretir (data/app/).

  catalog.json   yemek katalogu: kalori, makro, porsiyonlar, kaynak karsilastirmasi, ornek tarif, ornek gorseller
  dataset.json   veri seti ve hesap hattinin ozet sayilari ("Veri seti" sayfasi)
  recipes.db     tarif arama veritabani (SQLite + FTS5): tarif basina kalori ve malzeme dokumu
  thumbs/        sinif basina 4 ornek gorsel (siniflandiricinin en emin oldugu, yani en tipik gorseller)
Kullanim: python scripts/app/build_app_data.py [--no-thumbs] [--no-db]
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nefis.dishes import DISHES  # noqa: E402
from nefis.grok import usage_summary  # noqa: E402
from nefis.textnorm import fold  # noqa: E402

P = ROOT / "data" / "processed"
CAL = P / "calories"
V1 = ROOT / "data" / "dataset" / "v1"
APP = ROOT / "data" / "app"
IMG = ROOT / "data" / "raw" / "images"
MODEL = ROOT / "models" / "food_cls_v1"
TIP_AD = {"turk_yemegi": "Türk yemeği", "dunya_mutfagi": "Dünya mutfağı", "ham_gida_temel": "Meyve, sebze, temel ürün"}
N_THUMBS = 4


def load_json(p: Path, default=None):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def own_scores(images: pd.DataFrame) -> np.ndarray:
    """Her gorsel icin siniflandiricinin o gorselin KENDI sinifina verdigi olasilik (ne kadar "tipik" oldugunun olcusu)."""
    import torch

    ck = torch.load(MODEL / "head.pt", map_location="cpu", weights_only=True)
    X = torch.from_numpy(np.load(V1 / "features" / "siglip2_b16_224.npy").astype(np.float32))
    X = torch.nn.functional.normalize(X, dim=-1)
    W, b = ck["state_dict"]["weight"], ck["state_dict"]["bias"]
    cidx = {c: i for i, c in enumerate(ck["classes"])}
    own = np.zeros(len(images), dtype=np.float32)
    y = images.class_key.map(cidx).to_numpy()
    for s in range(0, len(X), 20000):
        p = ((X[s:s + 20000] @ W.T + b) * ck["scale"]).softmax(1).numpy()
        own[s:s + 20000] = p[np.arange(len(p)), y[s:s + 20000]]
    return own


def pick_thumbs(images: pd.DataFrame) -> dict[str, list[str]]:
    """Sinif basina en tipik gorseller: siniflandiricinin kendi sinifina en yuksek olasiligi verdigi, yeterince buyuk gorseller."""
    out: dict[str, list[str]] = {}
    for key, g0 in images.groupby("class_key"):
        g = g0[(g0[["width", "height"]].min(axis=1) >= 240) & ((g0.width / g0.height).between(0.7, 1.6))]
        if len(g) < 12:                                    # kucuk gorselli siniflar (TurkishFoods-25 kokenli): esigi gevset
            g = g0[(g0[["width", "height"]].min(axis=1) >= 150) & ((g0.width / g0.height).between(0.6, 1.9))]
        top = g.sort_values("own", ascending=False).head(40)
        out[key] = top.sample(min(N_THUMBS, len(top)), random_state=4).path.tolist()
    return out


def write_thumbs(picks: dict[str, list[str]]) -> dict[str, list[str]]:
    from PIL import Image, ImageOps

    tdir = APP / "thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for key, paths in picks.items():
        names = []
        for i, p in enumerate(paths):
            try:
                im = Image.open(IMG / p).convert("RGB")
                im = ImageOps.fit(im, (400, 400), Image.LANCZOS)
                name = f"{key}_{i}.jpg"
                im.save(tdir / name, "JPEG", quality=84)
                names.append(f"thumbs/{name}")
            except Exception:
                pass
        res[key] = names
    return res


MIXED_PLATE = "kaggle__pulfic__turkishfood/CombinedFood/images/burrito/737595.jpg"


def write_samples(images: pd.DataFrame) -> int:
    """Arayuzdeki "Ornekle dene" gorselleri: TEST bolumunden (model egitimde gormedi) tek yemekler + 4 tabakli bir sofra kolaji."""
    from PIL import Image

    sdir = APP / "samples"
    sdir.mkdir(parents=True, exist_ok=True)
    test = images[(images.split == "test") & (images[["width", "height"]].min(axis=1) >= 256) & ((images.width / images.height).between(0.8, 1.5))]
    out = []

    def pick(key: str, rank: int) -> Path:
        """Test bolumunden, modelin en emin oldugu (en tipik) gorsellerden `rank`. siradaki."""
        g = test[test.class_key == key].sort_values("own", ascending=False)
        return IMG / g.path.iloc[min(rank, len(g) - 1)]

    for key, rank in (("karniyarik", 0), ("lahmacun", 0), ("baklava", 0), ("menemen", 0)):
        try:
            im = Image.open(pick(key, rank)).convert("RGB")
            name = f"{key}.jpg"
            im.save(sdir / name, "JPEG", quality=90)
            out.append({"ad": DISHES[key].ad, "url": f"samples/{name}"})
        except Exception:
            pass
    try:                                               # ayni tabakta uc yemek, tabagin kenari tam gorunuyor: maske ve olcek ornegi (elle secildi)
        Image.open(IMG / MIXED_PLATE).convert("RGB").save(sdir / "karisik_tabak.jpg", "JPEG", quality=90)
        out.append({"ad": "Karışık tabak", "url": "samples/karisik_tabak.jpg"})
    except Exception:
        pass
    try:
        canvas = Image.new("RGB", (1100, 1100), (214, 200, 178))
        for key, (x, y) in zip(("mercimek_corbasi", "pirinc_pilavi", "kuru_fasulye", "coban_salatasi"), ((40, 40), (570, 60), (60, 580), (580, 570))):
            canvas.paste(Image.open(pick(key, 1)).convert("RGB").resize((480, 480), Image.LANCZOS), (x, y))
        canvas.save(sdir / "sofra.jpg", "JPEG", quality=88)
        out.append({"ad": "Sofra (4 tabak)", "url": "samples/sofra.jpg"})
    except Exception:
        pass
    (sdir / "samples.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return len(out)


def build_db(dish_of: dict[str, str]) -> dict:
    import pyarrow.parquet as pq

    db = APP / "recipes.db"
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE recipes (id TEXT PRIMARY KEY, title TEXT, source TEXT, category TEXT, servings REAL, kcal_serving REAL, total_kcal REAL,
            protein REAL, fat REAL, carb REAL, confidence TEXT, coverage REAL, n_lines INTEGER, site_kcal REAL, dish TEXT, url TEXT);
        CREATE TABLE lines (recipe_id TEXT, line_no INTEGER, raw TEXT, canonical TEXT, grams REAL, kcal REAL, method TEXT);
        CREATE VIRTUAL TABLE recipes_fts USING fts5(title, tokenize='unicode61');
    """)
    rec = pd.read_parquet(CAL / "recipe_calories.parquet")
    rec = rec[(rec.n_lines >= 3) & rec.title.str.len().between(3, 120)]
    rec["dish"] = rec.recipe_id.map(dish_of)
    rows = list(zip(rec.recipe_id, rec.title, rec.source, rec.category, rec.servings, rec.kcal_serving.round(0), rec.total_kcal.round(0),
                    rec.total_protein.round(1), rec.total_yag.round(1), rec.total_karb.round(1), rec.confidence, rec.coverage.round(3),
                    rec.n_lines, rec.site_kcal, rec.dish, rec.url))
    rows = [tuple(None if (isinstance(v, float) and v != v) else v for v in r) for r in rows]
    con.executemany("INSERT INTO recipes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.execute("INSERT INTO recipes_fts(rowid, title) SELECT rowid, '' FROM recipes WHERE 0")
    cur = con.execute("SELECT rowid, title FROM recipes")
    con.executemany("INSERT INTO recipes_fts(rowid, title) VALUES (?, ?)", [(rid, fold(t)) for rid, t in cur.fetchall()])
    keep = set(rec.recipe_id)
    lg = pq.read_table(CAL / "line_grams.parquet").to_pandas()
    pl = pq.read_table(CAL / "parsed_lines.parquet", columns=["recipe_id", "line_no", "raw", "kind"]).to_pandas()
    pl = pl[pl.kind == "ingredient"].reset_index(drop=True)
    assert len(pl) == len(lg), (len(pl), len(lg))
    lg["raw"] = pl.raw.to_numpy()
    del pl
    lg = lg[lg.recipe_id.isin(keep)]
    n_lines = 0
    for s in range(0, len(lg), 200_000):
        ch = lg.iloc[s:s + 200_000]
        data = list(zip(ch.recipe_id.astype(str), ch.line_no.astype(int), ch.raw, ch.canonical.astype(object).where(ch.canonical.notna(), None),
                        ch.grams.astype(float).round(1), ch.kcal.astype(float).round(1), ch.method.astype(str)))
        data = [tuple(None if (isinstance(v, float) and v != v) else v for v in r) for r in data]
        con.executemany("INSERT INTO lines VALUES (?,?,?,?,?,?,?)", data)
        n_lines += len(data)
    con.executescript("CREATE INDEX idx_lines ON lines(recipe_id); CREATE INDEX idx_dish ON recipes(dish);")
    con.commit()
    con.execute("VACUUM")
    con.close()
    return {"recipes": len(rows), "lines": n_lines, "mb": round(db.stat().st_size / 1e6, 1)}


def main() -> None:
    args = set(sys.argv[1:])
    APP.mkdir(parents=True, exist_ok=True)
    dishes = load_json(CAL / "dish_calories.json", [])
    images = pd.read_csv(V1 / "images.csv", keep_default_na=False)
    classes = pd.read_csv(V1 / "classes.csv", keep_default_na=False).set_index("class_key")
    metrics = load_json(MODEL / "metrics.json", {})
    per_class = pd.read_csv(MODEL / "per_class.csv").set_index("class_key") if (MODEL / "per_class.csv").exists() else None

    thumbs: dict[str, list[str]] = {}
    if "--no-thumbs" not in args and (MODEL / "head.pt").exists():
        images = images.assign(own=own_scores(images))
        thumbs = write_thumbs(pick_thumbs(images))
        print("ornek gorseller yazildi:", sum(len(v) for v in thumbs.values()), flush=True)
    else:
        for f in sorted((APP / "thumbs").glob("*.jpg")) if (APP / "thumbs").exists() else []:
            thumbs.setdefault(f.stem.rsplit("_", 1)[0], []).append(f"thumbs/{f.name}")

    if "--no-thumbs" not in args and "own" in images.columns:
        print("ornek (deneme) gorselleri:", write_samples(images), flush=True)

    catalog = []
    for o in dishes:
        key = o["key"]
        c = classes.loc[key] if key in classes.index else None
        o = dict(o)
        o["tip_ad"] = TIP_AD.get(o["tip"], o["tip"])
        o["gorsel"] = {"n": int(c["n"]) if c is not None else 0, "kutulu": int(c["with_box"]) if c is not None else 0,
                       "ornekler": thumbs.get(key, [])}
        if per_class is not None and key in per_class.index:
            o["model"] = {"recall": float(per_class.loc[key, "recall"]), "precision": float(per_class.loc[key, "precision"]),
                          "n_test": int(per_class.loc[key, "n_test"])}
        o["egitimde"] = c is not None
        catalog.append(o)
    catalog.sort(key=lambda x: fold(x["ad"]))
    (APP / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("katalog:", len(catalog), "yemek", flush=True)

    db_info = {}
    if "--no-db" not in args:
        dr = pd.read_parquet(CAL / "dish_recipes.parquet", columns=["recipe_id", "dish"]) if (CAL / "dish_recipes.parquet").exists() else pd.DataFrame(columns=["recipe_id", "dish"])
        db_info = build_db(dict(zip(dr.recipe_id, dr.dish)))
        print("tarif veritabani:", db_info, flush=True)
    elif (APP / "recipes.db").exists():
        con = sqlite3.connect(APP / "recipes.db")
        db_info = {"recipes": con.execute("SELECT count(*) FROM recipes").fetchone()[0], "lines": con.execute("SELECT count(*) FROM lines").fetchone()[0],
                   "mb": round((APP / "recipes.db").stat().st_size / 1e6, 1)}
        con.close()

    # ---- veri seti ozeti
    rec = pd.read_parquet(CAL / "recipe_calories.parquet", columns=["recipe_id", "source", "confidence", "coverage", "servings", "site_kcal", "n_lines"])
    tab = pd.read_csv(CAL / "ingredient_table.csv", keep_default_na=False)
    stats = load_json(V1 / "stats.json", {})
    lg_cov = None
    try:
        import pyarrow.parquet as pq
        g = pq.read_table(CAL / "line_grams.parquet", columns=["grams"]).column("grams").to_numpy(zero_copy_only=False)
        lg_cov = {"satir": int(len(g)), "grama_cevrilen": int(np.isfinite(g).sum())}
    except Exception:
        pass
    names = pd.read_csv(CAL / "ingredient_names.csv", usecols=["name", "count"], keep_default_na=False)
    usage = usage_summary()
    ds = {
        "tarif": {"toplam": int(len(rec)), "kaynak": rec.source.value_counts().to_dict(), "guven": rec.confidence.value_counts().to_dict(),
                  "kisi_sayisi_olan": int(rec.servings.notna().sum()), "sitede_kalorisi_olan": int(rec.site_kcal.notna().sum()),
                  "farkli_malzeme_adi": int(len(names)), "satir": lg_cov},
        "malzeme_tablosu": {"n": int(len(tab)), "kaynak": tab.kaynak.value_counts().to_dict(),
                            "kaynak_satir_payi": (tab.groupby("kaynak")["count"].sum() / tab["count"].sum() * 100).round(1).to_dict()},
        "dogrulama": load_json(CAL / "validation.json", {}),
        "yemek": {"n": len(catalog), "kaynak": pd.Series([o.get("kaynak") for o in catalog]).value_counts(dropna=False).to_dict(),
                  "guven": pd.Series([o.get("guven") for o in catalog]).value_counts().to_dict(),
                  "tip": pd.Series([o.get("tip") for o in catalog]).value_counts().to_dict()},
        "gorsel": stats,
        "siniflar": [{"key": k, "ad": DISHES[k].ad if k in DISHES else k, "tip": r.class_type, "n": int(r.n), "train": int(r.train), "val": int(r.val),
                      "test": int(r.test), "kutulu": int(r.with_box),
                      "recall": (float(per_class.loc[k, "recall"]) if per_class is not None and k in per_class.index else None)}
                     for k, r in classes.iterrows()],
        "model": {k: v for k, v in metrics.items() if k not in ("zero_shot",)},
        "veritabani": db_info,
        "llm": {"cagri": int(sum(v["calls"] for v in usage.values())), "token_girdi": int(sum(v["prompt_tokens"] for v in usage.values())),
                "token_cikti": int(sum(v["completion_tokens"] + v["reasoning_tokens"] for v in usage.values())),
                "usd_bildirilen": round(sum(v["usd_reported"] for v in usage.values()), 2),
                "usd_liste_fiyati": round(sum(v["usd_estimated"] for v in usage.values()), 2)},
    }
    (APP / "dataset.json").write_text(json.dumps(ds, ensure_ascii=False), encoding="utf-8")
    print("dataset.json yazildi | llm:", ds["llm"])


if __name__ == "__main__":
    main()
