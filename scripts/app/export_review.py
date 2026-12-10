"""Uzaktan inceleme icin duragan (sunucusuz) veri paketi uretir: data/review/

  index.html                 app/review/index.html kopyasi (sayfanin kendisi)
  data/yemekler.json         166 yemek: kalori, kaynak karsilastirmasi, porsiyonlar, tipik tarif (+ kucuk onizleme gorseli)
  data/tarif_dizin.json      pakete alinan tariflerin dizini (arama icin)
  data/tarifler/<grup>.json  tariflerin satir satir kalori dokumu (istenince yuklenir)
  data/malzemeler.json       kanonik malzeme tablosu: 100 g besin degeri + olcu gramlari + kaynak
  data/ozet.json             sayilar ve "once bunlara bak" listeleri
  img/<sinif>.jpg            sinif basina 4 ornek fotograf (yan yana serit)

Tarif secimi (yansiz ornek): her yemek sinifindan rastgele 32 kullanilabilir + 8 kullanilamayan (sorunlari gormek icin) tarif,
ayrica hicbir sinifa girmeyen tariflerden rastgele 1.500. Tohum sabit.
Kullanim: python scripts/app/export_review.py
"""
import base64
import io
import json
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nefis import grams as G  # noqa: E402
from nefis.dishes import COOK_GROUPS, DISHES  # noqa: E402

P = ROOT / "data" / "processed"
CAL = P / "calories"
APP = ROOT / "data" / "app"
OUT = ROOT / "data" / "review"
SEED = 20261130
PER_DISH_OK, PER_DISH_BAD, N_OTHER, OTHER_CHUNK = 32, 8, 1500, 500
METHOD_CODE = {"kutle": "g", "hacim": "h", "bardak": "b", "kasik": "k", "birim": "a", "sabit": "s", "not_birim": "n", "not_toplam": "n",
               "varsayilan": "v", "yaglama": "y", "bulama": "u", "haslama_suyu": "w", "un_tahmini": "t", "kizartma_yagi": "z"}
CONF = {"yuksek": "y", "orta": "o", "dusuk": "d"}
SRC = {"mmkocak-175K": "k", "AnIl-c/yemek_tarifleri": "n", "Ethosoft/Turkish-Recipe-Corpus": "e"}


_BAD = dict.fromkeys([0xFFFD] + [c for c in range(32) if c not in (9, 10, 13)] + list(range(0x7F, 0xA0)), None)


def scrub(o):
    """Metinlerdeki bozuk karakterleri (kaynak setlerden gelen U+FFFD ve kontrol karakterleri) atar."""
    if isinstance(o, str):
        return o.translate(_BAD)
    if isinstance(o, list):
        return [scrub(x) for x in o]
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items()}
    return o


def dump_lines(path: Path, records: list) -> int:
    """Tek bir JSON dizisi, satir basina bir kayit (elle okunabilir, fetch ile tek seferde yuklenir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) for r in scrub(records))
    path.write_text("[\n" + body + "\n]\n", encoding="utf-8")
    return path.stat().st_size


def clean(v, nd=1):
    if v is None or (isinstance(v, float) and v != v):
        return None
    if isinstance(v, (float, np.floating)):
        r = round(float(v), nd)
        return int(r) if nd == 0 or r == int(r) else r
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def fnum(v, nd=1):
    """Bos ya da sayi olmayan degeri None yapar."""
    try:
        return clean(float(v), nd)
    except (TypeError, ValueError):
        return None


def images(catalog: list) -> dict[str, str]:
    """Sinif basina 4 ornekli serit (img/<key>.jpg) ve liste icin 72 piksellik gomulu onizleme."""
    from PIL import Image

    (OUT / "img").mkdir(parents=True, exist_ok=True)
    tiny = {}
    for o in catalog:
        paths = [APP / p for p in (o.get("gorsel") or {}).get("ornekler", [])]
        paths = [p for p in paths if p.exists()][:4]
        if not paths:
            continue
        tiles = [Image.open(p).convert("RGB").resize((200, 200), Image.LANCZOS) for p in paths]
        strip = Image.new("RGB", (200 * len(tiles), 200), (240, 240, 236))
        for i, t in enumerate(tiles):
            strip.paste(t, (200 * i, 0))
        strip.save(OUT / "img" / f"{o['key']}.jpg", "JPEG", quality=70, optimize=True)
        buf = io.BytesIO()
        tiles[0].resize((72, 72), Image.LANCZOS).save(buf, "JPEG", quality=62, optimize=True)
        tiny[o["key"]] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return tiny


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data" / "tarifler").mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    catalog = json.loads((APP / "catalog.json").read_text(encoding="utf-8"))
    dataset = json.loads((APP / "dataset.json").read_text(encoding="utf-8"))

    # ---- gorseller + yemekler
    tiny = images(catalog)
    dishes = []
    for o in catalog:
        g = o.get("gorsel") or {}
        dishes.append({
            "key": o["key"], "ad": o["ad"], "tip": o["tip"], "tip_ad": o.get("tip_ad"), "grup": o["grup"], "grup_ad": o.get("grup_ad"),
            "genel": o.get("genel", False), "ust": o.get("ust"),
            "kcal": o.get("kcal_100g"), "p": o.get("protein_100g"), "y": o.get("yag_100g"), "k": o.get("karb_100g"), "lif": o.get("lif_100g"),
            "guven": o.get("guven"), "kaynak": o.get("kaynak"), "dayanak": o.get("dayanak"), "notlar": o.get("notlar", []),
            "porsiyonlar": o.get("porsiyonlar", []), "kcal_porsiyon": o.get("kcal_porsiyon"), "kaynaklar": o.get("kaynaklar", {}),
            "ornek_tarif": o.get("ornek_tarif"), "n_gorsel": g.get("n", 0), "n_kutulu": g.get("kutulu", 0), "model": o.get("model"),
            "serit": (OUT / "img" / f"{o['key']}.jpg").exists(), "t": tiny.get(o["key"]),
        })
    size = dump_lines(OUT / "data" / "yemekler.json", dishes)
    print(f"yemekler.json: {len(dishes)} yemek, {size / 1e3:.0f} KB", flush=True)

    # ---- tarif secimi
    dr = pd.read_parquet(CAL / "dish_recipes.parquet")
    rep = {o["key"]: (o.get("ornek_tarif") or {}).get("recipe_id") for o in catalog}
    chosen: dict[str, str] = {}                           # recipe_id -> parca adi
    for dish, d in dr.groupby("dish"):
        ok, bad = d[d.usable], d[~d.usable]
        ids = list(ok.recipe_id.iloc[rng.permutation(len(ok))[:PER_DISH_OK]]) + list(bad.recipe_id.iloc[rng.permutation(len(bad))[:PER_DISH_BAD]])
        if rep.get(dish) and rep[dish] not in ids:
            ids.append(rep[dish])
        for rid in ids:
            chosen[rid] = DISHES[dish].grup
    con = sqlite3.connect(APP / "recipes.db")
    con.row_factory = sqlite3.Row
    matched = set(dr.recipe_id)
    all_ids = pd.read_sql_query("SELECT id, confidence FROM recipes", con)
    rest = all_ids[~all_ids.id.isin(matched)]
    other = rest.id.iloc[rng.permutation(len(rest))[:N_OTHER]].tolist()
    for i, rid in enumerate(other):
        chosen[rid] = f"diger{i // OTHER_CHUNK + 1}"
    extra = dr.set_index("recipe_id")[["dish", "kcal_100g", "usable"]]

    index, chunks = [], {}
    ids = list(chosen)
    for s in range(0, len(ids), 800):
        part = ids[s:s + 800]
        qm = ",".join("?" * len(part))
        recs = {r["id"]: r for r in con.execute(f"SELECT * FROM recipes WHERE id IN ({qm})", part)}
        lines: dict[str, list] = {}
        for r in con.execute(f"SELECT recipe_id, raw, canonical, grams, kcal, method FROM lines WHERE recipe_id IN ({qm}) ORDER BY rowid", part):
            lines.setdefault(r["recipe_id"], []).append([r["raw"], r["canonical"], clean(r["grams"]), clean(r["kcal"], 0), METHOD_CODE.get(r["method"], "")])
        for rid in part:
            r = recs.get(rid)
            if r is None:
                continue
            ex = extra.loc[rid] if rid in extra.index else None
            chunk = chosen[rid]
            index.append([rid, r["title"], (ex["dish"] if ex is not None else ""), clean(r["servings"], 0), clean(r["kcal_serving"], 0),
                          clean(r["total_kcal"], 0), CONF.get(r["confidence"], "d"), SRC.get(r["source"], "?"), chunk,
                          clean(ex["kcal_100g"], 0) if ex is not None else None, clean(r["site_kcal"], 0), int(r["n_lines"] or 0)])
            chunks.setdefault(chunk, []).append({"id": rid, "p": clean(r["protein"], 0), "c": clean(r["carb"], 0), "f": clean(r["fat"], 0),
                                                "kat": r["category"], "l": lines.get(rid, [])})
    con.close()
    index.sort(key=lambda x: (x[2] or "~", x[1]))
    size = dump_lines(OUT / "data" / "tarif_dizin.json", index)
    total = 0
    for name, recs in chunks.items():
        total += dump_lines(OUT / "data" / "tarifler" / f"{name}.json", recs)
    print(f"tarif: {len(index)} (sinifli {sum(1 for x in index if x[2])}, diger {sum(1 for x in index if not x[2])}) | dizin {size / 1e3:.0f} KB | "
          f"{len(chunks)} parca, {total / 1e6:.1f} MB", flush=True)

    # ---- malzemeler
    tab = pd.read_csv(CAL / "ingredient_table.csv", keep_default_na=False)
    unit_cols = [c for c in tab.columns if c.startswith("g_")]
    ing = []
    for r in tab.to_dict("records"):
        ov = G.MANUAL_OVERRIDES.get(r["canonical"], {})
        rec = {"ad": r["canonical"], "n": int(r["count"]), "tur": r["tur"], "kcal": fnum(r["kcal"]) or 0, "p": fnum(r["protein"]),
               "y": fnum(r["yag"]), "k": fnum(r["karb"]), "lif": fnum(r["lif"]), "kaynak": r["kaynak"],
               "model_kcal": fnum(r["llm_kcal"]), "tk_kcal": fnum(r["tk_kcal"]), "tk_ad": r["tk_ad"] or None, "yk_kcal": fnum(r["yk_kcal"]),
               "varsayilan": fnum(r["varsayilan_g"]), "su_cekme": fnum(r["su_cekme"]),
               "bayrak": [b for b in str(r["bayraklar"]).split(";") if b], "birimler": r.get("birimler", ""), "adlar": r.get("ornek_adlar", ""),
               "elle": sorted(ov)}
        for c in unit_cols:
            v = fnum(ov.get(c, r[c]))
            if v:
                rec[c[2:]] = v
        ing.append(rec)
    size = dump_lines(OUT / "data" / "malzemeler.json", ing)
    print(f"malzemeler.json: {len(ing)} malzeme, {size / 1e3:.0f} KB", flush=True)

    # ---- ozet + inceleme listeleri
    unres = pd.read_csv(CAL / "unresolved_names.csv", keep_default_na=False)
    dc = pd.read_csv(CAL / "dish_calories.csv")
    spread = []
    for o in catalog:
        vals = {k: v.get("kcal") for k, v in (o.get("kaynaklar") or {}).items() if v.get("kcal") and k != "tarif_model_ort"}
        if len(vals) >= 2:
            lo, hi = min(vals.values()), max(vals.values())
            if lo > 0 and hi / lo >= 1.4:
                spread.append({"key": o["key"], "ad": o["ad"], "en_dusuk": lo, "en_yuksek": hi, "oran": round(hi / lo, 2), "kullanilan": o.get("kcal_100g")})
    spread.sort(key=lambda x: -x["oran"])
    ozet = {
        "tarih": "2026-11-30", "sayilar": dataset,
        "secim": {"sinif_basi_kullanilabilir": PER_DISH_OK, "sinif_basi_kullanilamayan": PER_DISH_BAD, "diger": N_OTHER,
                  "paketteki_tarif": len(index), "toplam_tarif": int(dataset.get("tarif", {}).get("toplam", 0))},
        "dusuk_guven": [{"key": o["key"], "ad": o["ad"], "kcal": o.get("kcal_100g"), "dayanak": o.get("dayanak")} for o in catalog if o.get("guven") == "dusuk"],
        "celisen": spread[:25],
        "cozulmeyen": [{"ad": r["name"], "neden": r["neden"], "satir": int(r["satir"])} for r in unres.head(60).to_dict("records")],
        "bayrakli_malzeme": sorted([{"ad": x["ad"], "n": x["n"], "bayrak": x["bayrak"], "kcal": x["kcal"], "tk_kcal": x["tk_kcal"], "model_kcal": x["model_kcal"]}
                                    for x in ing if "turkomp_uyusmuyor" in x["bayrak"] or "makro_kcal_tutarsiz" in x["bayrak"]], key=lambda x: -x["n"])[:40],
        "gruplar": {k: v for k, v in COOK_GROUPS.items()},
        "yontem_kodlari": {v: k for k, v in METHOD_CODE.items() if k != "not_toplam"},
        "tarif_sayisi_sinif": {r.key: int(r.tarif_n) for r in dc.itertuples() if r.tarif_n == r.tarif_n},
    }
    (OUT / "data" / "ozet.json").write_text(json.dumps(scrub(ozet), ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")

    # ---- sayfa + yerel onizleme sarmalayicisi (yayimlanan dosya index.html; _onizleme.html yalnizca yerelde bakmak icin)
    page = (ROOT / "app" / "review" / "index.html").read_text(encoding="utf-8")
    (OUT / "index.html").write_text(page, encoding="utf-8")
    (OUT / "_onizleme.html").write_text(
        '<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        "<style>:root{color-scheme:light;padding:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px)}body{margin:0;font:14px system-ui,sans-serif}"
        "img{max-width:100%}[hidden]{display:none!important}</style></head><body>" + page + "</body></html>", encoding="utf-8")
    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file() and p.name not in ("index.html", "_onizleme.html"))
    (OUT.parent / "review_files.json").write_text(json.dumps([{"path": f} for f in files]), encoding="utf-8")
    tot = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"toplam: {len(files) + 1} dosya, {tot / 1e6:.1f} MB | en buyuk: " +
          ", ".join(f"{p.name} {p.stat().st_size / 1e3:.0f}KB" for p in sorted(OUT.rglob('*.json'), key=lambda p: -p.stat().st_size)[:4]))


if __name__ == "__main__":
    main()
