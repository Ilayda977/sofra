"""Sofra: fotograftan yemek tanima ve kalori arayuzunun sunucusu.

Calistirma (proje kokunden):
    python -m uvicorn app.server:app --port 8765
Sonra tarayicida http://localhost:8765
Veriler data/app/ altindan okunur (scripts/app/build_app_data.py uretir); dosyalar yenilenince sunucu kendiliginden yeniden yukler.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nefis import recognize  # noqa: E402
from nefis.config import load_xai_key  # noqa: E402
from nefis.grok import MODEL_FAST, MODEL_VISION, GrokError  # noqa: E402
from nefis.textnorm import fold  # noqa: E402

APP_DATA = ROOT / "data" / "app"
WEB = ROOT / "app" / "web"
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="Sofra", docs_url="/api/docs", redoc_url=None)
_cache: dict[str, tuple[float, object]] = {}


def _load(name: str, default):
    """JSON dosyasini okur; dosya degismediyse bellekteki kopyayi verir."""
    p = APP_DATA / name
    if not p.exists():
        return default
    m = p.stat().st_mtime
    hit = _cache.get(name)
    if hit and hit[0] == m:
        return hit[1]
    data = json.loads(p.read_text(encoding="utf-8"))
    _cache[name] = (m, data)
    return data


def catalog() -> list[dict]:
    return _load("catalog.json", [])


def catalog_by_key() -> dict[str, dict]:
    cat = catalog()
    hit = _cache.get("_by_key")
    if hit and hit[0] == id(cat):
        return hit[1]  # type: ignore[return-value]
    by = {o["key"]: o for o in cat}
    _cache["_by_key"] = (id(cat), by)
    return by


def db() -> sqlite3.Connection:
    p = APP_DATA / "recipes.db"
    if not p.exists():
        raise HTTPException(503, "Tarif veritabanı henüz üretilmemiş (scripts/app/build_app_data.py).")
    con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


LIGHT = ("key", "ad", "tip", "tip_ad", "grup_ad", "kcal_100g", "protein_100g", "yag_100g", "karb_100g", "lif_100g", "guven", "kaynak",
         "porsiyonlar", "kcal_porsiyon", "genel", "egitimde")


@app.get("/api/health")
def health():
    return {"grok": bool(load_xai_key()), "yerel": recognize.local_available(), "katalog": len(catalog()),
            "tarif_db": (APP_DATA / "recipes.db").exists(), "ornekler": _load("samples/samples.json", []),
            "motorlar": [{"id": "grok", "ad": "Grok (ayrıntılı)", "aciklama": "Birden çok yemeği ve sofrayı ayırır. 10–60 sn sürebilir.", "model": MODEL_VISION},
                         {"id": "grok_hizli", "ad": "Grok (hızlı)", "aciklama": "Birkaç saniyede sonuç; benzer yemekleri karıştırabilir.", "model": MODEL_FAST},
                         {"id": "yerel", "ad": "Yerel model", "aciklama": "Bu projede eğitilen sınıflandırıcı. Fotoğrafı tek yemek sayar, internet gerekmez.", "model": "SigLIP2 + doğrusal katman"}]}


@app.get("/api/catalog")
def api_catalog():
    out = []
    for o in catalog():
        r = {k: o.get(k) for k in LIGHT}
        g = o.get("gorsel") or {}
        r["gorsel"] = (g.get("ornekler") or [None])[0]
        r["n_gorsel"] = g.get("n", 0)
        r["n_tarif"] = ((o.get("kaynaklar") or {}).get("tarif") or {}).get("n", 0)
        out.append(r)
    return out


@app.get("/api/foods/{key}")
def api_food(key: str):
    o = catalog_by_key().get(key)
    if not o:
        raise HTTPException(404, "Böyle bir yemek yok.")
    return o


@app.get("/api/dataset")
def api_dataset():
    return _load("dataset.json", {})


def _fts_query(q: str) -> str:
    toks = [t for t in fold(q).split() if t]
    if not toks:
        return ""
    return " ".join(f'"{t}"' for t in toks[:-1]) + (" " if len(toks) > 1 else "") + f'"{toks[-1]}"*'


@app.get("/api/recipes/search")
def api_recipe_search(q: str = Query("", max_length=80), dish: str = Query("", max_length=60), limit: int = Query(30, ge=1, le=100)):
    con = db()
    try:
        cols = "r.id, r.title, r.source, r.servings, r.kcal_serving, r.total_kcal, r.confidence, r.n_lines, r.site_kcal, r.dish"
        rank = "CASE r.confidence WHEN 'yuksek' THEN 0 WHEN 'orta' THEN 1 ELSE 2 END"
        match = _fts_query(q)
        if match:
            sql = (f"SELECT {cols} FROM recipes_fts f JOIN recipes r ON r.rowid = f.rowid WHERE recipes_fts MATCH ? "
                   + ("AND r.dish = ? " if dish else "") + f"ORDER BY {rank}, bm25(recipes_fts), length(r.title) LIMIT ?")
            args = [match] + ([dish] if dish else []) + [limit]
        elif dish:
            sql = f"SELECT {cols} FROM recipes r WHERE r.dish = ? ORDER BY {rank}, r.n_lines DESC LIMIT ?"
            args = [dish, limit]
        else:
            return []
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    except sqlite3.OperationalError as e:
        raise HTTPException(400, f"Arama yapılamadı: {e}") from e
    finally:
        con.close()


@app.get("/api/recipes/{rid:path}")
def api_recipe(rid: str):
    con = db()
    try:
        r = con.execute("SELECT * FROM recipes WHERE id = ?", [rid]).fetchone()
        if not r:
            raise HTTPException(404, "Tarif bulunamadı.")
        lines = [dict(x) for x in con.execute("SELECT line_no, raw, canonical, grams, kcal, method FROM lines WHERE recipe_id = ? ORDER BY rowid", [rid])]
        return {**dict(r), "lines": lines}
    finally:
        con.close()


@app.post("/api/analyze")
def api_analyze(image: UploadFile = File(...), engine: str = Form("grok")):
    data = image.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Fotoğraf çok büyük (en fazla 15 MB).")
    try:
        jpeg, w, h = recognize.prepare_image(data)
    except Exception as e:
        raise HTTPException(400, "Bu dosya bir fotoğraf olarak açılamadı.") from e
    t0 = time.time()
    try:
        if engine in ("grok", "grok_hizli"):
            if not load_xai_key():
                raise HTTPException(400, "Grok anahtarı bulunamadı. Proje klasöründeki .env.txt dosyasına anahtarı koyun ya da Yerel modeli seçin.")
            res = recognize.analyze_grok(jpeg, model=MODEL_VISION if engine == "grok" else MODEL_FAST)
            res["engine"] = engine
            try:
                res = recognize.refine_with_local(jpeg, res)
            except Exception as e:                      # ikinci gorus alinamazsa sonucu bozma
                res["warning"] = f"Yerel model ikinci görüş veremedi: {type(e).__name__}"
        elif engine == "yerel":
            if not recognize.local_available():
                raise HTTPException(400, "Yerel model henüz eğitilmemiş (scripts/model/train_linear_probe.py).")
            res = recognize.analyze_local(jpeg)
        else:
            raise HTTPException(400, "Bilinmeyen tanıma motoru.")
    except GrokError as e:
        raise HTTPException(502, f"Grok yanıt vermedi: {e}") from e
    res["image"] = {"width": w, "height": h}
    res["seconds"] = round(time.time() - t0, 1)
    return JSONResponse(res)


for _name in ("thumbs", "samples"):
    (APP_DATA / _name).mkdir(parents=True, exist_ok=True)
    app.mount(f"/{_name}", StaticFiles(directory=APP_DATA / _name), name=_name)
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
