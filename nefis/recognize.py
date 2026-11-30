"""Fotograftan yemek tanima motorlari.

  grok  : xAI gorsel modeli. Bir fotografta birden cok yemegi (ayni tabakta ya da sofrada ayri tabaklarda) kutulariyla bulur,
          katalogdaki sinifa baglar ve gram tahmini verir. Gecici cozum: kendi segmentasyon modelimiz egitilene kadar.
  yerel : bu projede egitilen siniflandirici (SigLIP2 + dogrusal katman). Fotografin tamami icin ilk 5 tahmin (tek yemek).
"""
from __future__ import annotations

import io
import json
import threading
from pathlib import Path

from .config import ROOT
from .dishes import DISHES

MAX_SIDE = 1280
MODEL_DIR = ROOT / "models" / "food_cls_v1"

_GROK_SYSTEM = """Bir kalori uygulaması için yemek fotoğraflarını çözümlüyorsun. Fotoğraftaki HER AYRI yiyecek ve içeceği bul.

Kurallar:
- Aynı tabakta birden çok yemek varsa (ör. pilav + kuru fasulye + salata) her birini AYRI öğe olarak ver.
- Sofrada ayrı tabaklar/kaseler varsa her tabağı ayrı ver; aynı yemekten iki tabak varsa iki ayrı öğe ver.
- Ekmek, içecek (çay, ayran, su hariç), meze, turşu, zeytin, peynir gibi yan öğeleri de ver. Çatal, bıçak, peçete, boş tabak verme.
- "katalog": öğe aşağıdaki KATALOG'daki bir sınıfa uyuyorsa o sınıfın anahtarı (soldaki), uymuyorsa boş "".
  Emin değilsen en yakın sınıfı seçme; boş bırak ve "ad" alanına gördüğün yemeğin Türkçe adını yaz.
- "kutu": öğeyi sıkıca saran kutu [x1, y1, x2, y2]; 0-1000 arası tam sayı, (0,0) sol üst, (1000,1000) sağ alt. Yalnızca yiyeceği sar
  (tabağın boş kenarını değil).
- "gram": tabakta görünen yenebilir miktarın gram tahmini. Standart yemek tabağını ~26 cm, kaseyi ~14 cm, çay bardağını ~100 ml kabul et.
- "adet": sayılabilen yiyeceklerde görünen parça sayısı (sarma, köfte, dilim...), sayılamıyorsa 0.
- "kap_no": aynı tabak/kase içindeki öğeler aynı numarayı alır (1'den başla).
- "kcal_100g": YALNIZCA katalog boşsa, o yemeğin 100 gramı için kendi tahminin; katalog doluysa 0.
- "guven": tanımadan ne kadar eminsin, 0 ile 1 arası.
Fotoğrafta yiyecek yoksa "ogeler" boş liste olsun ve "sahne" = "yemek_yok".

KATALOG (anahtar | ad):
"""

_GROK_SCHEMA = {
    "type": "object",
    "properties": {
        "sahne": {"type": "string", "enum": ["tek_yemek", "tek_tabak_cok_yemek", "sofra_cok_tabak", "yemek_yok"]},
        "ogeler": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "ad": {"type": "string"}, "katalog": {"type": "string"},
                "kutu": {"type": "array", "items": {"type": "integer"}},
                "gram": {"type": "number"}, "adet": {"type": "number"}, "kap_no": {"type": "integer"},
                "kcal_100g": {"type": "number"}, "guven": {"type": "number"},
            },
            "required": ["ad", "katalog", "kutu", "gram", "adet", "kap_no", "kcal_100g", "guven"], "additionalProperties": False}},
        "not": {"type": "string"},
    },
    "required": ["sahne", "ogeler", "not"], "additionalProperties": False,
}


def prepare_image(data: bytes) -> tuple[bytes, int, int]:
    """EXIF yonunu duzelt, RGB yap, en uzun kenari MAX_SIDE'a indir, JPEG olarak dondur."""
    from PIL import Image, ImageOps

    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue(), im.width, im.height


def catalog_listing() -> str:
    return "\n".join(f"{k} | {d.ad}" for k, d in DISHES.items())


def analyze_grok(jpeg: bytes, model: str | None = None) -> dict:
    from .grok import MODEL_VISION, chat_json

    data = chat_json(_GROK_SYSTEM + catalog_listing(), "Bu fotoğraftaki yiyecekleri çözümle.", _GROK_SCHEMA,
                     model=model or MODEL_VISION, tag="gorsel", images=[jpeg], timeout=240, max_retries=2)
    items = []
    for i, o in enumerate(data.get("ogeler", [])):
        key = (o.get("katalog") or "").strip()
        if key not in DISHES:
            key = ""
        box = o.get("kutu") or []
        nb = None
        if len(box) == 4:
            x1, y1, x2, y2 = [min(1000, max(0, float(v))) / 1000.0 for v in box]
            if x2 - x1 > 0.01 and y2 - y1 > 0.01:
                nb = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        items.append({
            "id": i + 1, "key": key, "ad": DISHES[key].ad if key else (o.get("ad") or "Bilinmeyen").strip(),
            "ad_model": (o.get("ad") or "").strip(), "score": round(float(o.get("guven") or 0), 2), "box": nb, "polygon": None,
            "grams": round(float(o.get("gram") or 0)), "count": float(o.get("adet") or 0), "container": int(o.get("kap_no") or 0),
            "kcal_100g_model": round(float(o.get("kcal_100g") or 0), 1) if not key else None, "alternatives": [],
        })
    return {"engine": "grok", "scene": data.get("sahne"), "note": data.get("not") or "", "items": items}


# --------------------------------------------------------------------------- yerel siniflandirici
_local = {"model": None, "head": None, "classes": None, "scale": 30.0, "device": "cpu"}
_local_lock = threading.Lock()


def local_available() -> bool:
    return (MODEL_DIR / "head.pt").exists()


def _load_local():
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModel

    ck = torch.load(MODEL_DIR / "head.pt", map_location="cpu", weights_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(ck["backbone"], local_files_only=True).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    head = torch.nn.Linear(ck["dim"], len(ck["classes"]))
    head.load_state_dict(ck["state_dict"])
    _local.update(model=model, head=head.to(dev).eval(), classes=ck["classes"], scale=float(ck["scale"]), device=dev)


def classify_local(jpeg: bytes, top: int = 5) -> list[dict]:
    """Tek gorsel (ya da kirpilmis bolge) icin ilk `top` sinif tahmini."""
    import numpy as np
    import torch
    from PIL import Image

    with _local_lock:
        if _local["model"] is None:
            _load_local()
        im = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((224, 224), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(_local["device"])
        if _local["device"] == "cuda":
            x = x.half()
        with torch.no_grad():
            f = _local["model"].get_image_features(pixel_values=x).float()
            f = torch.nn.functional.normalize(f, dim=-1)
            p = (_local["head"](f) * _local["scale"]).softmax(1)[0]
        vals, idx = p.topk(top)
    return [{"key": _local["classes"][i], "ad": DISHES[_local["classes"][i]].ad, "score": round(float(v), 3)}
            for v, i in zip(vals.tolist(), idx.tolist())]


def analyze_local(jpeg: bytes) -> dict:
    preds = classify_local(jpeg, top=5)
    best = preds[0]
    item = {"id": 1, "key": best["key"], "ad": best["ad"], "ad_model": best["ad"], "score": best["score"], "box": None, "polygon": None,
            "grams": 0, "count": 0, "container": 1, "kcal_100g_model": None, "alternatives": preds[1:]}
    return {"engine": "yerel", "scene": "tek_yemek", "items": [item],
            "note": "Yerel model fotoğrafın tamamını tek yemek olarak sınıflandırır; birden çok yemek için Grok motorunu kullanın."}


MIN_CROP_SIDE = 48


def refine_with_local(jpeg: bytes, result: dict) -> dict:
    """Grok'un buldugu her kutuyu yerel siniflandiriciya da sorar (ikinci gorus).

    Etiket DEGISTIRILMEZ; yalnizca "agree" (ikisi ayni sinifi diyor mu) ve "alternatives" (yerel modelin diger adaylari) eklenir.
    Neden otomatik duzeltme yok: denemede, ayni tabakta ic ice duran yemeklerde (pilav ustu kuru fasulye) kutular ortustugu icin
    yerel model dogru olan Grok etiketini yanlisa cevirdi. Kullanici alternatifi tek tikla secebilir.
    """
    if not local_available():
        return result
    from PIL import Image

    im = Image.open(io.BytesIO(jpeg)).convert("RGB")
    W, H = im.size
    for it in result.get("items", []):
        if not it.get("box"):
            continue
        x1, y1, x2, y2 = it["box"]
        crop = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
        if min(crop.size) < MIN_CROP_SIDE:
            continue
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=90)
        preds = classify_local(buf.getvalue(), top=4)
        top = preds[0]
        it["local_top"] = top
        grok_key = it.get("key") or ""
        it["agree"] = bool(grok_key) and top["key"] == grok_key
        it["alternatives"] = [p for p in preds if p["key"] != grok_key and p["score"] >= 0.03][:3]
    return result


def dumps(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)
