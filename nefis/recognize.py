"""Fotograftan yemek tanima motorlari.

  grok  : xAI gorsel modeli. Bir fotografta birden cok yemegi (ayni tabakta ya da sofrada ayri tabaklarda) kutulariyla bulur,
          katalogdaki sinifa baglar; kaplari (tabak, kase) ve caplarini, yemegin bicimini/yuksekligini ve gram tahminini verir.
  olcum : Grok'un kutulari YERELDE maskeye cevrilir (nefis/segment.py), tabak kenarindan olcek bulunur ve gram; alan hesabi,
          Grok tahmini ve tipik porsiyon birlestirilerek verilir (nefis/portion.py). Karma yontem budur.
  yerel : bu projede egitilen siniflandirici (SigLIP2 + dogrusal katman). Fotografin tamami icin ilk 5 tahmin (tek yemek).
"""
from __future__ import annotations

import io
import json
import threading

from .config import ROOT
from .dishes import DISHES

MAX_SIDE = 1280
MODEL_DIR = ROOT / "models" / "food_cls_v1"

_GROK_SYSTEM = """Bir kalori uygulaması için yemek fotoğraflarını çözümlüyorsun. Fotoğraftaki HER AYRI yiyecek ve içeceği ve içinde
durdukları kapları (tabak, kase, bardak...) bul. Verdiğin kutuları başka bir program maskeye çevirip alan ölçecek; bu yüzden
kutuların doğru ve sıkı olması önemli.

ÖĞELER ("ogeler")
- Aynı tabakta birden çok yemek varsa (ör. pilav + kuru fasulye + salata) her birini AYRI öğe olarak ver.
- Sofrada ayrı tabaklar/kaseler varsa her tabağı ayrı ver; aynı yemekten iki tabak varsa iki ayrı öğe ver.
- Ekmek, içecek (çay, ayran, su hariç), meze, turşu, zeytin, peynir gibi yan öğeleri de ver. Çatal, bıçak, peçete, boş tabak verme.
- "katalog": öğe aşağıdaki KATALOG'daki bir sınıfa uyuyorsa o sınıfın anahtarı (soldaki), uymuyorsa boş "".
  Emin değilsen en yakın sınıfı seçme; boş bırak ve "ad" alanına gördüğün yemeğin Türkçe adını yaz.
- "kutu": öğeyi sıkıca saran kutu [x1, y1, x2, y2]; 0-1000 arası tam sayı, (0,0) sol üst, (1000,1000) sağ alt. Yalnızca yiyeceği sar
  (tabağın boş kenarını değil). Aynı yemeğin parçaları tabakta dağınıksa (ör. 6 köfte) hepsini saran tek kutu ver.
- "bicim": yiyeceğin tabaktaki fiziksel biçimi:
    "yayvan"   = ince/düz serilmiş tek parça ya da dilim (lahmacun, pide, omlet, dilim ekmek)
    "yigin"    = tabağa yığılmış, şekli serbest (pilav, makarna, salata, sulu yemek, püre)
    "sivi"     = kase ya da çukur tabakta sıvı/akışkan (çorba, cacık, yoğurt, sütlaç)
    "adetli"   = tek tek sayılabilen parçalar (köfte, sarma, dolma, baklava dilimi, kurabiye)
    "bardakta" = bardak/fincan/kutu içinde içecek
    "butun"    = bütün meyve/sebze ya da elde yenen tek parça kalın yiyecek (elma, yumurta, hamburger, simit)
- "yukseklik_cm": yiyeceğin kapladığı alan üzerindeki ORTALAMA kalınlığı/yüksekliği, cm (tepe değil ortalama; sıvıda kaptaki
  ortalama derinlik; adetli/bütün yiyecekte tek parçanın kalınlığı). Tahmin edemiyorsan 0.
- "yogunluk": yiyeceğin servis edildiği haliyle YIĞIN yoğunluğu, g/cm³ (aradaki hava boşlukları dahil). Örnek: çorba ~1,0;
  pilav ~0,8; haşlanmış makarna ~0,6; yeşil salata ~0,3; patates kızartması ~0,45; ekmek ~0,3; kek ~0,45; et, köfte ~1,0;
  bütün meyve ~0,9; doğranmış meyve ~0,6; kuruyemiş yığını ~0,55.
- "gram": tabakta görünen yenebilir miktarın gram tahmini (kabın boyutunu "kaplar"daki çap tahmininle tutarlı düşün).
- "adet": sayılabilen yiyeceklerde görünen parça sayısı (sarma, köfte, dilim, bardak...), sayılamıyorsa 0.
- "kap_no": öğenin içinde durduğu kabın "kaplar" listesindeki numarası; kap yoksa (masada, kağıtta, elde) 0.
- "kcal_100g": YALNIZCA katalog boşsa, o yemeğin 100 gramı için kendi tahminin; katalog doluysa 0.
- "guven": tanımadan ne kadar eminsin, 0 ile 1 arası.

KAPLAR ("kaplar"): içinde yiyecek ya da içecek olan her tabak, kase, bardak, tepsi, tava. Aynı kaptaki öğeler aynı numarayı kullanır.
- "no": 1'den başlayan numara.
- "tur": "duz_tabak", "cukur_tabak", "kase", "bardak", "fincan", "tepsi", "tava" ya da "diger".
- "kutu": kabın görünen kısmının TAMAMINI, dış kenarıyla birlikte saran kutu (aynı koordinat düzeni).
- "cap_cm": kabın gerçek dış çapı (yuvarlak değilse uzun kenarı) için tahminin, cm. Çatal-kaşık (~19 cm), el, bardak, ekmek dilimi
  gibi çevredeki nesnelerle kıyasla; ipucu yoksa tipik ölçüleri kullan: servis tabağı 26-27, orta tabak 22-23, pasta/meze tabağı
  18-20, çorba kasesi 14-16, küçük kase 10-12, çay bardağı ağzı 5-6, su bardağı ağzı 7.
- "tam": kabın kenarı fotoğrafta bütünüyle görünüyorsa true, kadraj dışına taşıyorsa false.

"bakis": kameranın bakışı: "tepeden" (neredeyse dik), "egik" (yaklaşık 30-70 derece) ya da "yandan" (masa hizasına yakın).
Fotoğrafta yiyecek yoksa "ogeler" ve "kaplar" boş liste olsun ve "sahne" = "yemek_yok".

KATALOG (anahtar | ad):
"""

_GROK_SCHEMA = {
    "type": "object",
    "properties": {
        "sahne": {"type": "string", "enum": ["tek_yemek", "tek_tabak_cok_yemek", "sofra_cok_tabak", "yemek_yok"]},
        "bakis": {"type": "string", "enum": ["tepeden", "egik", "yandan"]},
        "ogeler": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "ad": {"type": "string"}, "katalog": {"type": "string"},
                "kutu": {"type": "array", "items": {"type": "integer"}},
                "bicim": {"type": "string", "enum": ["yayvan", "yigin", "sivi", "adetli", "bardakta", "butun"]},
                "yukseklik_cm": {"type": "number"}, "yogunluk": {"type": "number"},
                "gram": {"type": "number"}, "adet": {"type": "number"}, "kap_no": {"type": "integer"},
                "kcal_100g": {"type": "number"}, "guven": {"type": "number"},
            },
            "required": ["ad", "katalog", "kutu", "bicim", "yukseklik_cm", "yogunluk", "gram", "adet", "kap_no", "kcal_100g", "guven"],
            "additionalProperties": False}},
        "kaplar": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "no": {"type": "integer"},
                "tur": {"type": "string", "enum": ["duz_tabak", "cukur_tabak", "kase", "bardak", "fincan", "tepsi", "tava", "diger"]},
                "kutu": {"type": "array", "items": {"type": "integer"}},
                "cap_cm": {"type": "number"}, "tam": {"type": "boolean"},
            },
            "required": ["no", "tur", "kutu", "cap_cm", "tam"], "additionalProperties": False}},
        "not": {"type": "string"},
    },
    "required": ["sahne", "bakis", "ogeler", "kaplar", "not"], "additionalProperties": False,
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


def decode_rgb(jpeg: bytes):
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def catalog_listing() -> str:
    return "\n".join(f"{k} | {d.ad}" for k, d in DISHES.items())


def _norm_box(box) -> list[float] | None:
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = [min(1000, max(0, float(v))) / 1000.0 for v in box]
    if x2 - x1 > 0.01 and y2 - y1 > 0.01:
        return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
    return None


def analyze_grok(jpeg: bytes, model: str | None = None) -> dict:
    """Grok'tan ogeler (yemek, kutu, bicim, yukseklik, gram, adet) ve kaplar (tur, kutu, cap tahmini)."""
    from .grok import MODEL_VISION, chat_json

    data = chat_json(_GROK_SYSTEM + catalog_listing(), "Bu fotoğraftaki yiyecekleri ve kapları çözümle.", _GROK_SCHEMA,
                     model=model or MODEL_VISION, tag="gorsel", images=[jpeg], timeout=300, max_retries=2)
    items = []
    for i, o in enumerate(data.get("ogeler", [])):
        key = (o.get("katalog") or "").strip()
        if key not in DISHES:
            key = ""
        g = round(float(o.get("gram") or 0))
        items.append({
            "id": i + 1, "key": key, "ad": DISHES[key].ad if key else (o.get("ad") or "Bilinmeyen").strip(),
            "ad_model": (o.get("ad") or "").strip(), "score": round(float(o.get("guven") or 0), 2), "box": _norm_box(o.get("kutu")),
            "polygons": [], "grams": g, "grams_grok": g, "count": float(o.get("adet") or 0), "container": int(o.get("kap_no") or 0),
            "bicim": o.get("bicim") or "", "h_cm": round(float(o.get("yukseklik_cm") or 0), 2), "rho": round(float(o.get("yogunluk") or 0), 2),
            "kcal_100g_model": round(float(o.get("kcal_100g") or 0), 1) if not key else None, "alternatives": [],
        })
    containers = []
    for o in data.get("kaplar", []):
        box = _norm_box(o.get("kutu"))
        if box:
            containers.append({"no": int(o.get("no") or 0), "tur": o.get("tur") or "diger", "box": box,
                               "cap_cm": round(float(o.get("cap_cm") or 0), 1), "tam": bool(o.get("tam", True))})
    return {"engine": "grok", "scene": data.get("sahne"), "view": data.get("bakis"), "note": data.get("not") or "", "items": items,
            "containers": containers}


# --------------------------------------------------------------------------- yerel olcum (maske, olcek, gram)
def measure(jpeg: bytes, result: dict, porsiyon_of=None, user_cap: dict | None = None, backend: str = "auto") -> dict:
    """Tanima sonucuna YEREL olcumleri ekler: her ogenin maskesi, kaplarin geometrisi, alan (cm2) ve birlesik gram tahmini.

    porsiyon_of(key) -> katalogdaki porsiyon listesi (tipik porsiyon icin; yoksa pisirme grubunun varsayimi kullanilir).
    Her ogeye "olcum" (ham olcumler; kullanici tabak capini/yemegi degistirince yeniden hesap icin) ve "tahmin" eklenir;
    "grams" birlesik tahminle degistirilir, Grok'un kendi tahmini "grams_grok" icinde kalir.
    Maskeler result["_masks"] icinde doner (yalnizca surec ici kullanim; JSON'a cevirmeden once strip_private ile atilir).
    """
    from . import portion, segment

    items = result.get("items") or []
    if not items:
        return result
    backend = segment.pick_backend(backend)                      # SAM 2.1 varsa o, yoksa egitimsiz DINOv2 yontemi
    if backend == "dino" and not segment.available():
        result["warning"] = "Maske için gereken model ağırlığı bu bilgisayarda yok; gramlar yalnızca Grok tahmini."
        return result
    rgb = decode_rgb(jpeg)
    feats = segment.dense_features(rgb) if backend == "dino" else None
    forms = [portion.physics_for(it.get("key") or "", None, it.get("bicim") or "").bicim for it in items]
    segs, info = segment.segment_boxes(rgb, [it.get("box") for it in items], feats=feats, keep_small=[f == "adetli" for f in forms],
                                       backend=backend)
    geoms = portion.fit_containers(rgb, result.get("containers") or [], feats=feats, user_cap=user_cap, backend=backend,
                                   view=result.get("view") or "")
    sc = portion.scene_scale(geoms)
    overlaps = segment.box_overlap_frac([it.get("box") for it in items])
    for it, s, ov in zip(items, segs, overlaps):
        m = {"key": it.get("key") or "", "alan_px": float(s.mask.sum()) if s else 0.0, "maske_guven": s.confidence if s else 0.0,
             "maske_yontem": s.method if s else "yok", "ortusme": ov, "adet": it.get("count") or 0,
             "grok_gram": it.get("grams_grok", it.get("grams")) or 0, "grok_h": it.get("h_cm") or 0, "grok_rho": it.get("rho") or 0,
             "grok_bicim": it.get("bicim") or ""}
        it["olcum"] = m
        it["polygons"] = s.polygons if s else []
        it["mask_box"] = s.bbox if s else None
        kap = geoms.get(int(it.get("container") or 0))
        est = portion.estimate_item(m, kap, porsiyon_of(m["key"]) if (porsiyon_of and m["key"]) else None, None if kap else sc)
        it["tahmin"] = est
        if est.get("gram"):
            it["grams"] = est["gram"]
    result["containers"] = list(geoms.values())
    result["scene_scale"] = sc
    result["segment"] = info
    result["_masks"] = [s.mask if s else None for s in segs]
    return result


def strip_private(result: dict) -> dict:
    """JSON'a yazilamayan surec ici alanlari (maske dizileri) atar."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


def reestimate(items: list[dict], containers: list[dict], porsiyon_of=None) -> list[dict]:
    """Ham olcumlerden (goruntu olmadan) gramlari yeniden hesaplar: kullanici tabak capini ya da yemegi degistirdiginde."""
    from . import portion

    geoms = {}
    for g in containers or []:
        g = dict(g)
        if g.get("uzun_px") and g.get("cap_cm"):
            g["px_cm"] = float(g["uzun_px"]) / float(g["cap_cm"])
        geoms[int(g.get("no") or 0)] = g
    sc = portion.scene_scale(geoms) if geoms else None
    out = []
    for it in items:
        m = dict(it.get("olcum") or {})
        kap = geoms.get(int(it.get("container") or 0))
        est = portion.estimate_item(m, kap, porsiyon_of(m.get("key")) if (porsiyon_of and m.get("key")) else None, None if kap else sc)
        out.append({"id": it.get("id"), "tahmin": est})
    return out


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
    item = {"id": 1, "key": best["key"], "ad": best["ad"], "ad_model": best["ad"], "score": best["score"], "box": None, "polygons": [],
            "grams": 0, "count": 0, "container": 1, "kcal_100g_model": None, "alternatives": preds[1:]}
    return {"engine": "yerel", "scene": "tek_yemek", "items": [item],
            "note": "Yerel model fotoğrafın tamamını tek yemek olarak sınıflandırır; birden çok yemek için Grok motorunu kullanın."}


MIN_CROP_SIDE = 48


def refine_with_local(jpeg: bytes, result: dict) -> dict:
    """Grok'un buldugu her ogeyi yerel siniflandiriciya da sorar (ikinci gorus).

    Maske varsa maskeyi saran kutu kirpilir (Grok kutusundan daha sikidir), yoksa Grok kutusu.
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
        box = it.get("mask_box") or it.get("box")
        if not box:
            continue
        x1, y1, x2, y2 = box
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
    return json.dumps(strip_private(result), ensure_ascii=False)
