"""Karma hatti (Grok + yerel maske + olcek + gram) fotograflarda calistirir; sonuc gorsellerini ve tahmin tablosunu yazar.

Kullanim:
    python scripts/portion/run_photos.py --images data/app/samples/sofra.jpg foto2.jpg
    python scripts/portion/run_photos.py --sample 16 --name turk16         # veri setinden rastgele buyuk Turk yemegi fotograflari
Cikti: data/processed/portion/runs/<name>/  (her foto icin .json ve _maske.jpg, ayrica tahminler.csv ve sayfa_*.jpg)

Grok cagrisi ucretlidir ama diskte onbelleklenir: ayni fotograf ikinci kez sorulmaz.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nefis import recognize, viz  # noqa: E402
from nefis.config import DATA, DATASET, PROCESSED, RAW  # noqa: E402
from nefis.grok import usage_summary  # noqa: E402


def catalog_portions() -> dict:
    p = DATA / "app" / "catalog.json"
    if not p.exists():
        return {}
    return {o["key"]: o.get("porsiyonlar") or [] for o in json.loads(p.read_text(encoding="utf-8"))}


def render(rgb: np.ndarray, res: dict) -> np.ndarray:
    items = res.get("items") or []
    masks = res.get("_masks") or [None] * len(items)
    labels = []
    for i, it in enumerate(items):
        t = it.get("tahmin") or {}
        g = f'{t.get("gram")} g' if t.get("gram") else f'{it.get("grams")} g'
        labels.append(f'{i + 1} {it["ad"]} · {g}')
    ells = [g for g in res.get("containers") or [] if g.get("tur") in ("duz_tabak", "cukur_tabak", "kase", "tava", "tepsi")]
    return viz.overlay(rgb, masks, None, labels, extra_ellipses=ells)


def main() -> None:
    import cv2
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--min-side", type=int, default=250)
    ap.add_argument("--types", default="turk_yemegi,dunya_mutfagi")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default="deneme")
    a = ap.parse_args()

    paths = [Path(p) for p in a.images]
    if a.sample:
        df = pd.read_csv(DATASET / "v1" / "images.csv")
        df = df[df[["width", "height"]].min(axis=1) >= a.min_side]
        types = [t for t in a.types.split(",") if t]
        per = -(-a.sample // len(types))
        for t in types:                                         # her turden esit sayida, her sinifin en cok bir gorseli
            d = df[df.class_type == t]
            d = d.groupby("class_key", group_keys=False).sample(1, random_state=a.seed).sample(frac=1, random_state=a.seed).head(per)
            paths += [RAW / "images" / p for p in d.path]
    out = PROCESSED / "portion" / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    por = catalog_portions()

    def grok(p: Path):
        jpeg, w, h = recognize.prepare_image(p.read_bytes())
        try:
            return p, jpeg, recognize.analyze_grok(jpeg), None
        except Exception as e:                                  # tek fotografin hatasi digerlerini durdurmasin
            return p, jpeg, None, f"{type(e).__name__}: {e}"

    print(f"{len(paths)} fotograf; Grok cagrilari ({a.workers} paralel)...", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        got = list(ex.map(grok, paths))

    rows, tiles = [], []
    for p, jpeg, res, err in got:
        if err or res is None:
            print("  HATA", p.name, err)
            continue
        res = recognize.measure(jpeg, res, porsiyon_of=lambda k: por.get(k))
        rgb = recognize.decode_rgb(jpeg)
        img = render(rgb, res)
        tiles.append(img)
        cv2.imwrite(str(out / f"{p.stem}_maske.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out / f"{p.stem}.json").write_text(json.dumps(recognize.strip_private(res), ensure_ascii=False, indent=1), encoding="utf-8")
        kap = {g["no"]: g for g in res.get("containers") or []}
        for it in res["items"]:
            t = it.get("tahmin") or {}
            e = {x["kaynak"]: x for x in t.get("tahminler") or []}
            g = kap.get(it.get("container")) or {}
            rows.append({"foto": p.name, "sahne": res.get("scene"), "bakis": res.get("view"), "no": it["id"], "yemek": it["ad"], "key": it["key"],
                         "bicim": t.get("bicim"), "adet": it.get("count"), "grok_g": (e.get("grok") or {}).get("gram"),
                         "alan_g": (e.get("alan") or {}).get("gram"), "adet_g": (e.get("adet") or {}).get("gram"),
                         "tipik_g": (e.get("onsel") or {}).get("gram"), "birlesik_g": t.get("gram"), "dusuk": t.get("gram_dusuk"),
                         "yuksek": t.get("gram_yuksek"), "sigma": t.get("sigma"), "alan_cm2": t.get("alan_cm2"),
                         "kap": g.get("tur"), "cap_cm": g.get("cap_cm"), "kap_yontem": g.get("yontem"), "kap_kalite": g.get("kalite"),
                         "egim": g.get("egim"), "maske_guven": (it.get("olcum") or {}).get("maske_guven"),
                         "maske_yontem": (it.get("olcum") or {}).get("maske_yontem")})
    d = pd.DataFrame(rows)
    d.to_csv(out / "tahminler.csv", index=False, encoding="utf-8-sig")
    for k in range(0, len(tiles), 6):
        sheet = viz.grid(tiles[k:k + 6], cols=3, cell=760)
        cv2.imwrite(str(out / f"sayfa_{k // 6 + 1}.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(f"{len(tiles)} fotograf, {len(d)} oge -> {out}")
    if len(d):
        pd.set_option("display.width", 250)
        print(d[["foto", "yemek", "bicim", "adet", "grok_g", "alan_g", "adet_g", "tipik_g", "birlesik_g", "dusuk", "yuksek", "alan_cm2", "cap_cm", "kap_yontem", "egim"]].to_string(index=False, max_colwidth=22))
        both = d.dropna(subset=["grok_g", "alan_g"])
        if len(both):
            r = np.log(both.alan_g / both.grok_g)
            print(f"\nalan hesabi / Grok orani (n={len(both)}): ortanca {np.exp(r.median()):.2f}, |log fark| ortancasi {r.abs().median():.2f} "
                  f"(~%{(np.exp(r.abs().median()) - 1) * 100:.0f}), 2 kattan fazla ayrisan: {(r.abs() > np.log(2)).mean() * 100:.0f}%")
    u = usage_summary().get("gorsel", {})
    print("Grok kullanimi (gorsel, toplam):", {k: u.get(k) for k in ("calls", "cached", "usd_reported", "usd_estimated")})


if __name__ == "__main__":
    main()
