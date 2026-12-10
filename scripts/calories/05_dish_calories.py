"""Adim 5: yemek sinifi basina kalori (100 g ve porsiyon), makrolar, porsiyon tanimlari, guven.

Uc bagimsiz kaynak birlestirilir ve yan yana raporlanir:
  1) TARIF HESABI  : sinifin tariflerinden (baslik eslesmesi) malzeme -> gram -> kcal, pismis agirliga bolunur; medyan alinir
  2) TURKOMP       : resmi laboratuvar olcumu (yalnizca TurKomp'ta o yemegin/gidanin kendisi varsa)
  3) MODEL TAHMINI : Grok'un o yemek icin bildigi tipik deger + porsiyon olculeri (etiket + gram)
  (+ referans: internetten alinmis hazir tablo, dogrulanmamis)
Son deger: TurKomp varsa o; yoksa tarif hesabi (yeterli tarif varsa); kaynaklar celisirse isaretlenir.

Girdi : recipe_calories.parquet, line_grams.parquet, parsed_lines.parquet, turkomp_foods.csv, dish_calories_curated.csv
Cikti : data/processed/calories/dish_calories.json (+ .csv ozet), dish_recipes.parquet (tarif -> sinif)
Kullanim: python -I scripts/calories/05_dish_calories.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nefis.dishes import COOK_GROUPS, DISHES, title_matcher  # noqa: E402
from nefis.grok import MODEL_SMART, chat_json, usage_summary  # noqa: E402
from nefis.textnorm import fold, phrase_regex  # noqa: E402

P = ROOT / "data" / "processed"
OUT = P / "calories"

# Yemegin / gidanin kendisi TurKomp'ta varsa: fold edilmis TurKomp adinda aranan desen (haric desen)
TURKOMP_DIRECT = {
    "asure": (r"^asure", None), "baklava": (r"baklava", None), "kazandibi": (r"^kazandibi", None), "sutlac": (r"^sutlac", None),
    "lokum": (r"^lokum", None), "simit": (r"^simit", None), "yaprak_sarma": (r"^yaprak sarma", None),
    "doner": (r"^doner et.*pismis|cag kebabi", None), "dondurma": (r"dondurma", None),
    "ayran": (r"^ayran", None), "tursu": (r"^tursu|tursusu", r"suyu"), "ekmek": (r"^ekmek beyaz$", None),
    "yogurt": (r"^yogurt homojenize tam yagli", None), "peynir": (r"^peynir beyaz tam yagli", None), "brokoli": (r"^brokoli$", None),
    "haslanmis_yumurta": (r"^yumurta tavuk tam$", None), "yesil_zeytin": (r"^zeytin yesil salamura", None),
    "siyah_zeytin": (r"^zeytin siyah", None), "meyve_suyu": (r"^(portakal|elma|seftali|kayisi|visne) suyu$", None),
    "cilek": (r"^cilek$", None), "erik": (r"^erik ", r"kuru"), "kavun": (r"^kavun", None), "kayisi": (r"^kayisi erkenci", None),
    "kiraz": (r"^kiraz", None), "portakal": (r"^portakal (navelina|valensiya|washington)", None), "salatalik": (r"^salatalik$", None),
    "uzum": (r"^uzum (beyaz|siyah|kirmizi)", r"suyu|saraplik"), "elma": (r"^elma (guzluk|yazlik)", None),
    "seftali": (r"^seftali (j hale|erkenci)", None), "havuc": (r"^havuc turuncu", None), "domates": (r"^domates sofralik$", None),
    "avokado": (r"^avokado$", None), "kivi": (r"^kivi$", None), "karpuz": (r"^karpuz", None), "armut": (r"^armut", None),
    "nar": (r"^nar hicaz", None), "incir": (r"^incir bursa", None), "muz": (r"^muz", None), "limon": (r"^limon (interdonato|kutdiken|meyer)", None),
    "ananas": (r"^ananas$", None), "misir": (r"^misir tatli$", None), "kola": (r"^kola$", None), "kraker": (r"^kraker", None),
}

T3_SYSTEM = """Türkiye'de yenen yemekler için bir kalori uygulamasının besin tablosunu hazırlıyorsun. Sana yemek / gıda sınıfları verilecek.
Her biri için SERVİSE HAZIR (pişmiş, tabakta) halinin değerlerini ver:

  kcal, protein, yag, karb : 100 gramındaki ortalama değerler. Türkiye'deki tipik ev / lokanta yapımını esas al.
  porsiyonlar : o yemeğin doğal servis ölçüleri, en çok 4 tane, EN YAYGIN olan ilk sırada. Her biri {etiket, gram}.
      - Tabakla yenen yemekler: "1 porsiyon" (çorba "1 kase" ~250 g, sulu yemek ~250 g, pilav ~180 g, salata ~150-200 g).
      - Sayılabilenler: önce tek parça ("1 adet", "1 dilim", "1 tane"), sonra tipik porsiyon ("1 porsiyon (6 adet)").
        Örnek: yaprak sarma 1 adet ~25 g; lahmacun 1 adet ~130 g; baklava 1 dilim ~45 g; simit 1 adet ~110 g; köfte 1 adet ~30 g.
      - İçecekler: "1 bardak" / "1 fincan" (gram = ml kabul et).  - Meyveler: "1 adet (orta)" ve varsa "1 dilim".
      - Sınıf genel ise ("Kebap (türü belirsiz)") en yaygın türü esas al.
  yag_emilimi : kızartma ise true (yağ emilimi kcal'e dahil edilmeli), değilse false.

Değerler gerçekçi olmalı; abartma ya da yuvarlak sayı uydurma. Her girdi için bir kayıt döndür, "i" sıra numarasını koru."""
T3_SCHEMA = {
    "type": "object",
    "properties": {"sonuc": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "i": {"type": "integer"}, "kcal": {"type": "number"}, "protein": {"type": "number"}, "yag": {"type": "number"},
            "karb": {"type": "number"}, "yag_emilimi": {"type": "boolean"},
            "porsiyonlar": {"type": "array", "items": {"type": "object", "properties": {"etiket": {"type": "string"}, "gram": {"type": "number"}},
                                                      "required": ["etiket", "gram"], "additionalProperties": False}},
        },
        "required": ["i", "kcal", "protein", "yag", "karb", "yag_emilimi", "porsiyonlar"], "additionalProperties": False}}},
    "required": ["sonuc"], "additionalProperties": False,
}


def model_estimates() -> dict[str, dict]:
    from concurrent.futures import ThreadPoolExecutor

    keys = list(DISHES)
    batches = [keys[s:s + 28] for s in range(0, len(keys), 28)]

    def run(batch):
        user = {"girdiler": [{"i": i, "ad": DISHES[k].ad, "tur": COOK_GROUPS[DISHES[k].grup]["ad"]} for i, k in enumerate(batch)]}
        data = chat_json(T3_SYSTEM, user, T3_SCHEMA, model=MODEL_SMART, tag="yemek-porsiyon", timeout=900)
        res = {}
        for o in data.get("sonuc", []):
            i = o.get("i")
            if isinstance(i, int) and 0 <= i < len(batch):
                res[batch[i]] = o
        return res

    out: dict[str, dict] = {}
    with ThreadPoolExecutor(6) as ex:
        for n, res in enumerate(ex.map(run, batches), 1):
            out.update(res)
            print(f"  model tahmini: {n}/{len(batches)} parti", flush=True)
    missing = [k for k in keys if k not in out]
    if missing:
        out.update(run(missing))
    return out


def q(s: pd.Series, p: float) -> float | None:
    s = s.dropna()
    return float(s.quantile(p)) if len(s) else None


def r1(x, n=1):
    """Yuvarla; None / NaN (numpy float32 dahil) icin None dondur: JSON'a NaN yazilmasin."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else round(v, n)


def main() -> None:
    rec = pd.read_parquet(OUT / "recipe_calories.parquet")
    rec["ft"] = rec.title.map(fold)

    # ---- tarif -> sinif (en ozel eslesme; ayni anda birden cok sinif tutarsa baslikta en sonda gecen kazanir)
    dishes = [d for d in DISHES.values() if d.tip != "ham_gida_temel"]
    any_rx = phrase_regex([p for d in dishes for p in d.ifadeler])
    cand = rec[rec.ft.map(lambda t: bool(any_rx.search(t)))]
    matchers = {d.key: title_matcher(d) for d in dishes}
    pos_rx = {d.key: phrase_regex(list(d.ifadeler)) for d in dishes}
    assign = {}
    for rid, t in zip(cand.recipe_id, cand.ft):
        hits = [k for k, m in matchers.items() if m(t)]
        if not hits:
            continue
        if len(hits) > 1:
            parents = {DISHES[k].ust for k in hits if DISHES[k].ust}
            hits = [k for k in hits if k not in parents] or hits
            specific = [k for k in hits if not DISHES[k].genel]
            hits = specific or hits
        if len(hits) > 1:
            hits = [max(hits, key=lambda k: max(m.end() for m in pos_rx[k].finditer(t)))]
        assign[rid] = hits[0]
    rec["dish"] = rec.recipe_id.map(assign)
    m = rec[rec.dish.notna()].copy()
    print(f"sinifa baglanan tarif: {len(m):,} / {len(rec):,}", flush=True)

    # ---- pismis agirlik ve 100 g degerleri
    grp = m.dish.map(lambda k: DISHES[k].grup)
    kati = grp.map(lambda g: COOK_GROUPS[g]["kati"]).astype(float)
    su = grp.map(lambda g: COOK_GROUPS[g]["su"]).astype(float)
    water = np.where(m.mass_water >= 0.6 * m.absorb_need, m.mass_water * su, m.absorb_need)
    m["cooked_g"] = m.mass_solid * kati + water
    for k in ("kcal", "protein", "yag", "karb", "lif"):
        m[f"{k}_100g"] = m[f"total_{k}"] / m.cooked_g * 100
    m["serving_g"] = np.where(m.servings > 0, m.cooked_g / m.servings, np.nan)
    ok = m.confidence.isin(["yuksek", "orta"]) & (m.total_kcal > 80) & (m.cooked_g >= 120) & m.kcal_100g.between(8, 880)
    m["usable"] = ok
    m[["recipe_id", "dish", "title", "source", "servings", "confidence", "usable", "total_kcal", "cooked_g", "kcal_100g",
       "protein_100g", "yag_100g", "karb_100g", "kcal_serving", "serving_g", "site_kcal"]].to_parquet(OUT / "dish_recipes.parquet", index=False)

    tk = pd.read_csv(P / "nutrition" / "turkomp_foods.csv")
    tk["f"] = tk.gida.map(fold)
    cur = pd.read_csv(P / "nutrition" / "dish_calories_curated.csv")
    cur["f"] = cur.ad.map(fold)
    est = model_estimates()

    lines = None
    result = []
    rep_ids = {}
    for key, d in DISHES.items():
        o = {"key": key, "ad": d.ad, "tip": d.tip, "grup": d.grup, "grup_ad": COOK_GROUPS[d.grup]["ad"], "ust": d.ust, "genel": d.genel}
        src = {}
        # 1) tarif hesabi
        dm = m[(m.dish == key) & m.usable]
        hi = dm[dm.confidence == "yuksek"]
        use = hi if len(hi) >= 8 else dm
        if len(use) >= 3:
            lo_, hi_ = use.kcal_100g.quantile([0.1, 0.9])
            core = use[use.kcal_100g.between(lo_, hi_)] if len(use) >= 10 else use
            sv = use[use.servings.notna() & use.kcal_serving.between(20, 2500)]
            src["tarif"] = {"n": int(len(use)), "n_tum": int((m.dish == key).sum()),
                            "kcal": r1(core.kcal_100g.median()), "p25": r1(q(use.kcal_100g, .25)), "p75": r1(q(use.kcal_100g, .75)),
                            "protein": r1(core.protein_100g.median()), "yag": r1(core.yag_100g.median()), "karb": r1(core.karb_100g.median()),
                            "lif": r1(core.lif_100g.median()),
                            "kcal_porsiyon": r1(sv.kcal_serving.median(), 0) if len(sv) >= 3 else None,
                            "porsiyon_g": r1(sv.serving_g.median(), 0) if len(sv) >= 3 else None, "n_porsiyon": int(len(sv))}
            # temsilci tarif: 100 g kalorisi ve porsiyonu medyana en yakin, tam cozulmus, 175K kaynakli
            c = sv[(sv.confidence == "yuksek") & sv.source.eq("mmkocak-175K") & (sv.n_lines >= 4)]
            if len(c):
                dist = (np.log(c.kcal_100g / src["tarif"]["kcal"]).abs()
                        + 0.5 * np.log(c.kcal_serving / max(src["tarif"]["kcal_porsiyon"] or 1, 1)).abs() - 0.01 * c.n_lines.clip(upper=12))
                rep_ids[key] = c.loc[dist.idxmin(), "recipe_id"]
        # 2) TurKomp
        if key in TURKOMP_DIRECT:
            inc, exc = TURKOMP_DIRECT[key]
            t = tk[tk.f.str.contains(inc, regex=True)]
            if exc:
                t = t[~t.f.str.contains(exc, regex=True)]
            if len(t):
                src["turkomp"] = {"n": int(len(t)), "kcal": r1(t.kcal_100g.median()), "protein": r1(t.protein_g.median()), "yag": r1(t.yag_g.median()),
                                  "karb": r1(t.karbonhidrat_g.median()), "lif": r1(t.lif_g.median()), "kayitlar": t.gida.tolist()[:6]}
        # 3) model tahmini
        e = est.get(key)
        if e:
            src["model"] = {"kcal": r1(e["kcal"]), "protein": r1(e["protein"]), "yag": r1(e["yag"]), "karb": r1(e["karb"])}
        # referans: hazir tablo
        pats = [fold(p) for p in d.ifadeler] + [fold(d.ad)]
        cm = cur[cur.f.isin(pats)]
        if cm.empty:
            rx = phrase_regex(list(d.ifadeler))
            cm = cur[cur.f.map(lambda s: bool(rx.search(s)))].assign(L=lambda x: x.f.str.len()).sort_values("L")
        if len(cm):
            c0 = cm.iloc[0]
            src["hazir_tablo"] = {"ad": c0.ad, "kcal": r1(c0.kcal_100g), "protein": r1(c0.protein_g), "yag": r1(c0.yag_g), "karb": r1(c0.karbonhidrat_g),
                                  "porsiyon": f"{c0.porsiyon_etiket} ({int(c0.porsiyon_g)} g)" if pd.notna(c0.porsiyon_g) else None}

        # ---- son deger ve guven
        vals = {k: v["kcal"] for k, v in src.items() if v.get("kcal")}

        def agree(a, b, tol):
            return a is not None and b is not None and abs(a - b) / max(a, b, 1) <= tol

        notes = []
        cand = {k: vals[k] for k in ("tarif", "model", "hazir_tablo") if k in vals}
        tarif_ok = "tarif" in vals and src["tarif"]["n"] >= 5 and d.tip != "ham_gida_temel"
        if not tarif_ok:
            cand.pop("tarif", None)
        if "turkomp" in vals:
            final, basis = "turkomp", "TürKomp (resmi ölçüm)"
        elif tarif_ok and any(agree(vals["tarif"], v, 0.20) for k, v in cand.items() if k != "tarif"):
            final, basis = "tarif", f"{src['tarif']['n']} tarifin malzemelerinden hesap (başka bir kaynakla tutuyor)"
        elif len(cand) >= 3:
            # hicbir kaynak tarif hesabiyla tutmuyor: uc degerin ortancasi (asiri uclara karsi en saglami)
            final = sorted(cand, key=lambda k: cand[k])[1]
            basis = {"tarif": f"{src['tarif']['n']} tarifin malzemelerinden hesap", "model": "model tahmini",
                     "hazir_tablo": "hazır tablo"}[final] + " (üç kaynağın ortancası; kaynaklar birbirini tutmuyor)"
            notes.append("kaynaklar_celisiyor")
        elif tarif_ok and "model" in cand:
            final, basis = "tarif_model_ort", "tarif hesabı ile model tahmininin ortalaması (ikisi birbirini tutmuyor)"
            src["tarif_model_ort"] = {k: (round((src["tarif"][k] + src["model"][k]) / 2, 1)
                                          if src["tarif"].get(k) is not None and src["model"].get(k) is not None else None)
                                      for k in ("kcal", "protein", "yag", "karb")}
            vals["tarif_model_ort"] = src["tarif_model_ort"]["kcal"]
            notes.append("kaynaklar_celisiyor")
        elif tarif_ok:
            final, basis = "tarif", f"{src['tarif']['n']} tarifin malzemelerinden hesap (karşılaştıracak başka kaynak yok)"
        elif "model" in vals:
            final, basis = "model", "model tahmini"
        elif "hazir_tablo" in vals:
            final, basis = "hazir_tablo", "hazır tablo (doğrulanmamış)"
        else:
            final, basis = None, "kaynak yok"
        f = src.get(final, {})
        kcal = f.get("kcal")
        n_agree = sum(1 for k, v in vals.items() if k not in (final, "tarif_model_ort") and agree(v, kcal, 0.2))
        if final == "turkomp" or (final == "tarif" and n_agree >= 2):
            guven = "yuksek"
        elif n_agree >= 1 and "kaynaklar_celisiyor" not in notes:
            guven = "orta"
        else:
            guven = "dusuk"
        o.update({"kcal_100g": kcal, "protein_100g": f.get("protein"), "yag_100g": f.get("yag"), "karb_100g": f.get("karb"),
                  "lif_100g": f.get("lif"), "kaynak": final, "dayanak": basis, "guven": guven, "notlar": notes, "kaynaklar": src})
        # makrolar secilen kaynakta yoksa modelden tamamla
        for mk in ("protein", "yag", "karb"):
            if o[f"{mk}_100g"] is None and e:
                o[f"{mk}_100g"] = r1(e[mk])
        # porsiyonlar: modelin olculeri (+ tarif porsiyonu bilgi olarak)
        ports = []
        if e:
            for p_ in e["porsiyonlar"][:4]:
                g = float(p_["gram"])
                if 1 <= g <= 1500 and p_["etiket"].strip():
                    ports.append({"etiket": p_["etiket"].strip(), "gram": round(g)})
        if not ports:
            ports = [{"etiket": "1 porsiyon", "gram": int(src.get("tarif", {}).get("porsiyon_g") or 200)}]
        o["porsiyonlar"] = ports
        o["kcal_porsiyon"] = round(kcal * ports[0]["gram"] / 100) if kcal else None
        o["kizartma"] = bool(e and e.get("yag_emilimi"))
        result.append(o)

    # ---- temsilci tarifler: malzeme dokumu
    if rep_ids:
        ids = set(rep_ids.values())
        lg = pq.read_table(OUT / "line_grams.parquet").to_pandas()
        lg = lg[lg.recipe_id.isin(ids)]
        pl = pq.read_table(OUT / "parsed_lines.parquet", columns=["recipe_id", "line_no", "raw", "kind"]).to_pandas()
        pl = pl[pl.recipe_id.isin(ids) & (pl.kind == "ingredient")].reset_index(drop=True)
        lg = lg.reset_index(drop=True)
        by = {}
        for rid in ids:
            a = pl[pl.recipe_id == rid].reset_index(drop=True)
            b = lg[lg.recipe_id == rid].reset_index(drop=True)
            rows = []
            for i in range(min(len(a), len(b))):
                rows.append({"metin": a.raw[i], "malzeme": None if pd.isna(b.canonical[i]) else str(b.canonical[i]),
                             "gram": r1(b.grams[i]), "kcal": r1(b.kcal[i], 0)})
            by[rid] = rows
        info = m.set_index("recipe_id")
        for o in result:
            rid = rep_ids.get(o["key"])
            if rid:
                r = info.loc[rid]
                o["ornek_tarif"] = {"recipe_id": rid, "baslik": r.title, "kisi": r1(r.servings, 0), "kcal_porsiyon": r1(r.kcal_serving, 0),
                                    "kcal_100g": r1(r.kcal_100g), "pismis_g": r1(r.cooked_g, 0), "malzemeler": by.get(rid, [])}

    (OUT / "dish_calories.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    flat = pd.DataFrame([{**{k: v for k, v in o.items() if k not in ("kaynaklar", "porsiyonlar", "ornek_tarif", "notlar")},
                          "tarif_kcal": o["kaynaklar"].get("tarif", {}).get("kcal"), "tarif_n": o["kaynaklar"].get("tarif", {}).get("n"),
                          "tarif_p25": o["kaynaklar"].get("tarif", {}).get("p25"), "tarif_p75": o["kaynaklar"].get("tarif", {}).get("p75"),
                          "tarif_porsiyon_g": o["kaynaklar"].get("tarif", {}).get("porsiyon_g"),
                          "tarif_kcal_porsiyon": o["kaynaklar"].get("tarif", {}).get("kcal_porsiyon"),
                          "turkomp_kcal": o["kaynaklar"].get("turkomp", {}).get("kcal"), "model_kcal": o["kaynaklar"].get("model", {}).get("kcal"),
                          "hazir_kcal": o["kaynaklar"].get("hazir_tablo", {}).get("kcal"),
                          "porsiyon": "; ".join(f"{p['etiket']}={p['gram']}g" for p in o["porsiyonlar"]),
                          "ornek_tarif": (o.get("ornek_tarif") or {}).get("baslik")} for o in result])
    flat.to_csv(OUT / "dish_calories.csv", index=False, encoding="utf-8-sig")

    # ---- ozet ve model dogrulamasi
    print("\nsinif:", len(flat), "| son deger kaynagi:", flat.kaynak.value_counts(dropna=False).to_dict(), "| guven:", flat.guven.value_counts().to_dict())
    v = flat[flat.turkomp_kcal.notna() & flat.tarif_kcal.notna() & (flat.tip != "ham_gida_temel")]
    print("\nTARIF HESABI vs TURKOMP (ayni yemek, 100 g):")
    for r in v.itertuples():
        print(f"  {r.ad:<24} tarif {r.tarif_kcal:>6} (n={int(r.tarif_n)}, p25-p75 {r.tarif_p25}-{r.tarif_p75}) | TurKomp {r.turkomp_kcal:>6} | model {r.model_kcal} | oran {r.tarif_kcal / r.turkomp_kcal:.2f}")
    w = flat[flat.tarif_kcal.notna() & flat.model_kcal.notna() & (flat.tip != "ham_gida_temel") & (flat.tarif_n >= 5)]
    ratio = w.tarif_kcal / w.model_kcal
    print(f"\nTARIF HESABI vs MODEL TAHMINI: {len(w)} sinif | oran medyan {ratio.median():.2f} | ±%20 icinde {int(((ratio > 0.8) & (ratio < 1.25)).sum())} "
          f"| ±%33 icinde {int(((ratio > 0.75) & (ratio < 1.333)).sum())} | 1.5 kattan fazla sapan {int(((ratio > 1.5) | (ratio < 0.667)).sum())}")
    w = w.assign(oran=ratio).sort_values("oran")
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 28)
    print(pd.concat([w.head(12), w.tail(12)])[["ad", "tarif_kcal", "tarif_n", "tarif_p25", "tarif_p75", "model_kcal", "hazir_kcal", "oran", "kaynak", "guven"]].to_string(index=False))
    print("\nkullanim:", {k: {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v_.items()} for k, v_ in usage_summary().items() if k == "yemek-porsiyon"})


if __name__ == "__main__":
    main()
