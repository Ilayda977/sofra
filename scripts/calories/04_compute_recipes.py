"""Adim 4: her tarif icin toplam kalori ve makrolar (malzeme -> gram -> besin degeri).

Girdi : parsed_lines.parquet, recipes_index.parquet, name_map.csv, ingredient_table.csv
Cikti : data/processed/calories/recipe_calories.parquet   tarif basina: toplam kcal/makro, kutle bilesenleri, kapsam, guven
        data/processed/calories/line_grams.parquet        satir basina: kanonik malzeme, gram, kcal, nasil bulundugu
        data/processed/calories/unresolved_names.csv      grama cevrilemeyen adlar (siklik sirali)
        data/processed/calories/validation.json           sitelerin verdigi kaloriyle karsilastirma
Varsayimlar nefis/grams.py icinde. Kullanim: python -I scripts/calories/04_compute_recipes.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nefis import grams as G  # noqa: E402

OUT = ROOT / "data" / "processed" / "calories"
NUTR = ["kcal", "protein", "yag", "karb", "lif"]


def main() -> None:
    tab = pd.read_csv(OUT / "ingredient_table.csv", keep_default_na=False)
    tab = tab.drop_duplicates("canonical").reset_index(drop=True)
    for name, fields in G.MANUAL_OVERRIDES.items():
        for field, value in fields.items():
            tab.loc[tab.canonical == name, field] = value
    canon_list = tab.canonical.tolist()
    cidx = {c: i for i, c in enumerate(canon_list)}
    nmap = pd.read_csv(OUT / "name_map.csv", keep_default_na=False)
    known = {n: c for n, c in zip(nmap.name, nmap.canonical) if c in cidx}
    nonfood = {n for n, c in zip(nmap.name, nmap.canonical) if not c}
    tail = G.TailMatcher(known)

    cols = ["recipe_id", "line_no", "kind", "qty", "unit", "size", "heaped", "adjust", "name", "note_amount", "note_unit", "vague", "purpose"]
    t = pq.read_table(OUT / "parsed_lines.parquet", columns=cols,
                      read_dictionary=["recipe_id", "kind", "unit", "size", "heaped", "name", "note_unit", "vague", "purpose"])
    df = t.to_pandas()
    del t
    df = df[df.kind == "ingredient"].reset_index(drop=True)
    n = len(df)

    # ---- ad -> kanonik (benzersiz adlar uzerinden)
    cats = df.name.cat.categories
    code_canon = np.full(len(cats), -1, dtype=np.int32)       # -1 cozulmedi, -2 gida degil
    how_cat = np.zeros(len(cats), dtype=np.int8)               # 1 dogrudan, 2 kuyruk eslesmesi
    for i, nm in enumerate(cats):
        if nm in known:
            code_canon[i], how_cat[i] = cidx[known[nm]], 1
        elif nm in nonfood:
            code_canon[i] = -2
        else:
            hit = tail.match(nm)
            if hit:
                code_canon[i], how_cat[i] = cidx[hit], 2
    ncode = df.name.cat.codes.to_numpy()
    ci = code_canon[ncode]                                     # satir -> kanonik indeks
    how = how_cat[ncode]
    has = ci >= 0
    safe = np.where(has, ci, 0)

    def col(name: str) -> np.ndarray:
        return pd.to_numeric(tab[name], errors="coerce").fillna(0).to_numpy(dtype=np.float64)[safe] * has

    g_cup, g_spoon = col("g_su_bardagi"), col("g_yemek_kasigi")
    tur = tab.tur.to_numpy()[safe]
    is_water = has & (tur == "su")

    qty = df.qty.to_numpy(dtype=np.float64)
    unit = df.unit.astype(object).to_numpy()
    size = df["size"].astype(object).to_numpy()
    heaped = df.heaped.astype(object).to_numpy()
    adjust = np.nan_to_num(df.adjust.to_numpy(dtype=np.float64), nan=1.0)
    note = df.note_amount.to_numpy(dtype=np.float64)
    note_unit = df.note_unit.astype(object).to_numpy()
    purpose = df.purpose.astype(object).to_numpy()
    vague = df.vague.astype(object).to_numpy()
    has_qty = ~np.isnan(qty)

    grams = np.full(n, np.nan)
    method = np.full(n, "", dtype=object)
    dens = np.where(g_cup > 0, g_cup / 200.0, 1.0)             # g/ml

    # kutle ve hacim (acik)
    for u, f in (("g", 1.0), ("kg", 1000.0)):
        m = has_qty & (unit == u)
        grams[m], method[m] = qty[m] * f, "kutle"
    for u, f in (("ml", 1.0), ("l", 1000.0)):
        m = has_qty & (unit == u) & has
        grams[m], method[m] = qty[m] * f * dens[m], "hacim"
    # bardak / kasik
    for u, r in G.CUP_RATIO.items():
        if u == "kase":
            continue
        m = has_qty & (unit == u) & has & (g_cup > 0)
        hf = np.where(heaped[m] == "tepeleme", G.HEAP_FACTOR_CUP["tepeleme"], 1.0)
        grams[m], method[m] = qty[m] * r * g_cup[m] * adjust[m] * hf, "bardak"
    for u, r in G.SPOON_RATIO.items():
        m = has_qty & (unit == u) & has & (g_spoon > 0)
        hf = np.where(heaped[m] == "tepeleme", G.HEAP_FACTOR_SPOON["tepeleme"], np.where(heaped[m] == "silme", G.HEAP_FACTOR_SPOON["silme"], 1.0))
        grams[m], method[m] = qty[m] * r * g_spoon[m] * adjust[m] * hf, "kasik"
    # sayilabilir birimler
    for u, field in G.UNIT_FIELD.items():
        m = has_qty & (unit == u) & has
        if not m.any():
            continue
        w = col(field)
        for fb in G.UNIT_FALLBACK_FIELDS.get(u, []):
            w = np.where(w > 0, w, col(fb))
        if u == "kase":
            w = np.where(w > 0, w, G.CUP_RATIO["kase"] * g_cup)
        if u == "avuc":
            w = np.where(w > 0, w, G.AVUC_CUP_RATIO * g_cup)
        if u in G.UNIT_FALLBACK_G:
            w = np.where(w > 0, w, G.UNIT_FALLBACK_G[u])
        sf = np.ones(n)
        if u in ("adet", "bas", "parca", "dilim"):
            sf = np.where(size == "buyuk", G.SIZE_FACTOR["buyuk"], np.where(size == "kucuk", G.SIZE_FACTOR["kucuk"], 1.0))
        ok = m & (w > 0)
        grams[ok], method[ok] = qty[ok] * w[ok] * sf[ok], "birim"
    for u, w in G.FIXED_UNIT_G.items():
        m = has_qty & (unit == u)
        grams[m], method[m] = qty[m] * w, "sabit"

    # satirda acik gram/ml yaziyorsa ("1 paket krema (200 ml)") onu kullan
    has_note = ~np.isnan(note) & has_qty & ~np.isin(unit, ["g", "kg", "ml", "l"])
    note_g = np.where(note_unit == "ml", note * dens, note)
    per_unit = np.isin(unit, ["paket", "adet", "kutu", "sise", "kase", "dilim", "parca", "bas"])
    m = has_note & per_unit & (qty <= 12)
    grams[m], method[m] = qty[m] * note_g[m], "not_birim"
    m = has_note & ~per_unit
    cur = grams[m]
    ratio = note_g[m] / np.where(np.isnan(cur) | (cur <= 0), np.nan, cur)
    use = np.isnan(cur) | ((ratio > 0.33) & (ratio < 3.0))
    idx = np.flatnonzero(m)[use]
    grams[idx], method[idx] = note_g[idx], "not_toplam"

    # ---- miktar yazilmamis satirlar: varsayilan
    default_g = col("varsayilan_g")
    default_g = np.clip(default_g, 0, 300)
    m = ~has_qty & has & np.isnan(grams)
    grams[m], method[m] = default_g[m], "varsayilan"
    # amaca gore: yaglama, bulama, haslama suyu
    m = has & (purpose == "yaglama")
    grams[m], method[m] = np.minimum(np.nan_to_num(grams[m], nan=G.GREASE_G), G.GREASE_G), "yaglama"
    m = has & (purpose == "bulama") & ~has_qty
    grams[m], method[m] = G.COAT_G, "bulama"
    m = has & (purpose == "hasla") & is_water
    grams[m], method[m] = 0.0, "haslama_suyu"

    # ---- tarif duzeyi: kizartma yagi ve "aldigi kadar un"
    rcode = df.recipe_id.cat.codes.to_numpy()
    n_rec = len(df.recipe_id.cat.categories)
    fry = has & (purpose == "kizartma")
    flour_vague = has & (vague == "aldigi_kadar") & np.isin(tab.canonical.to_numpy()[safe], ["un", "tam buğday unu", "siyez unu", "mısır unu"])
    base = np.nan_to_num(grams, nan=0.0) * (~fry) * (~flour_vague)
    mass_other = np.bincount(rcode, weights=base * ~is_water, minlength=n_rec)
    # un / islak orani: unu acik yazilmis hamur tariflerinden ogrenilir
    is_flour = has & (tab.canonical.to_numpy()[safe] == "un") & has_qty & ~np.isnan(grams)
    wet = has & np.isin(tur, ["su", "sivi"]) | (has & np.isin(tab.canonical.to_numpy()[safe], ["yumurta", "yoğurt", "tereyağı", "margarin"]))
    flour_g = np.bincount(rcode, weights=np.nan_to_num(grams, nan=0.0) * is_flour, minlength=n_rec)
    wet_g = np.bincount(rcode, weights=np.nan_to_num(grams, nan=0.0) * wet * (purpose != "hasla"), minlength=n_rec)
    dough = (flour_g >= 200) & (wet_g >= 120)
    ratio_flour = float(np.median(flour_g[dough] / wet_g[dough])) if dough.sum() > 100 else 1.3
    q25, q75 = (np.percentile(flour_g[dough] / wet_g[dough], [25, 75]) if dough.sum() > 100 else (1.0, 1.6))
    idx = np.flatnonzero(flour_vague)
    est = np.clip(ratio_flour * wet_g[rcode[idx]], 60, 1500)
    grams[idx], method[idx] = est, "un_tahmini"
    # kizartma yagi
    idx = np.flatnonzero(fry)
    absorbed = np.clip(G.FRY_ABSORB * mass_other[rcode[idx]], G.FRY_MIN_G, G.FRY_MAX_G)
    listed = grams[idx]
    grams[idx] = np.where(np.isnan(listed), absorbed, np.minimum(listed, absorbed))
    method[idx] = "kizartma_yagi"

    # ---- aykiri degerler
    resolved = ~np.isnan(grams)
    suspicious = resolved & (grams > 6000)
    grams_c = np.where(suspicious, np.nan, grams)
    resolved = ~np.isnan(grams_c)
    g0 = np.nan_to_num(grams_c, nan=0.0)

    nutr = {k: col(k) for k in NUTR}
    line_kcal = g0 * nutr["kcal"] / 100.0
    su_cekme = col("su_cekme")

    # ---- tarif toplamlari
    def rsum(w):
        return np.bincount(rcode, weights=w, minlength=n_rec)

    rec = pd.DataFrame({"recipe_id": df.recipe_id.cat.categories})
    rec["n_lines"] = np.bincount(rcode, minlength=n_rec)
    rec["n_resolved"] = rsum(resolved.astype(float)).astype(int)
    rec["n_nonfood"] = rsum((ci == -2).astype(float)).astype(int)
    rec["n_unknown_name"] = rsum((ci == -1).astype(float)).astype(int)
    rec["n_default"] = rsum((method == "varsayilan").astype(float)).astype(int)
    rec["n_suspicious"] = rsum(suspicious.astype(float)).astype(int)
    rec["flour_estimated"] = rsum((method == "un_tahmini").astype(float)) > 0
    for k in NUTR:
        rec[f"total_{k}"] = rsum(g0 * nutr[k] / 100.0)
    rec["kcal_default"] = rsum(line_kcal * (method == "varsayilan"))
    rec["kcal_flour_est"] = rsum(line_kcal * (method == "un_tahmini"))
    rec["mass_solid"] = rsum(g0 * ~is_water)
    rec["mass_water"] = rsum(g0 * is_water)
    rec["absorb_need"] = rsum(g0 * su_cekme)
    eff = rec.n_lines - rec.n_nonfood
    rec["coverage"] = np.where(eff > 0, rec.n_resolved / eff.clip(lower=1), 0.0).clip(0, 1)

    idx_df = pd.read_parquet(OUT / "recipes_index.parquet")
    rec = idx_df.merge(rec, on="recipe_id", how="left")
    # "1 kisilik" yazip aslinda bir tepsi/kavanoz olan tarifler: toplam kalori tek porsiyon olamayacak kadar yuksekse kisi sayisi bilinmiyor say
    rec["servings_raw"] = rec.servings
    rec.loc[(rec.servings == 1) & (rec.total_kcal > 1500), "servings"] = np.nan
    rec["kcal_serving"] = np.where(rec.servings > 0, rec.total_kcal / rec.servings, np.nan)
    # guven: tum satirlar cozulmus, varsayilan/tahmin payi dusuk, aykiri yok
    share_soft = (rec.kcal_default + rec.kcal_flour_est) / rec.total_kcal.clip(lower=1)
    rec["confidence"] = np.select(
        [(rec.coverage >= 0.999) & (share_soft <= 0.15) & (rec.n_suspicious == 0) & (rec.n_lines >= 3),
         (rec.coverage >= 0.85) & (share_soft <= 0.35) & (rec.n_suspicious == 0) & (rec.n_lines >= 3)],
        ["yuksek", "orta"], default="dusuk")
    rec.to_parquet(OUT / "recipe_calories.parquet", index=False)

    lines = pd.DataFrame({
        "recipe_id": df.recipe_id, "line_no": df.line_no,
        "canonical": pd.Categorical.from_codes(np.where(has, ci, -1), categories=canon_list),
        "grams": grams_c.astype(np.float32), "kcal": np.where(resolved, line_kcal, np.nan).astype(np.float32),
        "method": pd.Categorical(method), "match": how.astype(np.int8),
    })
    lines.to_parquet(OUT / "line_grams.parquet", index=False, compression="zstd")

    # ---- raporlar
    unres = df.loc[~resolved, ["name", "unit"]].copy()
    unres["neden"] = np.select([ci[~resolved] == -2, ci[~resolved] == -1, suspicious[~resolved]], ["gida_degil", "ad_cozulmedi", "aykiri_miktar"], default="birim_agirligi_yok")
    top = unres.groupby(["name", "neden"], observed=True).size().reset_index(name="satir").sort_values("satir", ascending=False)
    top.head(3000).to_csv(OUT / "unresolved_names.csv", index=False, encoding="utf-8-sig")

    print(f"satir: {n:,} | grama cevrilen: {resolved.sum():,} (%{resolved.mean() * 100:.1f})")
    print("yontem dagilimi (%):", (pd.Series(method[resolved]).value_counts(normalize=True) * 100).round(1).to_dict())
    print("cozulmeyen nedenler (%):", (unres.neden.value_counts() / n * 100).round(2).to_dict())
    print("ad eslesmesi: dogrudan %{:.1f} | kuyruk %{:.1f} | gida degil %{:.2f} | cozulmedi %{:.1f}".format(
        (how == 1).mean() * 100, (how == 2).mean() * 100, (ci == -2).mean() * 100, (ci == -1).mean() * 100))
    print(f"un/islak orani (ogrenilen): medyan {ratio_flour:.2f} (p25 {q25:.2f}, p75 {q75:.2f}), {int(dough.sum()):,} hamur tarifinden | "
          f"unu tahmin edilen tarif: {int(rec.flour_estimated.sum()):,}")
    print("tarif guveni:", rec.confidence.value_counts().to_dict())
    print("en sik cozulmeyen:", ", ".join(f"{a}[{b}]({c})" for a, b, c in top.head(40).itertuples(index=False)))

    # ---- dogrulama: sitenin kendi kalorisi
    v = rec[rec.site_kcal.notna() & (rec.site_kcal >= 30) & (rec.site_kcal <= 2500) & rec.kcal_serving.notna() & (rec.kcal_serving > 0)].copy()
    val = {}
    for label, d in (("tum", v), ("guven_yuksek", v[v.confidence == "yuksek"]), ("guven_orta", v[v.confidence == "orta"]),
                     ("guven_dusuk", v[v.confidence == "dusuk"]), ("tam_makrolu(nefis)", v[v.site_protein.notna()]),
                     ("sadece_kalori", v[v.site_protein.isna()])):
        if len(d) < 20:
            continue
        r = d.kcal_serving / d.site_kcal
        val[label] = {"n": int(len(d)), "oran_medyan": round(float(r.median()), 3), "oran_p25": round(float(r.quantile(.25)), 3),
                      "oran_p75": round(float(r.quantile(.75)), 3),
                      "icinde_20": round(float(((r > 0.8) & (r < 1.25)).mean() * 100), 1),
                      "icinde_33": round(float(((r > 0.75) & (r < 1.333)).mean() * 100), 1),
                      "icinde_2x": round(float(((r > 0.5) & (r < 2.0)).mean() * 100), 1),
                      "spearman": round(float(d[["kcal_serving", "site_kcal"]].corr(method="spearman").iloc[0, 1]), 3)}
    # kategoriye gore: "porsiyon" kisi basi tabak olan yemeklerde (corba, et) site ile ayni sey olculur;
    # hamur isi / tatlida site cogunlukla dilim-adet kalorisi verir, tarifteki sayi ise kisi sayisidir.
    vh = v[v.confidence == "yuksek"].assign(oran=lambda d: d.kcal_serving / d.site_kcal)
    by_cat = vh.groupby("category").oran.agg(["median", "size"])
    by_cat = by_cat[by_cat["size"] >= 60].sort_values("median")
    val["kategori"] = [{"kategori": k, "n": int(r["size"]), "oran_medyan": round(float(r["median"]), 2)} for k, r in by_cat.iterrows()]
    plate = vh[vh.category.isin(["Çorba", "Et", "Diyet Yemekleri", "Diyet Yemek Tarifleri", "Pilav", "Sütlü Tatlı", "Köfte", "Sebze", "Zeytinyağlı", "Bakliyat", "Salata", "Meze"])]
    if len(plate) >= 50:
        r = plate.oran
        val["tabak_yemekleri"] = {"n": int(len(plate)), "oran_medyan": round(float(r.median()), 3), "oran_p25": round(float(r.quantile(.25)), 3),
                                  "oran_p75": round(float(r.quantile(.75)), 3), "icinde_20": round(float(((r > 0.8) & (r < 1.25)).mean() * 100), 1),
                                  "icinde_33": round(float(((r > 0.75) & (r < 1.333)).mean() * 100), 1),
                                  "icinde_2x": round(float(((r > 0.5) & (r < 2.0)).mean() * 100), 1),
                                  "spearman": round(float(plate[["kcal_serving", "site_kcal"]].corr(method="spearman").iloc[0, 1]), 3)}
    (OUT / "validation.json").write_text(json.dumps(val, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nDOGRULAMA (hesap / sitenin kalorisi, porsiyon basina):")
    print("  kategoriye gore oran medyani:", ", ".join(f"{c['kategori']} {c['oran_medyan']} (n={c['n']})" for c in val.get("kategori", [])))
    for k, s in val.items():
        if k == "kategori":
            continue
        print(f"  {k:<20} n={s['n']:>5} | oran medyan {s['oran_medyan']:.2f} (p25 {s['oran_p25']:.2f}, p75 {s['oran_p75']:.2f}) | "
              f"±%20 icinde %{s['icinde_20']} | ±%33 icinde %{s['icinde_33']} | 2 kat icinde %{s['icinde_2x']} | spearman {s['spearman']}")


if __name__ == "__main__":
    main()
