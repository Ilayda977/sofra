"""Foto siniflarini tariflere ve kalori kaynaklarina baglayan ana tablo.

Her foto sinifi (modelin taniyabilecegi yemek) icin:
  - kac sette / kac foto var
  - 175K tarif setinde basligi eslesen tarif sayisi
  - nefisyemektarifleri 800K baslik listesinde kac kez geciyor (populerlik)
  - 175K'daki kalorili tariflerden porsiyon basi kcal medyani (n ile)
  - elle kurasyonlu tablodan kcal/100g + porsiyon gram + kcal/porsiyon
  - TurKomp'ta dogrudan karsiligi varsa kcal/100g
Eslesme baslikta ifade aramasiyla yapilir: yaklasik gostergedir, kesin eslesme degildir.
Cikti: data/processed/dish_master.csv
Kullanim: python -I scripts/build_dish_master.py
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
P = ROOT / "data" / "processed"
TR = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")


def norm(s) -> str:
    s = str(s).replace("İ", "i").replace("I", "ı").lower().translate(TR)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


# anahtar -> (Turkce ad, [baslikta aranacak ifadeler (ascii)], dunya_mutfagi_mi)
D = {
    "kuru_fasulye": ("Kuru Fasulye", ["kuru fasulye"]), "yaprak_sarma": ("Yaprak Sarma", ["yaprak sarma"]),
    "icli_kofte": ("İçli Köfte", ["icli kofte"]), "manti": ("Mantı", ["manti"]),
    "biber_dolmasi": ("Biber Dolması", ["biber dolma"]), "cig_kofte": ("Çiğ Köfte", ["cig kofte", "cigkofte"]),
    "hamsi_tava": ("Hamsi Tava", ["hamsi tava", "hamsi kizartma", "hamsi"]),
    "ispanak_yemegi": ("Ispanak Yemeği", ["ispanak yemegi", "kiymali ispanak", "pirincli ispanak"]),
    "kisir": ("Kısır", ["kisir"]), "enginar": ("Enginar", ["enginar"]),
    "hunkar_begendi": ("Hünkar Beğendi", ["hunkar begendi", "hunkarbegendi"]), "baklava": ("Baklava", ["baklava"]),
    "kebap": ("Kebap (genel)", ["kebap", "kebabi"]), "borek": ("Börek (genel)", ["borek", "boregi"]),
    "lokum": ("Lokum", ["lokum"]), "karniyarik": ("Karnıyarık", ["karniyarik"]), "lahmacun": ("Lahmacun", ["lahmacun"]),
    "pirinc_pilavi": ("Pirinç Pilavı", ["pirinc pilavi", "sehriyeli pilav", "tereyagli pilav"]),
    "taze_fasulye": ("Taze Fasulye", ["taze fasulye", "zeytinyagli fasulye"]), "et_sote": ("Et Sote", ["et sote"]),
    "simit": ("Simit", ["simit"]), "mucver": ("Mücver", ["mucver"]),
    "brokoli": ("Brokoli", ["brokoli"]), "pirasa": ("Pırasa", ["pirasa"]), "kalburabasti": ("Kalburabastı", ["kalburabasti", "kalbura basti"]),
    "adana_kebap": ("Adana Kebap", ["adana kebap", "adana kebabi"]), "barbunya": ("Barbunya", ["barbunya"]),
    "bezelye_yemegi": ("Bezelye Yemeği", ["bezelye yemegi", "etli bezelye", "zeytinyagli bezelye"]),
    "coban_salatasi": ("Çoban Salatası", ["coban salata"]), "domates_corbasi": ("Domates Çorbası", ["domates corbasi"]),
    "doner": ("Döner", ["doner"]), "kokorec": ("Kokoreç", ["kokorec"]), "lokma": ("Lokma", ["lokma"]),
    "mercimek_corbasi": ("Mercimek Çorbası", ["mercimek corbasi"]), "mercimek_koftesi": ("Mercimek Köftesi", ["mercimek kofte"]),
    "mercimek_yemegi": ("Mercimek Yemeği", ["mercimek yemegi", "yesil mercimek"]),
    "nohut_yemegi": ("Nohut Yemeği", ["nohut yemegi", "etli nohut"]), "patates_puresi": ("Patates Püresi", ["patates puresi"]),
    "patates_salatasi": ("Patates Salatası", ["patates salatasi"]), "su_boregi": ("Su Böreği", ["su boregi"]),
    "sucuklu_yumurta": ("Sucuklu Yumurta", ["sucuklu yumurta"]), "sutlac": ("Sütlaç", ["sutlac"]),
    "tas_kebabi": ("Tas Kebabı", ["tas kebabi", "tas kebap"]), "menemen": ("Menemen", ["menemen"]),
    "yayla_corbasi": ("Yayla Çorbası", ["yayla corbasi"]), "sandvic": ("Sandviç", ["sandvic"]),
    "kazandibi": ("Kazandibi", ["kazandibi", "kazan dibi"]), "sehriye_corbasi": ("Şehriye Çorbası", ["sehriye corbasi"]),
    "tarhana_corbasi": ("Tarhana Çorbası", ["tarhana corbasi"]), "patates_yemegi": ("Patates Yemeği", ["patates yemegi", "etli patates"]),
    "omlet": ("Omlet", ["omlet"]), "iskender": ("İskender", ["iskender"]), "tavuk_sote": ("Tavuk Sote", ["tavuk sote"]),
    "anne_koftesi": ("Anne Köftesi", ["anne koftesi", "ev koftesi", "kuru kofte", "izgara kofte"]),
    "kiymali_pide": ("Kıymalı Pide", ["kiymali pide"]), "cacik": ("Cacık", ["cacik"]), "tantuni": ("Tantuni", ["tantuni"]),
    "mumbar_dolmasi": ("Mumbar Dolması", ["mumbar", "bumbar"]), "kemal_pasa_tatlisi": ("Kemalpaşa Tatlısı", ["kemalpasa", "kemal pasa"]),
    "bamya_yemegi": ("Bamya Yemeği", ["bamya"]), "cipura": ("Çipura", ["cipura"]), "tulumba_tatlisi": ("Tulumba Tatlısı", ["tulumba"]),
    "gozleme": ("Gözleme", ["gozleme"]), "levrek": ("Levrek", ["levrek"]), "bulgur_pilavi": ("Bulgur Pilavı", ["bulgur pilavi"]),
    "sahlep": ("Sahlep", ["sahlep", "salep"]), "patlican_kebabi": ("Patlıcan Kebabı", ["patlican kebabi", "patlican kebap"]),
    "izmir_kofte": ("İzmir Köfte", ["izmir kofte"]), "beyaz_lahana_sarmasi": ("Beyaz Lahana Sarması", ["lahana sarma"]),
    "haslanmis_yumurta": ("Haşlanmış Yumurta", ["haslanmis yumurta"]), "midye_tava": ("Midye Tava", ["midye tava"]),
    "salcali_makarna": ("Salçalı Makarna", ["salcali makarna"]), "peynirli_borek": ("Peynirli Börek", ["peynirli borek"]),
    "kiymali_borek": ("Kıymalı Börek", ["kiymali borek"]), "bruksel_lahanasi": ("Brüksel Lahanası", ["bruksel lahana"]),
    "yogurtlu_makarna": ("Yoğurtlu Makarna", ["yogurtlu makarna"]), "karnabahar": ("Karnabahar", ["karnabahar"]),
    "asure": ("Aşure", ["asure"]), "midye_dolma": ("Midye Dolma", ["midye dolma"]),
    "ayran": ("Ayran", ["ayran"]), "cay": ("Çay", ["cay"]), "turk_kahvesi": ("Türk Kahvesi", ["turk kahvesi"]),
    "tursu": ("Turşu", ["tursu"]), "ekmek": ("Ekmek", ["ekmek"]), "yogurt": ("Yoğurt", ["yogurt"]),
    "yesil_zeytin": ("Yeşil Zeytin", ["yesil zeytin"]), "siyah_zeytin": ("Siyah Zeytin", ["siyah zeytin"]),
    # ham gidalar (meyve/sebze): tarif basligi eslesmesi anlamsiz, kalori icin TurKomp kullanilir
    "cilek": ("Çilek", ["cilek"]), "erik": ("Erik", ["erik"]), "kavun": ("Kavun", ["kavun"]), "kayisi": ("Kayısı", ["kayisi"]),
    "kiraz": ("Kiraz", ["kiraz"]), "mango": ("Mango", ["mango"]), "portakal": ("Portakal", ["portakal"]),
    "salatalik": ("Salatalık", ["salatalik", "hiyar"]), "uzum": ("Üzüm", ["uzum"]), "elma": ("Elma", ["elma"]),
    "seftali": ("Şeftali", ["seftali"]), "havuc": ("Havuç", ["havuc"]), "domates": ("Domates", ["domates"]),
    "avokado": ("Avokado", ["avokado"]), "kivi": ("Kivi", ["kivi"]), "karpuz": ("Karpuz", ["karpuz"]), "armut": ("Armut", ["armut"]),
    "nar": ("Nar", ["nar"]), "incir": ("İncir", ["incir"]), "muz": ("Muz", ["muz"]),
    "limon": ("Limon", ["limon"]), "ananas": ("Ananas", ["ananas"]), "peynir": ("Peynir", ["beyaz peynir", "peynir"]),
    "meyve_suyu": ("Meyve Suyu", ["meyve suyu"]), "misir": ("Mısır", ["misir"]), "kola": ("Kola", ["kola"]),
    "kraker": ("Kraker", ["kraker"]), "patlamis_misir": ("Patlamış Mısır", ["patlamis misir"]),
    # dunya mutfagi (cogu Food-101 kokenli)
    "pasta": ("Yaş Pasta", ["yas pasta", "pasta"], True), "karides": ("Karides", ["karides"], True),
    "muffin_kek": ("Muffin", ["muffin"], True), "kurabiye": ("Kurabiye", ["kurabiye"], True), "somon": ("Somon", ["somon"], True),
    "balik_ve_patates": ("Balık ve Patates (Fish & Chips)", ["fish and chips", "balik ve patates"], True),
    "biftek": ("Biftek", ["biftek"], True), "burrito": ("Burrito", ["burrito"], True), "cannoli": ("Cannoli", ["cannoli"], True),
    "cheesecake": ("Cheesecake", ["cheesecake", "cizkek"], True), "churros": ("Churros", ["churros"], True),
    "cikolatali_pasta": ("Çikolatalı Pasta", ["cikolatali pasta"], True), "cilekli_pasta": ("Çilekli Pasta", ["cilekli pasta"], True),
    "cin_boregi": ("Çin Böreği", ["cin boregi"], True), "creme_brulee": ("Krem Brüle", ["creme brulee", "krem brule"], True),
    "cup_cakes": ("Cupcake", ["cupcake", "cup cake"], True), "dana_kaburga_biftek": ("Dana Kaburga / Antrikot", ["dana kaburga", "antrikot"], True),
    "dondurma": ("Dondurma", ["dondurma"], True), "donuts": ("Donut", ["donut"], True), "dumplings": ("Dumpling", ["dumpling"], True),
    "elmali_turta": ("Elmalı Turta", ["elmali turta"], True), "eriste": ("Erişte", ["eriste"], True), "falafel": ("Falafel", ["falafel"], True),
    "fransiz_sogan_corbasi": ("Soğan Çorbası", ["sogan corbasi"], True), "fransiz_tostu": ("Fransız Tostu", ["fransiz tostu"], True),
    "hamburger": ("Hamburger", ["hamburger"], True), "havuclu_kek": ("Havuçlu Kek", ["havuclu kek"], True),
    "hot_dog": ("Hot Dog / Sosisli", ["hot dog", "sosisli sandvic"], True), "hummus": ("Humus", ["humus"], True),
    "izgara_somon": ("Izgara Somon", ["izgara somon", "somon izgara", "somon"], True),
    "kalamar_kizartmasi": ("Kalamar Tava", ["kalamar"], True), "lasagna": ("Lazanya", ["lazanya"], True),
    "mac_and_cheese": ("Peynirli Makarna (Mac & Cheese)", ["mac and cheese", "peynirli makarna"], True),
    "midye": ("Midye", ["midye"], True), "nachos": ("Nachos", ["nachos"], True), "paella": ("Paella", ["paella"], True),
    "pankek": ("Pankek", ["pankek"], True), "patates_kizartmasi": ("Patates Kızartması", ["patates kizartma"], True),
    "pizza": ("Pizza", ["pizza"], True), "ramen": ("Ramen", ["ramen"], True), "ravioli": ("Ravioli", ["ravioli"], True),
    "risotto": ("Risotto", ["risotto"], True), "sesar_salatasi": ("Sezar Salata", ["sezar salata", "sesar salata"], True),
    "sogan_halkasi": ("Soğan Halkası", ["sogan halkasi"], True), "spagetti": ("Spagetti", ["spagetti"], True),
    "susi": ("Suşi", ["susi", "sushi"], True), "taco": ("Taco", ["taco"], True), "tavuk_kanat": ("Tavuk Kanat", ["tavuk kanat", "kanat"], True),
    "tiramisu": ("Tiramisu", ["tiramisu"], True), "waffle": ("Waffle", ["waffle"], True), "yunan_salatasi": ("Yunan Salatası", ["yunan salatasi"], True),
}


# tarif basligindan kalori cikarmanin anlamsiz oldugu siniflar (ham gida / temel urun / icecek)
RAW_FOODS = {"cilek", "erik", "kavun", "kayisi", "kiraz", "mango", "portakal", "salatalik", "uzum", "elma", "seftali", "havuc",
             "domates", "avokado", "kivi", "karpuz", "armut", "nar", "incir", "muz", "brokoli", "karnabahar", "bruksel_lahanasi",
             "limon", "ananas", "peynir", "meyve_suyu", "misir", "kola", "kraker", "patlamis_misir",
             "ayran", "cay", "turk_kahvesi", "tursu", "ekmek", "yogurt", "yesil_zeytin", "siyah_zeytin", "haslanmis_yumurta"}


def rx(phrases):
    # sozcuk basinda baslasin, sonuna ek gelebilsin (kofte -> koftesi)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in phrases) + ")")


def main() -> None:
    inv = pd.read_csv(P / "images" / "class_inventory.csv")
    ds_cols = [c for c in inv.columns if c not in ("anahtar", "set_sayisi", "en_cok_foto_tek_sette")]

    titles = []
    for split in ("train", "validation", "test"):
        with open(RAW / "recipes" / "mmkocak__turkish-recipes-175K" / "data" / f"{split}.jsonl", encoding="utf-8") as fh:
            titles += [norm(json.loads(line)["title"]) for line in fh]
    titles = pd.Series(titles)

    nef_path = RAW / "recipes" / "kaggle__ezgicinkilic__turkish-recipe-sharing-platform-dataset" / "recipes_anon.csv"
    nef = pd.read_csv(nef_path, usecols=["tarif_adi"])["tarif_adi"].map(norm)

    cal = pd.read_csv(P / "nutrition" / "recipe_calories_175k.csv")
    cal["nb"] = cal["baslik"].map(norm)
    cal = cal[(cal["kcal_porsiyon"] >= 30) & (cal["kcal_porsiyon"] <= 1500)]

    cur = pd.read_csv(P / "nutrition" / "dish_calories_curated.csv")
    cur["n"] = cur["ad"].map(norm)
    tk = pd.read_csv(P / "nutrition" / "turkomp_foods.csv")
    tk["n"] = tk["gida"].map(norm)

    rows = []
    for _, r in inv.iterrows():
        key = r["anahtar"]
        meta = D.get(key)
        name, phrases, world = (meta[0], meta[1], len(meta) > 2) if meta else (key.replace("_", " ").title(), [key.replace("_", " ")], None)
        pat = rx(phrases)
        raw = key in RAW_FOODS
        c = cal.iloc[0:0] if raw else cal[cal["nb"].str.contains(pat)]
        # kurasyon: once tam ad, yoksa ifadeyi iceren en kisa ad
        cm = cur[cur["n"].isin(phrases) | (cur["n"] == norm(name))]
        if cm.empty:
            cm = cur[cur["n"].str.contains(pat)].assign(L=lambda d: d["n"].str.len()).sort_values("L")
        tm = tk[tk["n"].str.contains(pat)].assign(L=lambda d: d["n"].str.len()).sort_values("L")
        rows.append({
            "anahtar": key, "ad": name, "tip": "ham_gida_temel" if raw else ("dunya_mutfagi" if world else "turk_yemegi"),
            "foto_set_sayisi": int(r["set_sayisi"]), "foto_en_cok_tek_sette": int(r["en_cok_foto_tek_sette"]),
            "foto_setleri": "; ".join(f"{c_}={int(r[c_])}" for c_ in ds_cols if r[c_] > 0),
            "tarif_175k": None if raw else int(titles.str.contains(pat).sum()),
            "baslik_nefis_800k": None if raw else int(nef.str.contains(pat).sum()),
            "kcal_porsiyon_medyan_tarif": round(c["kcal_porsiyon"].median()) if len(c) else None,
            "kcal_porsiyon_p25": round(c["kcal_porsiyon"].quantile(.25)) if len(c) >= 4 else None,
            "kcal_porsiyon_p75": round(c["kcal_porsiyon"].quantile(.75)) if len(c) >= 4 else None,
            "kalorili_tarif_n": len(c),
            "kurasyon_ad": cm.iloc[0]["ad"] if len(cm) else None,
            "kurasyon_kcal_100g": cm.iloc[0]["kcal_100g"] if len(cm) else None,
            "kurasyon_porsiyon": f"{cm.iloc[0]['porsiyon_etiket']} ({cm.iloc[0]['porsiyon_g']} g)" if len(cm) else None,
            "kurasyon_kcal_porsiyon": cm.iloc[0]["kcal_porsiyon"] if len(cm) else None,
            "turkomp_gida": tm.iloc[0]["gida"] if len(tm) else None,
            "turkomp_kcal_100g": tm.iloc[0]["kcal_100g"] if len(tm) else None,
            "arama_ifadeleri": " | ".join(phrases),
        })
    out = pd.DataFrame(rows)
    out.to_csv(P / "dish_master.csv", index=False, encoding="utf-8-sig")

    y = out[out["tip"] != "ham_gida_temel"]
    print("sinif:", len(out), "|", out["tip"].value_counts().to_dict())
    print(f"yemek siniflari: {len(y)} | 175K'da >=20 tarifi olan: {(y['tarif_175k'] >= 20).sum()} | kalorili tarifi n>=5: {(y['kalorili_tarif_n'] >= 5).sum()}")
    print(f"kurasyon kalorisi olan: {out['kurasyon_kcal_100g'].notna().sum()} | TurKomp karsiligi olan: {out['turkomp_kcal_100g'].notna().sum()}")
    none = out[(out['kalorili_tarif_n'] == 0) & out['kurasyon_kcal_100g'].isna() & out['turkomp_kcal_100g'].isna()]
    print("hic kalori kaynagi olmayan:", none["ad"].tolist())
    missing = [k for k in out["anahtar"] if k not in D]
    print("sozlukte olmayan anahtarlar:", missing)
    print("yazildi:", P / "dish_master.csv")


if __name__ == "__main__":
    main()
