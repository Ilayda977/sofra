"""Yemek siniflari sozlugu: foto setlerindeki sinif adlari, Turkce adlar, tarif basligi eslestirme ifadeleri,
pisirme grubu (pismis agirlik tahmini icin) ve ust sinif.

Tek dogruluk kaynagi: veri seti kurulumu, kalori hesabi ve arayuz bu dosyayi kullanir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .textnorm import fold, phrase_regex

# --------------------------------------------------------------------------- pisirme gruplari
# kati: su disindaki malzemelerin pisince kalan agirlik orani (buharlasma / yag-su kaybi)
# su  : tarife eklenen suyun yemekte kalan orani
COOK_GROUPS: dict[str, dict] = {
    # Oranlar pisirme verim tablolarindaki tipik agirlik kayiplarina gore secildi; TurKomp'ta olcumu bulunan
    # yemeklerle (sutlac, kazandibi, simit, yaprak sarma, baklava) karsilastirilarak yonu dogrulandi.
    "corba":           {"ad": "Çorba",                  "kati": 1.00, "su": 0.85},
    "sulu_yemek":      {"ad": "Sulu yemek",             "kati": 0.88, "su": 0.60},
    "sote":            {"ad": "Sote / tava",            "kati": 0.75, "su": 0.40},
    "firin_sebze":     {"ad": "Kızartılıp fırınlanan sebze yemeği", "kati": 0.70, "su": 0.50},
    "izgara_kizartma": {"ad": "Izgara / tava",          "kati": 0.70, "su": 0.25},
    "derin_kizartma":  {"ad": "Yağda kızartma",         "kati": 0.60, "su": 0.25},
    "dolma_sarma":     {"ad": "Dolma / sarma",          "kati": 0.92, "su": 0.70},
    "pilav":           {"ad": "Pilav",                  "kati": 0.97, "su": 0.80},
    "makarna":         {"ad": "Makarna / hamur yemeği", "kati": 0.97, "su": 0.85},
    "hamur_firin":     {"ad": "Hamur işi (fırın/sac)",  "kati": 0.93, "su": 0.55},
    "tatli_serbetli":  {"ad": "Şerbetli tatlı",         "kati": 0.93, "su": 0.40},
    "tatli_sutlu":     {"ad": "Sütlü tatlı",            "kati": 0.83, "su": 0.75},
    "kek_pasta":       {"ad": "Kek / pasta",            "kati": 0.90, "su": 0.50},
    "kurabiye":        {"ad": "Kurabiye",               "kati": 0.88, "su": 0.40},
    "salata_meze":     {"ad": "Salata / meze",          "kati": 1.00, "su": 1.00},
    "kahvaltilik":     {"ad": "Kahvaltılık",            "kati": 0.88, "su": 0.50},
    "icecek":          {"ad": "İçecek",                 "kati": 1.00, "su": 1.00},
    "ham":             {"ad": "Ham gıda / temel ürün",  "kati": 1.00, "su": 1.00},
}

T, D, H = "turk_yemegi", "dunya_mutfagi", "ham_gida_temel"


@dataclass(frozen=True)
class Dish:
    key: str
    ad: str
    tip: str
    grup: str
    ifadeler: tuple[str, ...]
    ust: str | None = None
    genel: bool = False                       # "kebap (genel)" gibi alt turleri olan genis sinif
    haric: tuple[str, ...] = field(default=())  # baslikta gecerse eslesme sayilmaz


def _d(key, ad, tip, grup, ifadeler, ust=None, genel=False, haric=()):
    return Dish(key, ad, tip, grup, tuple(ifadeler), ust, genel, tuple(haric))


_LIST = [
    # ---- Turk yemekleri
    _d("kuru_fasulye", "Kuru Fasulye", T, "sulu_yemek", ["kuru fasulye"], haric=["piyaz", "salata", "ezme", "çorba"]),
    _d("yaprak_sarma", "Yaprak Sarma", T, "dolma_sarma", ["yaprak sarma", "yaprak sarması", "yaprak dolma", "zeytinyağlı sarma", "etli sarma"]),
    _d("icli_kofte", "İçli Köfte", T, "izgara_kizartma", ["içli köfte"], haric=["çorba"]),
    _d("manti", "Mantı", T, "makarna", ["mantı"], haric=["çorba", "sahte", "yalancı", "tepsi mantısı", "yufka"]),
    _d("biber_dolmasi", "Biber Dolması", T, "dolma_sarma", ["biber dolma"]),
    _d("cig_kofte", "Çiğ Köfte", T, "salata_meze", ["çiğ köfte", "çiğköfte"]),
    _d("hamsi_tava", "Hamsi Tava", T, "izgara_kizartma", ["hamsi tava", "hamsi kızartma", "hamsi"], haric=["pilav", "buğulama", "çorba", "kuşu", "böreği", "ekmeği"]),
    _d("ispanak_yemegi", "Ispanak Yemeği", T, "sulu_yemek", ["ıspanak yemeği", "kıymalı ıspanak", "pirinçli ıspanak", "yumurtalı ıspanak", "zeytinyağlı ıspanak"]),
    _d("kisir", "Kısır", T, "salata_meze", ["kısır"]),
    _d("enginar", "Enginar (zeytinyağlı)", T, "sulu_yemek", ["zeytinyağlı enginar", "enginar dolma", "enginar yemeği", "enginar"], haric=["çorba", "salata"]),
    _d("hunkar_begendi", "Hünkar Beğendi", T, "sote", ["hünkar beğendi", "hünkarbeğendi"]),
    _d("baklava", "Baklava", T, "tatli_serbetli", ["baklava"], haric=["yufkasından", "yufkasıyla", "yufkasi ile", "böreği", "börek", "baklavalık"]),
    _d("kebap", "Kebap (türü belirsiz)", T, "izgara_kizartma", ["kebap"], genel=True),
    _d("borek", "Börek (türü belirsiz)", T, "hamur_firin", ["börek"], genel=True),
    _d("lokum", "Lokum", T, "tatli_serbetli", ["lokum"], haric=["kurabiye", "lokum gibi", "kek", "pilav", "rulo", "börek", "köfte", "et"]),
    _d("karniyarik", "Karnıyarık", T, "firin_sebze", ["karnıyarık"]),
    _d("lahmacun", "Lahmacun", T, "hamur_firin", ["lahmacun"]),
    _d("pirinc_pilavi", "Pirinç Pilavı", T, "pilav", ["pirinç pilavı", "şehriyeli pilav", "tereyağlı pilav", "sade pilav", "tane tane pilav"]),
    _d("taze_fasulye", "Taze Fasulye", T, "sulu_yemek", ["taze fasulye", "zeytinyağlı fasulye", "yeşil fasulye"], haric=["salata", "turşu", "kavurma"]),
    _d("et_sote", "Et Sote", T, "sote", ["et sote"]),
    _d("simit", "Simit", T, "hamur_firin", ["simit"], haric=["poğaça", "simit tadında", "tatlısı", "kebabı", "kebap", "köfte", "pizza", "tost"]),
    _d("mucver", "Mücver", T, "derin_kizartma", ["mücver"]),
    _d("pirasa", "Pırasa Yemeği", T, "sulu_yemek", ["pırasa yemeği", "zeytinyağlı pırasa", "kıymalı pırasa", "etli pırasa", "pırasa"], haric=["börek", "çorba", "köfte", "mücver", "kiş", "salata", "graten"]),
    _d("kalburabasti", "Kalburabastı", T, "tatli_serbetli", ["kalburabastı", "kalbura bastı"]),
    _d("adana_kebap", "Adana Kebap", T, "izgara_kizartma", ["adana kebap"], ust="kebap"),
    _d("barbunya", "Barbunya (pilaki/yemek)", T, "sulu_yemek", ["barbunya pilaki", "zeytinyağlı barbunya", "barbunya yemeği", "barbunya"], haric=["salata", "çorba", "ezme"]),
    _d("bezelye_yemegi", "Bezelye Yemeği", T, "sulu_yemek", ["bezelye yemeği", "etli bezelye", "zeytinyağlı bezelye", "kıymalı bezelye", "tavuklu bezelye"]),
    _d("coban_salatasi", "Çoban Salatası", T, "salata_meze", ["çoban salata"]),
    _d("domates_corbasi", "Domates Çorbası", T, "corba", ["domates çorbası"]),
    _d("doner", "Döner", T, "izgara_kizartma", ["döner"], haric=["sos", "ekmek", "lavaş"]),
    _d("kokorec", "Kokoreç", T, "izgara_kizartma", ["kokoreç"], haric=["tadında", "sahte", "yalancı", "mantar", "tavuk"]),
    _d("lokma", "Lokma Tatlısı", T, "tatli_serbetli", ["lokma tatlısı", "lokma"], haric=["et lokma", "lokmalık", "lokma lokma", "köfte", "tavuk", "kebap", "pilav"]),
    _d("mercimek_corbasi", "Mercimek Çorbası", T, "corba", ["mercimek çorbası"]),
    _d("mercimek_koftesi", "Mercimek Köftesi", T, "salata_meze", ["mercimek köfte"]),
    _d("mercimek_yemegi", "Yeşil Mercimek Yemeği", T, "sulu_yemek", ["mercimek yemeği", "yeşil mercimek"], haric=["çorba", "salata", "köfte", "pilav"]),
    _d("nohut_yemegi", "Nohut Yemeği", T, "sulu_yemek", ["nohut yemeği", "etli nohut", "nohut"], haric=["salata", "pilav", "çorba", "humus", "kavurma", "köfte", "dürüm", "cips", "kurabiye", "unu", "ezme"]),
    _d("patates_puresi", "Patates Püresi", T, "sulu_yemek", ["patates püresi"], haric=["köfte", "tavuk", "et ", "üzerinde", "yatağında", "ile", "eşliğinde"]),
    _d("patates_salatasi", "Patates Salatası", T, "salata_meze", ["patates salatası"]),
    _d("su_boregi", "Su Böreği", T, "hamur_firin", ["su böreği"], ust="borek", haric=["sahte", "yalancı", "tadında", "pratik"]),
    _d("sucuklu_yumurta", "Sucuklu Yumurta", T, "kahvaltilik", ["sucuklu yumurta"]),
    _d("sutlac", "Sütlaç", T, "tatli_sutlu", ["sütlaç"]),
    _d("tas_kebabi", "Tas Kebabı", T, "sulu_yemek", ["tas kebabı", "tas kebap"], ust="kebap"),
    _d("menemen", "Menemen", T, "kahvaltilik", ["menemen"], haric=["tadında", "soslu", "makarna", "pide", "börek"]),
    _d("yayla_corbasi", "Yayla Çorbası", T, "corba", ["yayla çorbası"]),
    _d("sandvic", "Sandviç", T, "kahvaltilik", ["sandviç"], haric=["ekmeği", "kurabiye", "pasta", "kek", "dondurma"]),
    _d("kazandibi", "Kazandibi", T, "tatli_sutlu", ["kazandibi", "kazan dibi"]),
    _d("sehriye_corbasi", "Şehriye Çorbası", T, "corba", ["şehriye çorbası"]),
    _d("tarhana_corbasi", "Tarhana Çorbası", T, "corba", ["tarhana çorbası"]),
    _d("patates_yemegi", "Patates Yemeği", T, "sulu_yemek", ["patates yemeği", "etli patates", "kıymalı patates", "sulu patates"]),
    _d("omlet", "Omlet", T, "kahvaltilik", ["omlet"]),
    _d("iskender", "İskender", T, "izgara_kizartma", ["iskender"], ust="kebap", haric=["sosu", "tadında"]),
    _d("tavuk_sote", "Tavuk Sote", T, "sote", ["tavuk sote"]),
    _d("anne_koftesi", "Köfte (ızgara/tava)", T, "izgara_kizartma", ["anne köftesi", "ev köftesi", "kuru köfte", "ızgara köfte", "tava köfte", "kasap köfte"]),
    _d("kiymali_pide", "Kıymalı Pide", T, "hamur_firin", ["kıymalı pide"]),
    _d("cacik", "Cacık", T, "salata_meze", ["cacık"]),
    _d("tantuni", "Tantuni", T, "sote", ["tantuni"]),
    _d("mumbar_dolmasi", "Mumbar Dolması", T, "dolma_sarma", ["mumbar", "bumbar"]),
    _d("kemal_pasa_tatlisi", "Kemalpaşa Tatlısı", T, "tatli_serbetli", ["kemalpaşa", "kemal paşa"]),
    _d("bamya_yemegi", "Bamya Yemeği", T, "sulu_yemek", ["bamya"], haric=["çorba", "turşu"]),
    _d("cipura", "Çipura", T, "izgara_kizartma", ["çipura"]),
    _d("tulumba_tatlisi", "Tulumba Tatlısı", T, "tatli_serbetli", ["tulumba"]),
    _d("gozleme", "Gözleme", T, "hamur_firin", ["gözleme"]),
    _d("levrek", "Levrek", T, "izgara_kizartma", ["levrek"]),
    _d("bulgur_pilavi", "Bulgur Pilavı", T, "pilav", ["bulgur pilavı"]),
    _d("sahlep", "Sahlep", T, "icecek", ["sahlep", "salep"], haric=["dondurma", "puding", "muhallebi", "kurabiye", "kek"]),
    _d("patlican_kebabi", "Patlıcan Kebabı", T, "firin_sebze", ["patlıcan kebabı", "patlıcan kebap", "patlıcanlı kebap"], ust="kebap"),
    _d("izmir_kofte", "İzmir Köfte", T, "sulu_yemek", ["izmir köfte"]),
    _d("beyaz_lahana_sarmasi", "Lahana Sarması", T, "dolma_sarma", ["lahana sarma", "lahana dolma"]),
    _d("midye_tava", "Midye Tava", T, "derin_kizartma", ["midye tava"]),
    _d("midye_dolma", "Midye Dolma", T, "dolma_sarma", ["midye dolma"]),
    _d("salcali_makarna", "Salçalı Makarna", T, "makarna", ["salçalı makarna", "domates soslu makarna", "soslu makarna"]),
    _d("peynirli_borek", "Peynirli Börek", T, "hamur_firin", ["peynirli börek"], ust="borek"),
    _d("kiymali_borek", "Kıymalı Börek", T, "hamur_firin", ["kıymalı börek"], ust="borek"),
    _d("yogurtlu_makarna", "Yoğurtlu Makarna", T, "makarna", ["yoğurtlu makarna"]),
    _d("asure", "Aşure", T, "tatli_sutlu", ["aşure"]),
    # foto setlerinde bu iki sinif agirlikla pismis sebze yemegi (kiymali / zeytinyagli); gorsellere bakilarak karar verildi
    _d("karnabahar", "Karnabahar Yemeği", T, "sulu_yemek", ["karnabahar yemeği", "zeytinyağlı karnabahar", "kıymalı karnabahar", "karnabahar"], haric=["çorba", "salata", "graten", "köfte", "mücver", "kızartma", "pizza", "pilav", "püre", "turşu"]),
    _d("bruksel_lahanasi", "Brüksel Lahanası Yemeği", T, "sulu_yemek", ["brüksel lahana"], haric=["çorba", "salata"]),
    # ---- ham gida / temel urun / icecek (kalori: TurKomp)
    _d("brokoli", "Brokoli (çiğ / haşlanmış)", H, "ham", ["brokoli"]),   # gorseller: cig ya da buharda brokoli
    _d("haslanmis_yumurta", "Haşlanmış Yumurta", H, "ham", ["haşlanmış yumurta"]),
    _d("ayran", "Ayran", H, "icecek", ["ayran"]), _d("cay", "Çay (şekersiz)", H, "icecek", ["çay"]),
    _d("turk_kahvesi", "Türk Kahvesi", H, "icecek", ["türk kahvesi"]), _d("tursu", "Turşu", H, "ham", ["turşu"]),
    _d("ekmek", "Ekmek", H, "ham", ["ekmek"]), _d("yogurt", "Yoğurt", H, "ham", ["yoğurt"]),
    _d("yesil_zeytin", "Yeşil Zeytin", H, "ham", ["yeşil zeytin"]), _d("siyah_zeytin", "Siyah Zeytin", H, "ham", ["siyah zeytin"]),
    _d("peynir", "Beyaz Peynir", H, "ham", ["beyaz peynir", "peynir"]),
    _d("cilek", "Çilek", H, "ham", ["çilek"]), _d("erik", "Erik", H, "ham", ["erik"]), _d("kavun", "Kavun", H, "ham", ["kavun"]),
    _d("kayisi", "Kayısı", H, "ham", ["kayısı"]), _d("kiraz", "Kiraz", H, "ham", ["kiraz"]), _d("mango", "Mango", H, "ham", ["mango"]),
    _d("portakal", "Portakal", H, "ham", ["portakal"]), _d("salatalik", "Salatalık", H, "ham", ["salatalık", "hıyar"]),
    _d("uzum", "Üzüm", H, "ham", ["üzüm"]), _d("elma", "Elma", H, "ham", ["elma"]), _d("seftali", "Şeftali", H, "ham", ["şeftali"]),
    _d("havuc", "Havuç", H, "ham", ["havuç"]), _d("domates", "Domates", H, "ham", ["domates"]), _d("avokado", "Avokado", H, "ham", ["avokado"]),
    _d("kivi", "Kivi", H, "ham", ["kivi"]), _d("karpuz", "Karpuz", H, "ham", ["karpuz"]), _d("armut", "Armut", H, "ham", ["armut"]),
    _d("nar", "Nar", H, "ham", ["nar"]), _d("incir", "İncir", H, "ham", ["incir"]), _d("muz", "Muz", H, "ham", ["muz"]),
    _d("limon", "Limon", H, "ham", ["limon"]), _d("ananas", "Ananas", H, "ham", ["ananas"]),
    _d("meyve_suyu", "Meyve Suyu", H, "icecek", ["meyve suyu"]), _d("misir", "Mısır (haşlanmış)", H, "ham", ["mısır"]),
    _d("kola", "Kola", H, "icecek", ["kola"]), _d("kraker", "Kraker", H, "ham", ["kraker"]),
    _d("patlamis_misir", "Patlamış Mısır", H, "ham", ["patlamış mısır"]),
    # ---- dunya mutfagi (cogu Food-101 kokenli)
    _d("pasta", "Yaş Pasta", D, "kek_pasta", ["yaş pasta", "doğum günü pastası", "pasta"], genel=True, haric=["makarna", "sos"]),
    _d("karides", "Karides", D, "sote", ["karides"]), _d("muffin_kek", "Muffin", D, "kek_pasta", ["muffin"]),
    _d("kurabiye", "Kurabiye", D, "kurabiye", ["kurabiye"], genel=True), _d("somon", "Somon", D, "izgara_kizartma", ["somon"]),
    _d("balik_ve_patates", "Balık ve Patates (Fish & Chips)", D, "izgara_kizartma", ["fish and chips", "balık ve patates", "balık kızartma"]),
    _d("biftek", "Biftek", D, "izgara_kizartma", ["biftek", "bonfile", "steak"]), _d("burrito", "Burrito", D, "hamur_firin", ["burrito"]),
    _d("cannoli", "Cannoli", D, "kurabiye", ["cannoli"]), _d("cheesecake", "Cheesecake", D, "kek_pasta", ["cheesecake", "çizkek"]),
    _d("churros", "Churros", D, "tatli_serbetli", ["churros"]), _d("cikolatali_pasta", "Çikolatalı Pasta", D, "kek_pasta", ["çikolatalı pasta"], ust="pasta"),
    _d("cilekli_pasta", "Çilekli Pasta", D, "kek_pasta", ["çilekli pasta"], ust="pasta"),
    _d("cin_boregi", "Çin Böreği", D, "derin_kizartma", ["çin böreği"]), _d("creme_brulee", "Krem Brüle", D, "tatli_sutlu", ["creme brulee", "krem brüle"]),
    _d("cup_cakes", "Cupcake", D, "kek_pasta", ["cupcake", "cup cake"]),
    _d("dana_kaburga_biftek", "Dana Kaburga / Antrikot", D, "izgara_kizartma", ["dana kaburga", "antrikot"]),
    _d("dondurma", "Dondurma", D, "tatli_sutlu", ["dondurma"], haric=["kek", "pasta", "külah", "sos"]),
    _d("donuts", "Donut", D, "tatli_serbetli", ["donut"]), _d("dumplings", "Dumpling", D, "makarna", ["dumpling"]),
    _d("elmali_turta", "Elmalı Turta", D, "kek_pasta", ["elmalı turta", "elmalı tart"]), _d("eriste", "Erişte", D, "makarna", ["erişte"], haric=["çorba"]),
    _d("falafel", "Falafel", D, "derin_kizartma", ["falafel"]), _d("fransiz_sogan_corbasi", "Soğan Çorbası", D, "corba", ["soğan çorbası"]),
    _d("fransiz_tostu", "Fransız Tostu", D, "kahvaltilik", ["fransız tostu", "yumurtalı ekmek"]),
    _d("hamburger", "Hamburger", D, "izgara_kizartma", ["hamburger"], haric=["ekmeği", "köftesi", "sosu"]),
    _d("havuclu_kek", "Havuçlu Kek", D, "kek_pasta", ["havuçlu kek"]), _d("hot_dog", "Hot Dog / Sosisli", D, "kahvaltilik", ["hot dog", "sosisli sandviç", "sosisli"]),
    _d("hummus", "Humus", D, "salata_meze", ["humus"]),
    _d("izgara_somon", "Izgara Somon", D, "izgara_kizartma", ["ızgara somon", "somon ızgara", "fırında somon"], ust="somon"),
    _d("kalamar_kizartmasi", "Kalamar Tava", D, "derin_kizartma", ["kalamar"]), _d("lasagna", "Lazanya", D, "makarna", ["lazanya"]),
    _d("mac_and_cheese", "Peynirli Makarna (Mac & Cheese)", D, "makarna", ["mac and cheese", "peynirli makarna"]),
    _d("midye", "Midye", D, "sote", ["midye"], genel=True), _d("nachos", "Nachos", D, "izgara_kizartma", ["nachos"]),
    _d("paella", "Paella", D, "pilav", ["paella"]), _d("pankek", "Pankek", D, "kahvaltilik", ["pankek", "pancake"]),
    _d("patates_kizartmasi", "Patates Kızartması", D, "derin_kizartma", ["patates kızartma"]),
    _d("pizza", "Pizza", D, "hamur_firin", ["pizza"], haric=["hamuru", "sosu", "poğaça", "börek", "tost", "pizza tadında"]),
    _d("ramen", "Ramen", D, "corba", ["ramen"]), _d("ravioli", "Ravioli", D, "makarna", ["ravioli"]), _d("risotto", "Risotto", D, "pilav", ["risotto"]),
    _d("sesar_salatasi", "Sezar Salata", D, "salata_meze", ["sezar salata", "sesar salata"]),
    _d("sogan_halkasi", "Soğan Halkası", D, "derin_kizartma", ["soğan halkası"]), _d("spagetti", "Spagetti", D, "makarna", ["spagetti"]),
    _d("susi", "Suşi", D, "pilav", ["suşi", "sushi"]), _d("taco", "Taco", D, "hamur_firin", ["taco"]),
    _d("tavuk_kanat", "Tavuk Kanat", D, "izgara_kizartma", ["tavuk kanat", "kanat"]), _d("tiramisu", "Tiramisu", D, "kek_pasta", ["tiramisu"]),
    _d("waffle", "Waffle", D, "kahvaltilik", ["waffle"]), _d("yunan_salatasi", "Yunan Salatası", D, "salata_meze", ["yunan salatası"]),
]

DISHES: dict[str, Dish] = {d.key: d for d in _LIST}

# Foto setlerindeki ham sinif adlari -> sozluk anahtari (yazim farklari)
CLASS_ALIASES = {
    "biber_dolma": "biber_dolmasi", "pilav": "pirinc_pilavi", "ispanak": "ispanak_yemegi",
    "kabak_mucver": "mucver", "sulu_kuru_fasulye_yemegi": "kuru_fasulye", "kuru_fasulye_yemegi": "kuru_fasulye",
    "canak_enginar": "enginar", "zeytinyagli_fasulye": "taze_fasulye", "hamsi": "hamsi_tava",
    "sulu_nohut_yemegi": "nohut_yemegi", "sulu_mercimek_yemegi": "mercimek_yemegi",
    "sulu_barbunya_yemegi": "barbunya", "sulu_bezelye_yemegi": "bezelye_yemegi",
    "sulu_patates_yemegi": "patates_yemegi", "sulu_bamya_yemegi": "bamya_yemegi",
    "french_fries": "patates_kizartmasi", "omelette": "omlet", "ice_cream": "dondurma",
    "chicken_wings": "tavuk_kanat", "steak": "biftek",
    "burger": "hamburger", "sosisli_sandvic": "hot_dog", "halka_corek": "donuts",
    "midye_dolmasi": "midye_dolma", "kiymali_boregi": "kiymali_borek", "peynirli_boregi": "peynirli_borek",
}


def class_key(raw_class: str) -> str:
    """Foto setindeki klasor/sinif adini sozluk anahtarina cevirir ("Sulu-Kuru-Fasulye-Yemegi" -> "kuru_fasulye")."""
    s = re.sub(r"\s+", "_", fold(raw_class))
    return CLASS_ALIASES.get(s, s)


_HEAD_STRIP = re.compile(r"\b(tarifi|nasil yapilir|videolu|video|tarif)\b")
# Yemek adindan SONRA gelirse tarif o yemegin kendisi degildir: "karnıyarık tadında...", "mantı hamuru", "döner sosu",
# "baklava yufkasından börek" (Turkcede asil ad sonda durur; bu sozcukler adi niteleyene cevirir)
_GLOBAL_EX = phrase_regex(["tadında", "lezzetinde", "sosu", "hamuru", "harcı", "iç harcı", "baharatı", "yufkası", "ekmeği nasıl",
                           "nasıl saklanır", "nasıl dondurulur", "malzemesi", "şerbeti", "kreması"])


def title_matcher(dish: Dish):
    """Tarif basligi bu yemege ait mi? fold edilmis baslik uzerinde calisan fonksiyon dondurur."""
    rx = phrase_regex(list(dish.ifadeler))
    ex = phrase_regex(list(dish.haric)) if dish.haric else None

    def match(folded_title: str) -> bool:
        t = _HEAD_STRIP.sub(" ", folded_title)
        last = None
        for last in rx.finditer(t):
            pass
        if last is None:
            return False
        if _GLOBAL_EX.search(t, last.end()):
            return False
        return not (ex and ex.search(t))

    return match
