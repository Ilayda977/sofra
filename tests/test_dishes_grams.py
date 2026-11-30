"""Yemek sozlugu, baslik eslestirme ve kuyruk-ad eslestirme testleri.  Calistir: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nefis.dishes import COOK_GROUPS, DISHES, class_key, title_matcher  # noqa: E402
from nefis.grams import TailMatcher  # noqa: E402
from nefis.textnorm import fold  # noqa: E402


def matches(title: str) -> set[str]:
    t = fold(title)
    return {k for k, d in DISHES.items() if d.tip != "ham_gida_temel" and title_matcher(d)(t)}


def test_dictionary_is_consistent():
    assert len(DISHES) >= 160
    for d in DISHES.values():
        assert d.grup in COOK_GROUPS, d.key
        assert d.ifadeler, d.key
        if d.ust:
            assert d.ust in DISHES, d.key


def test_class_key_aliases():
    assert class_key("Sulu-Kuru-Fasulye-Yemegi") == "kuru_fasulye"
    assert class_key("Adana-Kebap") == "adana_kebap"
    assert class_key("biber_dolmasi") == "biber_dolmasi"
    assert class_key("Biber-Dolma") == "biber_dolmasi"
    assert class_key("french_fries") == "patates_kizartmasi"


def test_title_matching_handles_suffixes():
    assert "karniyarik" in matches("Annemin Karnıyarığı")            # k -> ğ yumusamasi
    assert "karniyarik" in matches("Fırında Kolay Karnıyarık Tarifi")
    assert "sutlac" in matches("Fırın Sütlacı")
    assert "patlican_kebabi" in matches("Fırında Patlıcan Kebabı")
    assert "mercimek_corbasi" in matches("Süzme Mercimek Çorbası (Lokanta Usulü)")


def test_title_matching_exclusions():
    assert "karniyarik" not in matches("Karnıyarık Tadında Patlıcan")  # "tadında" -> o yemek degil
    assert "manti" not in matches("Mantı Hamuru Nasıl Yapılır")
    assert "manti" not in matches("Mantı Çorbası")
    assert "baklava" not in matches("Baklava Yufkasından Börek")
    assert "borek" in matches("Baklava Yufkasından Börek")
    assert "doner" not in matches("Döner Sosu")


def test_tail_matcher():
    tm = TailMatcher({"beyaz peynir": "beyaz peynir", "kıyma": "kıyma", "dana kıyma": "dana kıyma", "soğan": "soğan",
                      "süslemeler": "", "sıvı yağ": "sıvı yağ", "nar": "nar"})
    assert tm.match("az tuzlu taze beyaz peynir") == "beyaz peynir"
    assert tm.match("yağsız dana kıyma") == "dana kıyma"
    assert tm.match("köftelik kıyma") == "kıyma"
    assert tm.match("iri kuru soğanı") == "soğan"                      # iyelik eki
    assert tm.match("nar ekşili özel sos") == ""                       # tek sozcuk yalnizca sonda eslesir
    assert tm.match("bilinmeyen şey") == ""
