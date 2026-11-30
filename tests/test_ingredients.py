"""Malzeme ayristirici testleri.  Calistir: python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nefis.ingredients import parse_line, parse_segment  # noqa: E402
from nefis.textnorm import fold, phrase_regex, tr_lower  # noqa: E402


def one(s):
    out = parse_line(s)
    assert len(out) == 1, out
    return out[0]


@pytest.mark.parametrize("raw,qty,unit,name", [
    ("1 su bardağı ılık su", 1, "su_bardagi", "su"),
    ("1,5 su bardağı şeker", 1.5, "su_bardagi", "şeker"),
    ("yarım su bardağı yoğurt", 0.5, "su_bardagi", "yoğurt"),
    ("Yarım demet maydanoz", 0.5, "demet", "maydanoz"),
    ("1/2 çay bardağı sıvı yağ", 0.5, "cay_bardagi", "sıvı yağ"),
    ("1 1/2 su bardağı süt", 1.5, "su_bardagi", "süt"),
    ("bir buçuk su bardağı un", 1.5, "su_bardagi", "un"),
    ("2 buçuk su bardağı un", 2.5, "su_bardagi", "un"),
    ("1 buçuk çay bardağı şeker", 1.5, "cay_bardagi", "şeker"),
    ("yaklaşık 3.5 su bardağı un", 3.5, "su_bardagi", "un"),
    ("6 su bardağı kadar un", 6, "su_bardagi", "un"),
    ("3-4 yemek kaşığı bayat ekmek kırıntısı", 3.5, "yemek_kasigi", "bayat ekmek kırıntısı"),
    ("400-450 gram dana kıyma", 425, "g", "dana kıyma"),
    ("250 gr tereyağı", 250, "g", "tereyağı"),
    ("500 g kıyma", 500, "g", "kıyma"),
    ("1 kg patates", 1, "kg", "patates"),
    ("yarım kilo kıyma", 0.5, "kg", "kıyma"),
    ("200 ml süt", 200, "ml", "süt"),
    ("1 litre süt", 1, "l", "süt"),
    ("1 lt su", 1, "l", "su"),
    ("3 diş sarımsak", 3, "dis", "sarımsak"),
    ("1 tatlı kaşığı tuz", 1, "tatli_kasigi", "tuz"),
    ("1 çay kaşığı karabiber", 1, "cay_kasigi", "karabiber"),
    ("2 kaşık pekmez veya bal", 2, "yemek_kasigi", "pekmez"),
    ("1 bardak su", 1, "su_bardagi", "su"),
    ("1 kahve fincanı zeytinyağı", 1, "kahve_fincani", "zeytinyağı"),
    ("Bir tutam tuz", 1, "tutam", "tuz"),
    ("çeyrek çay bardağı sirke", 0.25, "cay_bardagi", "sirke"),
    ("2 yumurta", 2, "adet", "yumurta"),
    ("1 paket kabartma tozu", 1, "paket", "kabartma tozu"),
    ("½ su bardağı süt", 0.5, "su_bardagi", "süt"),
    ("● 1 çay kaşığı kimyon", 1, "cay_kasigi", "kimyon"),
    ("1 avuç ceviz içi", 1, "avuc", "ceviz içi"),
    ("2 dal taze soğan", 2, "dal", "taze soğan"),
    ("1 kase yoğurt", 1, "kase", "yoğurt"),
    ("2 veya 3 adet yumurta", 2.5, "adet", "yumurta"),
])
def test_basic(raw, qty, unit, name):
    p = one(raw)
    assert p.kind == "ingredient"
    assert p.qty == pytest.approx(qty)
    assert p.unit == unit
    assert p.name == name


def test_implicit_adet_flag():
    p = one("2 yumurta")
    assert p.unit == "adet" and p.unit_explicit is False
    p = one("2 adet yumurta")
    assert p.unit == "adet" and p.unit_explicit is True


def test_size():
    p = one("2 adet orta boy soğan")
    assert (p.qty, p.unit, p.size, p.name) == (2, "adet", "orta", "soğan")
    p = one("1/2 adet büyük boy soğan")
    assert (p.qty, p.unit, p.size, p.name) == (0.5, "adet", "buyuk", "soğan")
    p = one("3 küçük kabak")
    assert (p.qty, p.unit, p.size, p.name) == (3, "adet", "kucuk", "kabak")
    p = one("1 büyük baş sarımsak")
    assert (p.qty, p.unit, p.size, p.name) == (1, "bas", "buyuk", "sarımsak")


def test_heaped():
    p = one("1 tepeleme yemek kaşığı salça")
    assert (p.qty, p.unit, p.heaped, p.name) == (1, "yemek_kasigi", "tepeleme", "salça")
    p = one("2 silme tatlı kaşığı tuz")
    assert (p.unit, p.heaped) == ("tatli_kasigi", "silme")


def test_parenthesis_and_note_amount():
    p = one("1 adet yumurta (akı içine, sarısı dışına)")
    assert (p.qty, p.unit, p.name) == (1, "adet", "yumurta")
    assert "akı içine" in p.note
    p = one("1 paket kakao (25g)")
    assert (p.unit, p.name, p.note_amount, p.note_unit) == ("paket", "kakao", 25, "g")
    p = one("Yarım su bardağı sıvı yağ (100 ml)")
    assert (p.qty, p.unit, p.name, p.note_amount, p.note_unit) == (0.5, "su_bardagi", "sıvı yağ", 100, "ml")
    p = one("1 paket margarin (250 gr)")
    assert (p.note_amount, p.note_unit) == (250, "g")


def test_descriptors_removed():
    assert one("1 su bardağı ılık süt").name == "süt"
    assert one("2 su bardağı un (elenmiş)").name == "un"
    assert one("1 adet rendelenmiş havuç").name == "havuç"
    assert one("100 gr oda sıcaklığında tereyağı").name == "tereyağı"
    assert one("1 demet ince kıyılmış maydanoz").name == "maydanoz"
    # pisirme durumu korunur: kalori yogunlugu degisir
    assert one("2 su bardağı haşlanmış nohut").name == "haşlanmış nohut"
    assert one("1 su bardağı kuru fasulye").name == "kuru fasulye"


def test_less_more():
    p = one("1 su bardağından 1 parmak eksik süt")
    assert (p.qty, p.unit, p.name) == (1, "su_bardagi", "süt")
    assert p.adjust == pytest.approx(0.9)


def test_vague():
    p = one("Aldığı kadar un")
    assert p.qty is None and p.vague == "aldigi_kadar" and p.name == "un"
    p = one("Göz kararı tuz")
    assert p.vague == "goz_karari" and p.name == "tuz"
    p = one("Susam")
    assert p.qty is None and p.vague == "miktar_yok" and p.name == "susam"
    p = one("Biraz maydanoz")
    assert p.vague == "biraz" and p.name == "maydanoz"
    p = one("3 su bardağı un (aldığı kadar)")
    assert p.qty == 3 and p.name == "un"


def test_purpose():
    p = one("Kızartmak için sıvı yağ")
    assert p.purpose == "kizartma" and p.name == "sıvı yağ" and p.qty is None
    p = one("Üzeri için 1 yumurta sarısı")
    assert p.purpose == "uzeri" and p.qty == 1 and p.name == "yumurta sarısı"


def test_headers():
    for s in ("Üzeri İçin:", "Şerbeti için", "Hamuru için:", "Sosu:", "İç harcı için:"):
        out = parse_line(s)
        assert len(out) == 1 and out[0].kind == "header", (s, out)


def test_multi_ingredient_lines():
    out = parse_line("Tuz, karabiber, pul biber")
    assert [o.name for o in out] == ["tuz", "karabiber", "pul biber"]
    out = parse_line("tuz ve karabiber")
    assert [o.name for o in out] == ["tuz", "karabiber"]
    out = parse_line("2 yemek kaşığı tereyağı, 1 yemek kaşığı un")
    assert [(o.qty, o.unit, o.name) for o in out] == [(2, "yemek_kasigi", "tereyağı"), (1, "yemek_kasigi", "un")]
    out = parse_line("1 su bardağı ceviz, iri kıyılmış")
    assert [(o.qty, o.name) for o in out] == [(1, "ceviz")]
    out = parse_line("1 çay kaşığı tuz, karabiber")
    assert [o.name for o in out] == ["tuz", "karabiber"]


def test_units_do_not_eat_word_starts():
    p = one("2 limon")
    assert (p.unit, p.name) == ("adet", "limon")          # "l" litre degil
    p = one("3 gofret")
    assert (p.unit, p.name) == ("adet", "gofret")          # "g" gram degil
    p = one("1 topak hamur")
    assert p.unit == "adet"                                # "top" degil
    p = one("2 dalından ayrılmış kekik") if False else one("2 dal kekik")
    assert p.unit == "dal"


def test_html_entities_and_invisible_chars():
    p = one("1 litre s&uuml;t")
    assert (p.qty, p.unit, p.name) == (1, "l", "süt")
    p = one("&frac12; salatalık, ince dilimlenmiş")
    assert (p.qty, p.unit, p.name) == (0.5, "adet", "salatalık")
    p = one("︎1 paket kabartma tozu")
    assert (p.qty, p.unit, p.name) == (1, "paket", "kabartma tozu")


def test_plus_quantities():
    out = parse_line("1 su bardağı + 2 yemek kaşığı un")
    assert [(o.qty, o.unit, o.name) for o in out] == [(1, "su_bardagi", "un"), (2, "yemek_kasigi", "un")]
    out = parse_line("2 su bardağı+1 yemek kaşığı (240 gr) un")
    assert [(o.qty, o.unit, o.name) for o in out] == [(2, "su_bardagi", "un"), (1, "yemek_kasigi", "un")]
    out = parse_line("1 + 1/4 su bardağı un")
    assert [(o.qty, o.unit, o.name) for o in out] == [(1.25, "su_bardagi", "un")]
    out = parse_line("1 yumurta + 1 yumurta sarısı")
    assert [(o.qty, o.name) for o in out] == [(1, "yumurta"), (1, "yumurta sarısı")]
    out = parse_line("2 su bardağı un + 2 yemek kaşığı un")
    assert [(o.qty, o.unit, o.name) for o in out] == [(2, "su_bardagi", "un"), (2, "yemek_kasigi", "un")]
    out = parse_line("1lt+1 su bardağı süt")
    assert [(o.qty, o.unit, o.name) for o in out] == [(1, "l", "süt"), (1, "su_bardagi", "süt")]


def test_broken_decimals_and_ranges():
    p = one("Yaklaşık 2. 5 su bardağı un")
    assert (p.qty, p.unit, p.name) == (2.5, "su_bardagi", "un")
    p = one("1 2 diş sarımsak")
    assert (p.qty, p.unit, p.name) == (1.5, "dis", "sarımsak")
    p = one("2. 5 3 su bardağı un")
    assert (p.qty, p.unit, p.name) == (2.75, "su_bardagi", "un")
    p = one("4 – 4. 5 su bardağı kadar un")
    assert (p.qty, p.unit, p.name) == (4.25, "su_bardagi", "un")
    p = one("700 -800gr kıyma")
    assert (p.qty, p.unit, p.name) == (750, "g", "kıyma")


def test_unit_typos_and_suffixes():
    p = one("1 tatlı kasığı tuz")
    assert (p.unit, p.name) == ("tatli_kasigi", "tuz")
    p = one("1 cay kaşığı tuz")
    assert (p.unit, p.name) == ("cay_kasigi", "tuz")
    p = one("1 su bardağına yakın un")
    assert (p.qty, p.unit, p.name) == (1, "su_bardagi", "un") and p.adjust == pytest.approx(0.95)
    p = one("2 yemek kaşığı tepeleme un")
    assert (p.unit, p.heaped, p.name) == ("yemek_kasigi", "tepeleme", "un")
    p = one("1 çay kaşığı silme tuz")
    assert (p.unit, p.heaped, p.name) == ("cay_kasigi", "silme", "tuz")
    p = one("1 su bardağı sıcağa yakın su")
    assert (p.unit, p.name) == ("su_bardagi", "su") and p.adjust == pytest.approx(1.0)


def test_spoon_tip():
    p = one("1 çay kaşığının ucuyla karbonat")
    assert (p.qty, p.unit, p.name) == (1, "cay_kasigi", "karbonat") and p.adjust == pytest.approx(0.25)
    p = one("Çay kaşığının ucu ile tuz")
    assert (p.qty, p.unit, p.name) == (1, "cay_kasigi", "tuz") and p.adjust == pytest.approx(0.25)


def test_matchbox_and_embedded_amount():
    p = one("2 kibrit kutusu kadar beyaz peynir")
    assert (p.qty, p.unit, p.name) == (2, "kibrit_kutusu", "beyaz peynir")
    p = one("1 paket krema 200 ml")
    assert (p.unit, p.name, p.note_amount, p.note_unit) == ("paket", "krema", 200, "ml")
    p = one("1 paket 200 ml'lik krema")
    assert (p.unit, p.name, p.note_amount) == ("paket", "krema", 200)


def test_notes_are_not_ingredients():
    for s in ("Daha hafif bir tat için yarı yarıya tereyağı + sıvı yağ karışımı da uygundur.",
              "Kuru kayısı yerine kuru incir, kuru elma veya karışık kuru meyveler tercih edilebilir.",
              "Su bardağı ölçüsü 200 ml", "200 ml lik su bardağı ölçüsü kullandım"):
        out = parse_line(s)
        assert all(o.kind != "ingredient" for o in out), (s, out)


def test_prefix_before_quantity_and_misc():
    p = one("Rendelenmiş 1 adet soğan")
    assert (p.qty, p.unit, p.name) == (1, "adet", "soğan")
    p = one("Ve 1 çay kaşığı tuz")
    assert (p.qty, p.unit, p.name) == (1, "cay_kasigi", "tuz")
    p = one("4 adet haşlanmış orta boy patates")
    assert (p.qty, p.size, p.name) == (4, "orta", "haşlanmış patates")
    p = one("Az tuz")
    assert p.qty is None and p.name == "tuz"
    p = one("200 gram az yağlı kıyma")
    assert p.name == "az yağlı kıyma"
    p = one("Üzerine susam")
    assert p.purpose == "uzeri" and p.name == "susam"
    p = one("2 yumurta akı içine sarısı üzerine")
    assert (p.qty, p.name) == (2, "yumurta")
    p = one("Yarım su bardağı cranberry olmasa da olur")
    assert p.name == "cranberry"
    p = one("1 yarım limon")
    assert (p.qty, p.name) == (0.5, "limon")


def test_each():
    out = parse_line("1’er çay kaşığı pul biber, kırmızı toz biber ve karabiber")
    assert [(o.qty, o.unit, o.name) for o in out] == [
        (1, "cay_kasigi", "pul biber"), (1, "cay_kasigi", "kırmızı toz biber"), (1, "cay_kasigi", "karabiber")]


def test_empty():
    assert parse_line("")[0].kind == "empty"
    assert parse_line("   ")[0].kind == "empty"


def test_segment_direct():
    p = parse_segment("1 adet küp doğranmış soğan")
    assert (p.qty, p.unit, p.name) == (1, "adet", "soğan")


def test_textnorm():
    assert tr_lower("IŞIK İĞNE") == "ışık iğne"
    assert fold("Annemin Karnıyarığı!") == "annemin karniyarigi"
    rx = phrase_regex(["karnıyarık", "kebap"])
    assert rx.search(fold("Annemin Karnıyarığı"))
    assert rx.search(fold("Fırında Patlıcan Kebabı"))
    assert rx.search(fold("Kebap Tarifi"))
    assert not rx.search(fold("Sukarnıyarık"))
