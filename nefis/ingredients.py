"""Tarif malzeme satirlarini ayristirir: {miktar, birim, boy, ad}.

Ornek:  "1,5 su bardağı ılık süt"            -> qty=1.5 unit=su_bardagi name="süt"
        "2 adet orta boy soğan (rendelenmiş)" -> qty=2   unit=adet size=orta name="soğan"
        "400-450 gram dana kıyma"             -> qty=425 unit=g name="dana kıyma"
        "1 paket kakao (25g)"                 -> qty=1   unit=paket note_amount=25 g name="kakao"
        "1 su bardağı + 2 yemek kaşığı un"    -> iki kayit, ikisi de name="un"
        "Aldığı kadar un"                     -> qty=None vague="aldigi_kadar" name="un"
Gram ya da kalori hesabi burada yapilmaz; yalnizca metin ayristirma.
"""
from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass

from .textnorm import tr_lower

_L = "a-zçğıöşüâîû"                         # Turkce kucuk harfler (desenlerde sozcuk siniri icin)
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _fold_keep(s: str) -> str:
    """Turkce karakterleri ascii yapar; uzunluk degismez (konumlar asil metinle ayni kalir)."""
    return s.translate(_FOLD)


# --------------------------------------------------------------------------- birimler
# Desenler ascii'ye indirgenmis metin uzerinde calisir ("kasığı", "cay kaşığı" gibi yazim hatalarini da yakalar).
_BARDAK = r"barda(?:gindan|ginin|gina|gi|ga|k|g)"
_KASIK = r"kasi(?:gindan|ginin|gina|gi|ga|k|g)"
_UNIT_PATTERNS: list[tuple[str, str]] = [
    ("su_bardagi", rf"su\s*{_BARDAK}|sb"),
    ("cay_bardagi", rf"cay\s*{_BARDAK}"),
    ("kahve_fincani", r"(?:turk\s*)?kahve(?:si)?\s*fincan(?:indan|ina|i)?|fincan(?:indan|ina|i)?"),
    ("yemek_kasigi", rf"(?:yemek|corba)\s*{_KASIK}"),
    ("tatli_kasigi", rf"tatli\s*{_KASIK}"),
    ("cay_kasigi", rf"(?:cay|kahve)\s*{_KASIK}"),
    ("kibrit_kutusu", r"kibrit\s*kutusu"),
    ("ceviz_buyuklugu", r"ceviz(?:\s*ici)?\s*(?:buyuklugunde|kadar|iriliginde)"),
    ("su_bardagi", _BARDAK),
    ("yemek_kasigi", _KASIK),
    ("kg", r"kg\.?|kilogram|kilo"),
    ("g", r"gram|gr\.?|g"),
    ("ml", r"mililitre|ml\.?|cc"),
    ("l", r"litre|lt\.?|l"),
    ("adet", r"adet|tane"),
    ("dis", r"dis"),
    ("demet", r"demet|bag"),
    ("tutam", r"tutam|cimdik|fiske"),
    ("paket", r"paket|pkt|poset"),
    ("avuc", r"avuc"),
    ("dilim", r"dilim"),
    ("kase", r"kase|canak"),
    ("kepce", r"kepce"),
    ("dal", r"dal|sap"),
    ("bas", r"bas"),
    ("yaprak", r"yaprak"),
    ("kutu", r"kutu|konserve"),
    ("parca", r"parca"),
    ("damla", r"damla"),
    ("sise", r"sise"),
    ("top", r"top"),
    ("cubuk", r"cubuk"),
]
_UNIT_RE = [(u, re.compile(r"^(?:" + p + r")(?![a-z])")) for u, p in _UNIT_PATTERNS]
_UNIT_ANY = "|".join(p for _, p in _UNIT_PATTERNS)

VOLUME_UNITS = {"su_bardagi", "cay_bardagi", "kahve_fincani", "yemek_kasigi", "tatli_kasigi", "cay_kasigi", "kepce", "kase"}
SPOON_CUP_UNITS = {"su_bardagi", "cay_bardagi", "kahve_fincani", "yemek_kasigi", "tatli_kasigi", "cay_kasigi"}

# --------------------------------------------------------------------------- miktar
_WORD_NUM = {
    "yarım": 0.5, "yarim": 0.5, "çeyrek": 0.25, "birkaç": 3, "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6,
    "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10,
}
_UNI_FRAC = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}
_NUM = r"\d+(?:\.\d+)?"
_RANGE_SEP = r"(?:-|–|—|~|ila|ile|veya|ya\s*da)"
_QTY_RE = re.compile(
    rf"^(?:(?P<a>{_NUM})\s*{_RANGE_SEP}\s*(?P<b>{_NUM})(?!\s*/)"      # 2-3, 400-450, 2 veya 3
    rf"|(?P<w>\d+)\s+(?P<n1>\d+)\s*/\s*(?P<d1>\d+)"                    # 1 1/2
    rf"|(?P<n2>\d+)\s*/\s*(?P<d2>\d+)"                                 # 1/2
    rf"|(?P<x>{_NUM}))"                                                # 2, 1.5
)
_SECOND_NUM_RE = re.compile(rf"^({_NUM})(?=\s+[{_L}])")
_WORD_QTY_RE = re.compile(r"^(" + "|".join(sorted(_WORD_NUM, key=len, reverse=True)) + rf")(?![{_L}])")
_BUCUK_RE = re.compile(rf"^buçuk(?![{_L}])")
_HALF_WORD_RE = re.compile(rf"^(yarım|yarim|çeyrek)(?![{_L}])")
_LEAD_FILLER_RE = re.compile(r"^(?:yaklaşık(?:\s+olarak)?|takriben|ortalama|en\s+az|en\s+fazla|tam|toplam(?:da)?|aşağı\s+yukarı|ve|ayrıca|artı)\s+")
_PRE_UNIT_MOD_RE = re.compile(rf"^(?P<m>tepeleme|tepeli|silme|dolusu|dolu|büyük|küçük|orta|iri|ufak|minik|ince\s+belli)(?:\s+boy(?:da|unda|lu)?)?\s+(?=[{_L}])")
_SIZE_RE = re.compile(rf"^(?P<s>büyük|iri|kocaman|orta|küçük|ufak|minik)(?:\s+boy(?:da|unda|lu)?|\s+ebat(?:ta|ında)?)?(?![{_L}])\s*")
_SIZE_ANY_RE = re.compile(rf"(?<![{_L}])(?P<s>büyük|iri|orta|küçük|ufak)\s+boy(?:da|unda|lu)?(?![{_L}])")
_SIZE_MAP = {"büyük": "buyuk", "iri": "buyuk", "kocaman": "buyuk", "orta": "orta", "küçük": "kucuk", "ufak": "kucuk", "minik": "kucuk"}
_POST_UNIT_RE = re.compile(
    rf"^(?:(?P<heap>tepeleme|tepeli|tepecik)|(?P<level>silme)|(?P<near>yakın|civarı(?:nda)?|civarında)|"
    rf"(?P<fill>kadar(?:\s+da)?|kadarlık|dolusu|dolu|ölçüsü(?:nde)?))(?![{_L}])\s*")
_TIP_RE = re.compile(rf"^(?:(?:n[ıi]n|nin)\s+)?(?:ucu\s+ile|ucuyla|ucu\s+kadar|ucunda|ucu)(?![{_L}])\s*")
_LESS_MORE_RE = re.compile(rf"^(?:(?:bir|1|iki|2)\s+parmak\s+|biraz\s+|az\s+)?(?P<lm>eksik|az|fazla|çok)(?![{_L}])\s*")
_EMBED_AMOUNT_RE = re.compile(rf"(?<![\d.{_L}])(\d+(?:\.\d+)?)\s*(kg|kilo|gram|gr|g|ml|cc|litre|lt|l)(?:\s*['’]?\s*l[ıiuü]k)?(?![{_L}])")
_EACH_RE = re.compile(r"(?<=\d)\s*['’]?\s*(?:er|ar|şer|şar)(?![a-zçğıöşü])")

# --------------------------------------------------------------------------- belirsiz miktar / amac
_VAGUE = [
    ("aldigi_kadar", r"ald[ıi][ğg][ıi]\s+kadar(?:\s+da)?|alabildi[ğg]i\s+kadar|götürdü[ğg]ü\s+kadar|toparlanana\s+kadar|kıvam\s+alana\s+kadar"),
    ("goz_karari", r"göz\s+karar[ıi]|yeteri\s+kadar|yeterince|yeterli\s+miktarda|ihtiyaç\s+kadar|gerektiği\s+kadar"),
    ("istege_gore", r"iste[ğg]e\s+(?:göre|bağl[ıi])|arzuya\s+(?:göre|bağl[ıi])|arzu\s+edilirse|arzu\s+edenler?\s+için|isterseniz|"
                    r"(?:istedi[ğg]iniz|iste[ğg]iniz|diledi[ğg]iniz)\s+kadar|dile[ğg]e\s+göre|tercihe\s+göre|"
                    r"damak\s+(?:tad[ıi]n[ıi]za|tad[ıi]na|zevkinize|zevkine)\s+göre|zevkinize\s+göre|opsiyonel"),
    ("biraz", r"bir\s+miktar|az\s+miktar(?:da)?|biraz(?:c[ıi]k)?|az[ıi]c[ıi]k|çok\s+az|bolca|bol\s+miktarda"),
]
_VAGUE_RE = [(k, re.compile(rf"(?<![{_L}])(?:" + p + rf")(?![{_L}])")) for k, p in _VAGUE]
_PURPOSE = [
    ("kizartma", r"k[ıi]zartmak|k[ıi]zartma"),
    ("uzeri", r"üzeri(?:ne)?|üstü(?:ne)?|süslemek|süsleme|süsü|servis|sunum|serpmek|serpiştirmek|yanına|yanında"),
    ("yaglama", r"ya[ğg]lamak|kal[ıi]b[ıi]|tepsiyi|tepsi|sürmek"),
    ("bulama", r"bulamak|bulama|kaplamak|kaplama"),
    ("hasla", r"ha[şs]lamak|ha[şs]lama\s+suyu|ıslatmak|bekletmek"),
]
_PURPOSE_RE = re.compile(rf"^(?P<p>[{_L} ]{{2,40}}?)\s+için(?:\s+de)?\s*[:\-]?\s*(?P<rest>.*)$")
_PREFIX_PURPOSE_RE = re.compile(rf"^(?:üzerine|üzeri|üstüne|yanına|yanında|süslemek|süsleme|servise|serviste)\s+(?=[{_L}\d])")
_HEADER_RE = re.compile(r"^[^0-9]{2,60}(?::|\biçin\s*:?)\s*$")
_NOTE_WORDS_RE = re.compile(
    rf"(?<![{_L}])(?:kullanılabilir|kullanabilirsiniz|tercih\s+ed\w+|uygundur|olabilir|alternatif\w*|önerilir|tavsiye\w*|"
    rf"ekleyebilirsiniz|eklenebilir|değiştirebilirsiniz|ayarlayabilirsiniz|ölçüsü\s+kullandım|ölçüsü\s+\d|not\s*:|ipucu)")

# --------------------------------------------------------------------------- ad temizligi
_DESC_WORDS = (
    r"rendelenmiş|rendelenmis|rendelenip|rende|doğranmış|dogranmis|kıyılmış|kıyılmıs|kiyilmis|dilimlenmiş|dilimlenmis|"
    r"ezilmiş|ezilmis|dövülmüş|dovulmus|çekilmiş|cekilmis|elenmiş|elenmis|eritilmiş|eritilmis|yumuşamış|yumuşatılmış|"
    r"soyulmuş|soyulmus|ayıklanmış|ayıklanmis|yıkanmış|süzülmüş|ıslatılmış|ufalanmış|ufalanmis|parçalanmış|kırılmış|"
    r"sıcağa\s+yakın|ılığa\s+yakın|ılık|ılıtılmış|sıcak|soğuk|kaynar|kaynamış|ılıtılmıs|ilik|"
    r"ince|iri|kalın|küp|küp\s+küp|jülyen|halka|yarım\s+ay|piyazlık|yemeklik|"
    r"olgun|sulu|körpe|çekirdeksiz|kabuklu|kabuksuz|tuzsuz|tuzlu|organik|ev\s+yapımı|hakiki|gerçek"
)
_DESC_RE = re.compile(rf"(?<![{_L}])(?:" + _DESC_WORDS + rf")(?![{_L}])")
_ROOM_TEMP_RE = re.compile(r"oda\s+(?:sıcaklığında|ısısında|sicakliginda)(?:ki)?")
_ALT_RE = re.compile(r"\s+(?:veya|ya\s+da|yada|yerine)\s+.*$")
_REMARK_RE = re.compile(
    rf"\s+(?:olmasa\s+da\s+olur|isteyen\w*|ekleyebilir\w*|kullandım|kullanabilir\w*|koydum|koymadım|tercihen|yoksa|varsa|"
    rf"eğer|ben\b|bende|bana\s+göre|isterseniz|dilerseniz|olursa|şart\s+değil|zorunlu\s+değil).*$")
_TRAIL_RE = re.compile(r"\s+(?:kadar|için|tarifi|adet|tane|vs|vb|gibi|veya|ve)$")
_BULLET_RE = re.compile(r"^[\s•●▪■◆▶►»*·\-–—✓✔☑→]+|^\d+\s*[.)]\s*\)?\s*(?=\D)")
_PAREN_RE = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")
_NOTE_AMOUNT_RE = re.compile(rf"(?<![\d.])(\d+(?:[.,]\d+)?)\s*(kg|kilo|gram|gr|g|ml|cc|litre|lt|l)(?![{_L}])")
_PARTICIPLE_RE = re.compile(r"(?:mış|miş|muş|müş|mis|mıs)$")
_INVISIBLE_RE = re.compile(r"[︎️​-‏⁠﻿­]")
_EGG_RE = re.compile(rf"^(yumurta)(?:nın|nin)?\s+.*(?:içine|üzerine|dışına|üstüne|hamura|harcına)(?![{_L}]).*$")
_LEAD_AMOUNT_WORD_RE = re.compile(rf"^(?P<w>az|bol)\s+(?!yağlı|şekerli|tuzlu|tatlı|pişmiş|acılı|acı)(?=[{_L}])")


@dataclass
class Parsed:
    raw: str
    kind: str = "ingredient"          # ingredient | header | note | empty
    qty: float | None = None           # aralik verilmisse ortalama
    qty_min: float | None = None
    qty_max: float | None = None
    unit: str | None = None            # kanonik birim; miktar var ama birim yoksa "adet"
    unit_explicit: bool = False        # birim metinde yaziyor muydu
    size: str | None = None            # buyuk | orta | kucuk
    heaped: str | None = None          # tepeleme | silme
    adjust: float = 1.0                # "1 parmak eksik" -> 0.9, "ucuyla" -> 0.25
    name: str = ""                     # temizlenmis malzeme adi (Turkce karakterli, kucuk harf)
    note: str = ""                     # parantez ici
    note_amount: float | None = None   # satirda acik gram/ml varsa ("1 paket krema (200 ml)")
    note_unit: str | None = None       # "g" | "ml"
    vague: str | None = None           # aldigi_kadar | goz_karari | istege_gore | biraz | miktar_yok
    purpose: str | None = None         # kizartma | uzeri | yaglama | bulama | hasla | diger

    def to_dict(self) -> dict:
        return asdict(self)


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def _pre(raw: str) -> str:
    s = html.unescape(html.unescape(str(raw)))
    s = _INVISIBLE_RE.sub("", s)
    s = tr_lower(s)
    for k, v in _UNI_FRAC.items():
        s = s.replace(k, " " + v + " ")
    s = s.replace(" ", " ").replace("’", "'").replace("`", "'").replace("⁄", "/")
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)                                # 1,5 -> 1.5
    s = re.sub(r"(?<=\d)[.,]\s+(?=(?:5|25|75)(?!\d))", ".", s)           # "2. 5" / "2, 5" -> 2.5
    s = _EACH_RE.sub("", s)                                              # "1'er" -> "1"
    s = _BULLET_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip(" \t.;")


def _match_qty(s: str) -> tuple[float | None, float | None, float | None, str]:
    """Bastaki miktari okur. (qty, min, max, kalan)."""
    prev = None
    while prev != s:
        prev = s
        s = _LEAD_FILLER_RE.sub("", s)
    m = _QTY_RE.match(s)
    if m:
        lo = hi = None
        if m.group("a") is not None:
            lo, hi = float(m.group("a")), float(m.group("b"))
            if hi < lo:
                hi = lo
            qty = (lo + hi) / 2
        elif m.group("w") is not None:
            qty = float(m.group("w")) + float(m.group("n1")) / (float(m.group("d1")) or 1.0)
        elif m.group("n2") is not None:
            qty = float(m.group("n2")) / (float(m.group("d2")) or 1.0)
        else:
            qty = float(m.group("x"))
        rest = s[m.end():].lstrip()
        if lo is None:
            m2 = _SECOND_NUM_RE.match(rest)          # "1 2 diş sarımsak", "2.5 3 su bardağı un": tire dusmus aralik
            if m2:
                y = float(m2.group(1))
                if qty < y <= max(2 * qty, qty + 2):
                    lo, hi = qty, y
                    qty = (lo + hi) / 2
                    rest = rest[m2.end():].lstrip()
        mh = _HALF_WORD_RE.match(rest)               # "1 yarım limon" = yarim limon
        if mh and lo is None:
            qty *= 0.25 if mh.group(1) == "çeyrek" else 0.5
            rest = rest[mh.end():].lstrip()
        mb = _BUCUK_RE.match(rest)
        if mb:
            qty += 0.5
            rest = rest[mb.end():].lstrip()
        return qty, (lo if lo is not None else qty), (hi if hi is not None else qty), rest
    mw = _WORD_QTY_RE.match(s)
    if mw:
        word = mw.group(1)
        rest = s[mw.end():].lstrip()
        qty = float(_WORD_NUM[word])
        mb = _BUCUK_RE.match(rest)
        if mb:
            qty += 0.5
            rest = rest[mb.end():].lstrip()
        else:
            mw2 = _WORD_QTY_RE.match(rest)
            if mw2 and word not in ("yarım", "yarim", "çeyrek", "birkaç"):
                w2 = mw2.group(1)
                if w2 == "çeyrek":                   # "bir çeyrek", "üç çeyrek"
                    qty, rest = qty * 0.25, rest[mw2.end():].lstrip()
                elif w2 in ("yarım", "yarim"):       # "bir yarım" = yarim
                    qty, rest = qty * 0.5, rest[mw2.end():].lstrip()
                elif word == "bir" and w2 == "iki":  # "bir iki dal"
                    qty, rest = 1.5, rest[mw2.end():].lstrip()
        return qty, qty, qty, rest
    return None, None, None, s


def _match_unit(s: str) -> tuple[str | None, str]:
    f = _fold_keep(s)
    for unit, rx in _UNIT_RE:
        m = rx.match(f)
        if m:
            return unit, s[m.end():].lstrip(" .")
    return None, s


def _clean_name(s: str) -> str:
    s = _ALT_RE.sub("", s)
    s = _REMARK_RE.sub("", s)
    s = _ROOM_TEMP_RE.sub(" ", s)
    s = re.sub(r"\s-.*$", "", s)                     # "yumurta -akı içine-" -> "yumurta"
    s = re.sub(r"[:;].*$", "", s)                    # "un: elenmiş" -> "un"
    s = _SIZE_ANY_RE.sub(" ", s)
    s = _DESC_RE.sub(" ", s)
    s = re.sub(rf"[^0-9{_L}%' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" '")
    m = _EGG_RE.match(s)
    if m:
        s = "yumurta"
    prev = None
    while prev != s:                                 # sondaki dolgu sozcukleri
        prev = s
        s = _TRAIL_RE.sub("", s).strip()
    s = re.sub(r"^(?:adet|tane|kadar|de|da|ve|ile)\s+", "", s).strip()
    return s


_QTY_UNIT_INSIDE_RE = re.compile(
    rf"(?<![{_L}\d./])(?=(?:\d+(?:\.\d+)?(?:\s*/\s*\d+)?|yarım|çeyrek|bir\s+buçuk)\s+(?:(?:tepeleme|silme)\s+)?(?:" + _UNIT_ANY + r")(?![a-z]))")


def parse_segment(seg: str, raw: str | None = None) -> Parsed:
    """Tek bir malzeme parcasini ayristirir (virgul / arti ayrimi yapilmis kabul edilir)."""
    p = Parsed(raw=raw if raw is not None else seg)
    s = _pre(seg)
    if not s:
        p.kind = "empty"
        return p

    # parantez icleri
    notes = [(m.group(1) or m.group(2) or "").strip() for m in _PAREN_RE.finditer(s)]
    if notes:
        p.note = "; ".join(n for n in notes if n)
        s = re.sub(r"\s+", " ", _PAREN_RE.sub(" ", s)).strip()
    s = s.replace("(", " ").replace(")", " ").strip()
    if p.note:
        ma = _NOTE_AMOUNT_RE.search(p.note)
        if ma:
            _set_note_amount(p, _to_float(ma.group(1)), ma.group(2))
    if not s:
        p.kind = "empty"
        return p

    # not / aciklama cumlesi ("... da kullanilabilir.", "Su bardağı ölçüsü 200 ml")
    starts_num = bool(re.match(r"^(?:yaklaşık\s+)?\d", s))
    if _NOTE_WORDS_RE.search(s) and (not starts_num or "ölçüsü" in s):
        p.kind = "note"
        return p
    if not starts_num and len(s.split()) >= 9:
        p.kind = "note"
        return p

    # bolum basligi: "Şerbeti için:", "Üzeri için", "Hamuru:"
    if _HEADER_RE.match(s) and not re.search(r"\d", s):
        tail = re.sub(r"\s*(?:için)?\s*:?\s*$", "", s)
        if len(tail.split()) <= 4:
            p.kind = "header"
            p.name = tail
            return p

    # "Kızartmak için sıvı yağ", "Üzeri için 1 yumurta sarısı"
    mp = _PURPOSE_RE.match(s)
    if mp and not re.search(r"\d", mp.group("p")):
        ptxt = mp.group("p").strip()
        for key, pat in _PURPOSE:
            if re.search(rf"(?<![{_L}])(?:" + pat + r")", ptxt):
                p.purpose = key
                break
        if p.purpose or len(ptxt.split()) <= 3:
            p.purpose = p.purpose or "diger"
            s = mp.group("rest").strip()
            if not s:
                p.kind = "header"
                p.name = ptxt
                return p
    mpp = _PREFIX_PURPOSE_RE.match(s)                # "Üzerine susam"
    if mpp:
        p.purpose = p.purpose or "uzeri"
        s = s[mpp.end():]

    # belirsiz miktar ifadeleri
    for key, rx in _VAGUE_RE:
        if rx.search(s):
            p.vague = p.vague or key
            s = re.sub(r"\s+", " ", rx.sub(" ", s)).strip()

    # miktar basta degilse: "Rendelenmiş 1 adet soğan", "Un 2 su bardağı"
    prefix = ""
    if not re.match(r"^(?:yaklaşık\s+|ve\s+)?(?:\d|yarım|çeyrek)", s):
        mi = _QTY_UNIT_INSIDE_RE.search(_fold_keep(s))
        if mi and 0 < mi.start() and len(s[:mi.start()].split()) <= 4:
            prefix, s = s[:mi.start()].strip(), s[mi.start():]

    qty, lo, hi, rest = _match_qty(s)
    implied_unit_only = False
    if qty is None:
        u0, r0 = _match_unit(s)                      # "Çay kaşığının ucuyla tuz": miktar yazilmamis, 1 kabul edilir
        if u0 in SPOON_CUP_UNITS and _TIP_RE.match(r0):
            qty = lo = hi = 1.0
            rest = s
            implied_unit_only = True
    if qty is not None:
        mm = _PRE_UNIT_MOD_RE.match(rest)            # "1 tepeleme yemek kaşığı", "1 büyük su bardağı"
        mod = None
        rest_after_mod = rest
        if mm:
            mod = mm.group("m")
            rest_after_mod = rest[mm.end():]
        unit, rest2 = _match_unit(rest_after_mod)
        if unit is None and mm:
            unit, rest2 = _match_unit(rest)
            if unit is not None:
                mod = None
        if unit is not None:
            p.unit, p.unit_explicit = unit, True
            if mod in ("tepeleme", "tepeli"):
                p.heaped = "tepeleme"
            elif mod == "silme":
                p.heaped = "silme"
            elif mod in ("büyük", "iri"):
                p.size = "buyuk"
            elif mod in ("küçük", "ufak", "minik"):
                p.size = "kucuk"
            rest = rest2
            mt = _TIP_RE.match(rest) if p.unit in SPOON_CUP_UNITS else None
            if mt:                                   # "1 çay kaşığının ucuyla karbonat"
                p.adjust *= 0.25
                rest = rest[mt.end():]
            prev = None
            while prev != rest:                      # "kadar", "dolusu", "tepeleme", "silme", "yakın"
                prev = rest
                mo = _POST_UNIT_RE.match(rest)
                if mo:
                    if mo.group("heap"):
                        p.heaped = "tepeleme"
                    elif mo.group("level"):
                        p.heaped = "silme"
                    elif mo.group("near") and p.unit in VOLUME_UNITS:
                        p.adjust *= 0.95
                    rest = rest[mo.end():]
            if p.unit in VOLUME_UNITS:
                ml = _LESS_MORE_RE.match(rest)       # "1 su bardağından 1 parmak eksik süt"
                if ml:
                    p.adjust *= 0.9 if ml.group("lm") in ("eksik", "az") else 1.1
                    rest = rest[ml.end():]
            ms = _SIZE_RE.match(rest)                # "2 adet orta boy soğan"
            if ms and p.unit in ("adet", "bas", "dilim", "parca"):
                p.size = _SIZE_MAP[ms.group("s")]
                rest = rest[ms.end():]
        elif not implied_unit_only:
            ms = _SIZE_RE.match(rest)                # "2 büyük boy patates", "1 orta soğan"
            if ms:
                p.size = _SIZE_MAP[ms.group("s")]
                rest = rest[ms.end():]
                unit2, rest3 = _match_unit(rest)     # "1 büyük baş sarımsak"
                if unit2 in ("adet", "bas", "dilim", "demet", "parca"):
                    p.unit, p.unit_explicit, rest = unit2, True, rest3
            if p.unit is None:
                p.unit = "adet"
        p.qty, p.qty_min, p.qty_max = qty, lo, hi
        s = rest
        # "1 paket krema 200 ml", "1 paket 200 ml'lik krema": satir icindeki acik miktar
        if p.unit not in ("g", "kg", "ml", "l"):
            me = _EMBED_AMOUNT_RE.search(s)
            if me and p.note_amount is None:
                _set_note_amount(p, float(me.group(1)), me.group(2))
            if me:
                s = (s[:me.start()] + " " + s[me.end():]).strip()

    if prefix:
        s = (prefix + " " + s).strip()
    msz = _SIZE_ANY_RE.search(s)                     # "haşlanmış orta boy patates"
    if msz and p.size is None:
        p.size = _SIZE_MAP[msz.group("s")]
    mla = _LEAD_AMOUNT_WORD_RE.match(s)              # "az tuz", "bol sıvı yağ"
    if mla and p.qty is None:
        p.vague = p.vague or ("biraz" if mla.group("w") == "az" else "bol")
        s = s[mla.end():]
    p.name = _clean_name(s)
    if re.fullmatch(r"[\d ./%]*", p.name):           # ad kalmadi ("1", "2 5")
        p.name = ""
    if not p.name:
        p.kind = "empty"
        return p
    if p.qty is None and p.vague is None:
        p.vague = "miktar_yok"
    return p


def _set_note_amount(p: Parsed, val: float, u: str) -> None:
    if u in ("kg", "kilo"):
        p.note_amount, p.note_unit = val * 1000, "g"
    elif u in ("gram", "gr", "g"):
        p.note_amount, p.note_unit = val, "g"
    elif u in ("litre", "lt", "l"):
        p.note_amount, p.note_unit = val * 1000, "ml"
    else:
        p.note_amount, p.note_unit = val, "ml"


_SPLIT_RE = re.compile(r"\s*[,;]\s*|\s+ve\s+")
_STARTS_QTY_RE = re.compile(
    r"^(?:yaklaşık\s+)?(?:\d|yarım\b|çeyrek\b|bir\s+(?:buçuk|su|çay|yemek|tatlı|tutam|demet|adet|paket|avuç|diş|kase|fincan|bardak|kaşık)\b|iki\b|üç\b)")
_ONLY_NUM_RE = re.compile(r"^\s*(\d+(?:\.\d+)?(?:\s*/\s*\d+)?|\d+\s+\d+\s*/\s*\d+)\s*$")


def _protect(s: str) -> str:
    return _PAREN_RE.sub(lambda m: m.group(0).replace(",", "\x00").replace(";", "\x01").replace(" ve ", " \x02 ").replace("+", "\x03"), s)


def _restore(t: str) -> str:
    return t.replace("\x00", ",").replace("\x01", ";").replace("\x02", "ve").replace("\x03", "+")


def _parse_plus(s: str, raw: str) -> list[Parsed] | None:
    """"1 su bardağı + 2 yemek kaşığı un", "1 + 1/4 su bardağı un", "1 yumurta + 1 yumurta sarısı"."""
    parts = [x.strip() for x in s.split("+")]
    if len(parts) < 2 or any(not x for x in parts):
        return None
    carry = 0.0
    out: list[Parsed] = []
    for part in parts:
        mnum = _ONLY_NUM_RE.match(part)
        if mnum:                                     # "1 +" : bir sonraki parcanin miktarina eklenir
            q, _, _, _ = _match_qty(part.strip())
            carry += q or 0.0
            continue
        pp = parse_segment(part, raw=raw)
        if pp.kind == "empty" and pp.qty is None:
            # "2 su bardağı" gibi adsiz parca: parse_segment bos doner; miktar/birimi elle oku
            q, lo, hi, rest = _match_qty(_pre(part))
            if q is None:
                continue
            u, rest2 = _match_unit(rest)
            pp = Parsed(raw=raw, qty=q, qty_min=lo, qty_max=hi, unit=u or "adet", unit_explicit=u is not None, name="")
            pp.kind = "ingredient"
        if carry and pp.qty is not None:
            pp.qty += carry
            pp.qty_min = (pp.qty_min or 0) + carry
            pp.qty_max = (pp.qty_max or 0) + carry
            carry = 0.0
        out.append(pp)
    if not out:
        return None
    last_name = ""
    for pp in reversed(out):                         # adsiz parcalar sonraki adi devralir
        if pp.name:
            last_name = pp.name
        elif last_name and pp.qty is not None:
            pp.name, pp.kind = last_name, "ingredient"
    out = [pp for pp in out if pp.kind == "ingredient" and pp.name]
    return out or None


def parse_line(raw: str) -> list[Parsed]:
    """Bir malzeme satirini ayristirir; satirda birden cok malzeme varsa ("tuz, karabiber") hepsini dondurur."""
    s = html.unescape(html.unescape(str(raw or ""))).strip()
    s = _INVISIBLE_RE.sub("", s)
    if not s:
        return [Parsed(raw=s, kind="empty")]
    protected = _protect(s)
    low = re.sub(r"(?<=\d),(?=\d)", ".", tr_lower(protected))            # "1,5" ondalik virguldur, ayirici degil
    low = re.sub(r"(?<=\d)[.,]\s+(?=(?:5|25|75)(?!\d))", ".", low)        # "2, 5" -> 2.5
    each = bool(_EACH_RE.search(low))                                     # "1'er çay kaşığı tuz, karabiber"

    whole = parse_segment(_restore(low), raw=s)
    if whole.kind in ("header", "note"):
        return [whole]

    if "+" in low:
        got = _parse_plus(_restore(low), raw=s)
        if got:
            return got

    parts = [x for x in _SPLIT_RE.split(low) if x and x.strip()]
    if len(parts) <= 1:
        return [whole]
    parts = [_restore(x).strip() for x in parts]
    first_has_qty = bool(_STARTS_QTY_RE.match(_pre(parts[0])))
    out: list[Parsed] = [parse_segment(parts[0], raw=s)]
    for part in parts[1:]:
        pp = _pre(part)
        if not pp:
            continue
        if _STARTS_QTY_RE.match(pp):
            out.append(parse_segment(part, raw=s))
            continue
        words = pp.split()
        is_descr = bool(_PARTICIPLE_RE.search(words[-1])) or bool(_DESC_RE.fullmatch(pp)) or len(words) > 3
        if is_descr or re.search(r"\d", pp):
            continue                                                      # aciklama: "1 su bardağı ceviz, iri kıyılmış"
        if not first_has_qty or len(words) <= 3:
            nxt = parse_segment(part, raw=s)
            if each and out[0].qty is not None and nxt.kind == "ingredient" and nxt.qty is None:
                nxt.qty, nxt.qty_min, nxt.qty_max = out[0].qty, out[0].qty_min, out[0].qty_max
                nxt.unit, nxt.unit_explicit, nxt.vague = out[0].unit, out[0].unit_explicit, None
            out.append(nxt)
    out = [o for o in out if o.kind == "ingredient"]
    return out or [Parsed(raw=s, kind="empty")]
