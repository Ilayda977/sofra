"""Gram tahmini (nefis/portion.py) ve kutudan maske (nefis/segment.py) icin testler. Model ya da ag gerektirmez."""
import math

import numpy as np
import pytest

from nefis import portion, recognize, segment
from nefis.dishes import COOK_GROUPS, DISHES
from nefis.portion import Physics


def ph(bicim="yayvan", h=1.0, rho=1.0, taban=None, birim=0.0, por=None):
    return Physics(bicim, h, rho, taban, birim, "adet" if birim else "", por, "test")


# ----------------------------------------------------------------------------- tablolar
def test_group_physics_covers_all_cook_groups():
    assert set(portion.GROUP_PHYSICS) == set(COOK_GROUPS)
    for g in portion.GROUP_PHYSICS.values():
        assert g["bicim"] in portion.FORMS
        assert 0.1 <= g["rho"] <= 1.3 and g["h"] > 0 and g["porsiyon"] > 0


def test_physics_for_every_dish_is_usable():
    for key in DISHES:
        p = portion.physics_for(key)
        assert p.bicim in portion.FORMS and p.h > 0 and 0.05 <= p.rho <= 1.6
        assert p.porsiyon and p.porsiyon[0] <= p.porsiyon[1] <= p.porsiyon[2]


def test_physics_for_unknown_dish_uses_grok_form():
    p = portion.physics_for("", None, "sivi")
    assert (p.bicim, p.kaynak, p.porsiyon) == ("sivi", "genel", None)
    assert portion.physics_for("yok_boyle_yemek", None, "sacma").bicim == "yigin"
    g = portion.physics_for("", None, "yigin", grok_h=3.0, grok_rho=0.3)        # katalog disi: Grok'un yukseklik ve yogunlugu
    assert (g.h, g.rho, g.kaynak) == (3.0, 0.3, "grok")
    assert portion.physics_for("", None, "yigin", grok_h=90, grok_rho=9).rho == 1.4   # sacma degerler kirpilir
    assert portion.physics_for("", None, "butun", grok_h=6.0).h == pytest.approx(4.0)  # butun: kalinligin 2/3'u


# ----------------------------------------------------------------------------- alan ve geometri
def test_area_cm2_scale_and_tilt():
    assert portion.area_cm2(40000, 20, 1.0, "yayvan") == pytest.approx(100)
    assert portion.area_cm2(40000, 20, 0.5, "yayvan") == pytest.approx(200)      # duz yemek: egim tam duzeltilir
    assert portion.area_cm2(40000, 20, 0.5, "butun") == pytest.approx(100)       # kure: izdusum egimden etkilenmez
    assert 100 < portion.area_cm2(40000, 20, 0.5, "yigin") < 200                 # yigin: kismi duzeltme
    assert portion.area_cm2(0, 20, 1.0, "yayvan") == 0 and portion.area_cm2(100, 0, 1.0, "yayvan") == 0


def test_geometric_grams_by_form():
    g, h = portion.geometric_grams(ph("yayvan", h=0.5, rho=0.5), 490)            # 25 cm lahmacun
    assert g == pytest.approx(122.5) and h == pytest.approx(0.5)
    a = math.pi * 6 ** 2                                                         # 12 cm sivi yuzeyi, kase
    g, h = portion.geometric_grams(ph("sivi", h=4.0, rho=1.0), a, kap_tur="kase")
    assert h == pytest.approx(portion.LIQUID_DEPTH["kase"] * 12) and g == pytest.approx(a * h)
    g2, h2 = portion.geometric_grams(ph("sivi", h=2.0, rho=1.0), a, kap_tur="duz_tabak")
    assert h2 == pytest.approx(2.0)                                              # kase degilse yemegin kendi yuksekligi
    assert portion.geometric_grams(ph("bardakta"), 30) is None
    assert portion.geometric_grams(ph("yayvan"), 0) is None


def test_mound_height_follows_exponent_and_is_clipped(monkeypatch):
    p = ph("yigin", h=2.0, rho=1.0, taban=100)
    assert portion.geometric_grams(p, 100)[1] == pytest.approx(2.0)
    assert portion.geometric_grams(p, 400)[1] == pytest.approx(2.0 * 4 ** portion.YIGIN_EXP)   # varsayilan us 0: yukseklik sabit
    monkeypatch.setattr(portion, "YIGIN_EXP", 0.25)
    assert portion.geometric_grams(p, 200)[1] == pytest.approx(2.0 * 2 ** 0.25)
    assert portion.geometric_grams(p, 5000)[1] == pytest.approx(3.0)             # en cok 1.5 kat
    assert portion.geometric_grams(p, 1)[1] == pytest.approx(1.4)                # en az 0.7 kat


def test_grok_height_is_blended_and_clipped():
    p = ph("yayvan", h=2.0)
    assert portion.geometric_grams(p, 100, h_grok=2.0)[1] == pytest.approx(2.0)
    assert 2.0 < portion.geometric_grams(p, 100, h_grok=4.0)[1] < 4.0
    assert portion.geometric_grams(p, 100, h_grok=400.0)[1] == portion.geometric_grams(p, 100, h_grok=5.0)[1]   # 2.5 kata kirpilir
    whole = ph("butun", h=4.0)                                                   # butun yiyecekte Grok kalinlik verir: 2/3'u ortalama
    assert portion.geometric_grams(whole, 100, h_grok=6.0)[1] == pytest.approx(4.0)


# ----------------------------------------------------------------------------- birlestirme
def test_fuse_single_and_equal_weights():
    f = portion.fuse([{"kaynak": "grok", "gram": 200, "sigma": 0.4}])
    assert f["gram"] == pytest.approx(200) and f["dusuk"] < 200 < f["yuksek"]
    es = [{"kaynak": "a", "gram": 100, "sigma": 0.4}, {"kaynak": "b", "gram": 400, "sigma": 0.4}]
    f = portion.fuse(es)
    assert f["gram"] == pytest.approx(200)                                       # geometrik ortalama
    assert sum(e["agirlik"] for e in es) == pytest.approx(1.0, abs=0.01)


def test_fuse_prefers_precise_source_and_clips_outlier():
    es = [{"kaynak": "a", "gram": 100, "sigma": 0.1}, {"kaynak": "b", "gram": 300, "sigma": 0.6}]
    assert portion.fuse(es)["gram"] < 115
    es = [{"kaynak": "a", "gram": 100, "sigma": 0.3}, {"kaynak": "b", "gram": 110, "sigma": 0.3}, {"kaynak": "alan", "gram": 1000, "sigma": 0.3}]
    f = portion.fuse(es)
    plain = math.exp(sum(math.log(e["gram"]) for e in es) / 3)
    assert f["gram"] < 150 < plain                                               # aykiri kaynak sonucu surukleyemez
    assert es[2]["kirpildi"] and not es[0]["kirpildi"]
    assert portion.fuse([]) is None and portion.fuse([{"kaynak": "x", "gram": 0, "sigma": 0.3}]) is None


def test_fuse_range_widens_when_sources_disagree():
    agree = portion.fuse([{"kaynak": "a", "gram": 200, "sigma": 0.4}, {"kaynak": "b", "gram": 210, "sigma": 0.4}])
    clash = portion.fuse([{"kaynak": "a", "gram": 80, "sigma": 0.4}, {"kaynak": "b", "gram": 500, "sigma": 0.4}])
    assert clash["sigma"] > agree["sigma"]


def test_nice_rounding():
    assert portion.nice(183.4) == 185 and portion.nice(42.4) == 42 and portion.nice(99.6) == 100


# ----------------------------------------------------------------------------- oge tahmini
KAP = {"no": 1, "tur": "duz_tabak", "cap_cm": 26.0, "cap_kaynak": "grok", "uzun_px": 520.0, "kisa_px": 520.0, "egim": 1.0,
       "yontem": "maske", "kalite": 0.95, "alan_px": math.pi / 4 * 520 * 520, "kesik": False}


def olcum(**kw):
    m = {"key": "pirinc_pilavi", "alan_px": 40000.0, "maske_guven": 0.9, "maske_yontem": "dino", "ortusme": 0.0, "adet": 0,
         "grok_gram": 180, "grok_h": 0, "grok_bicim": "yigin"}
    m.update(kw)
    return m


def kaynaklar(t):
    return {e["kaynak"]: e for e in t["tahminler"]}


def test_estimate_without_scale_has_no_area_estimate():
    t = portion.estimate_item(olcum(), None)
    assert set(kaynaklar(t)) == {"grok", "onsel"} and t["alan_cm2"] is None and t["gram"] > 0
    assert t["gram_dusuk"] <= t["gram"] <= t["gram_yuksek"]


def test_estimate_with_plate_uses_area_and_scales_with_plate_size():
    t = portion.estimate_item(olcum(), KAP)
    k = kaynaklar(t)
    assert "alan" in k and t["alan_cm2"] == pytest.approx(100, rel=0.01)         # 20 px/cm -> 40000 px = 100 cm2
    big = portion.estimate_item(olcum(), {**KAP, "cap_cm": 32.0})
    assert kaynaklar(big)["alan"]["gram"] > k["alan"]["gram"]                    # ayni piksel, daha buyuk tabak -> daha cok gram


def test_user_plate_size_is_trusted_more_than_grok_guess():
    g = kaynaklar(portion.estimate_item(olcum(), KAP))["alan"]["sigma"]
    u = kaynaklar(portion.estimate_item(olcum(), {**KAP, "cap_kaynak": "kullanici"}))["alan"]["sigma"]
    cut = kaynaklar(portion.estimate_item(olcum(), {**KAP, "kesik": True}))["alan"]["sigma"]
    assert u < g < cut


def test_weak_conditions_raise_area_uncertainty():
    base = kaynaklar(portion.estimate_item(olcum(), KAP))["alan"]
    stacked = kaynaklar(portion.estimate_item(olcum(ortusme=0.6), KAP))["alan"]
    boxy = kaynaklar(portion.estimate_item(olcum(maske_yontem="kutu"), KAP))["alan"]
    full = kaynaklar(portion.estimate_item(olcum(alan_px=0.95 * KAP["alan_px"]), KAP))["alan"]
    assert stacked["sigma"] > base["sigma"] and boxy["sigma"] > base["sigma"]
    assert stacked["uyari"] and full["uyari"] and not base["uyari"]
    assert "alan" not in kaynaklar(portion.estimate_item(olcum(maske_yontem="ortak"), KAP))   # ortak maske: alan kullanilmaz


def test_count_estimate_and_drinks():
    por = [{"etiket": "1 adet", "gram": 30}]
    t = portion.estimate_item(olcum(key="anne_koftesi", adet=5, grok_gram=150, grok_bicim="adetli"), None, por)
    p = portion.physics_for("anne_koftesi", por)
    if p.birim_g:
        assert kaynaklar(t)["adet"]["gram"] == pytest.approx(5 * p.birim_g, abs=1)
    one = kaynaklar(portion.estimate_item(olcum(key="cay", adet=1, grok_gram=100, grok_bicim="bardakta"), KAP))
    two = kaynaklar(portion.estimate_item(olcum(key="cay", adet=2, grok_gram=200, grok_bicim="bardakta"), KAP))
    assert "alan" not in one                                                     # bardakta: alan hesabi yok
    cup = {**KAP, "tur": "fincan", "cap_cm": 8.0}                                # fincandan olcek alinmaz (yandan gorunur)
    assert "alan" not in kaynaklar(portion.estimate_item(olcum(key="sutlac", grok_bicim="sivi"), cup))
    if "adet" not in one:
        assert two["onsel"]["gram"] == pytest.approx(2 * one["onsel"]["gram"], abs=1)


def test_count_estimate_is_dropped_when_piece_size_disagrees():
    por = [{"etiket": "1 adet", "gram": 30}]
    p = portion.physics_for("anne_koftesi", por)
    if not p.birim_g:
        pytest.skip("kofte icin birim agirligi yok")
    ref = p.birim_g / (p.rho * p.h)                                              # bir koftenin beklenen alani, cm2
    px = lambda cm2: cm2 * 400.0                                                 # KAP: 20 px/cm -> 400 px/cm2  # noqa: E731
    same = portion.estimate_item(olcum(key="anne_koftesi", adet=4, alan_px=px(4 * ref), grok_bicim="adetli"), KAP, por)
    tiny = portion.estimate_item(olcum(key="anne_koftesi", adet=40, alan_px=px(4 * ref), grok_bicim="adetli"), KAP, por)
    assert "adet" in kaynaklar(same) and "adet" not in kaynaklar(tiny)            # 40 "parca" ama her biri koftenin onda biri kadar


def test_reestimate_matches_measure_math_and_reacts_to_plate():
    items = [{"id": 1, "container": 1, "olcum": olcum()}]
    a = recognize.reestimate(items, [dict(KAP)])[0]["tahmin"]
    b = recognize.reestimate(items, [{**KAP, "cap_cm": 20.0, "cap_kaynak": "kullanici"}])[0]["tahmin"]
    assert a["gram"] == portion.estimate_item(olcum(), {**KAP, "px_cm": 20.0})["gram"]
    assert kaynaklar(b)["alan"]["gram"] < kaynaklar(a)["alan"]["gram"]
    assert b["olcek"]["cap_kaynak"] == "kullanici"


# ----------------------------------------------------------------------------- kap elipsi
def test_shape_from_mask_ellipse_and_rectangle():
    import cv2

    m = np.zeros((400, 600), np.uint8)
    cv2.ellipse(m, ((300, 200), (400, 240), 0), 1, -1)
    e = portion._shape_from_mask(m.astype(bool))
    assert e["sekil"] == "elips" and e["merkez"] == pytest.approx([300, 200], abs=3)
    assert e["uzun"] == pytest.approx(400, rel=0.03) and e["kisa"] == pytest.approx(240, rel=0.04)
    assert e["kalite"] > 0.95 and not e["kesik"]
    sq = np.zeros((400, 600), np.uint8)                                          # kare tabak: elips degil dortgen secilmeli
    cv2.rectangle(sq, (180, 80), (420, 320), 1, -1)
    r = portion._shape_from_mask(sq.astype(bool))
    assert r["sekil"] == "dortgen" and r["uzun"] == pytest.approx(240, rel=0.03) and len(r["kose"]) == 4
    assert portion._shape_from_mask(np.zeros((50, 50), bool)) is None


# ----------------------------------------------------------------------------- segment
def test_box_helpers():
    assert segment.box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1)
    assert segment.box_iou([0, 0, 0.5, 1], [0.5, 0, 1, 1]) == 0
    ov = segment.box_overlap_frac([[0, 0, 1, 1], [0, 0, 0.5, 0.5], None])
    assert ov == [0.25, 1.0, 0.0]


def test_mask_polygons_and_clean():
    m = np.zeros((100, 200), bool)
    m[20:80, 40:160] = True
    m[5:7, 5:7] = True                                                           # ufak leke
    m[45:50, 90:95] = False                                                      # ufak delik
    c = segment._clean(m, keep_small=False)
    assert not c[5, 5] and c[47, 92] and c[50, 100]
    polys = segment.mask_polygons(c)
    assert len(polys) == 1
    xs, ys = [p[0] for p in polys[0]], [p[1] for p in polys[0]]
    assert min(xs) == pytest.approx(0.2, abs=0.02) and max(xs) == pytest.approx(0.8, abs=0.02)
    assert min(ys) == pytest.approx(0.2, abs=0.03) and max(ys) == pytest.approx(0.8, abs=0.03)


def test_guided_filter_keeps_color_edge():
    I = np.zeros((40, 80, 3), np.float32)
    I[:, 40:] = 1.0                                                              # sol siyah, sag beyaz
    P = np.zeros((40, 80, 1), np.float32)
    P[:, 30:] = 1.0                                                              # olasilik kenari 10 piksel kaymis
    out = segment._guided_filter_color(I, P, r=8, eps=1e-3)[..., 0]
    assert out[20, 45] > 0.9 and out[20, 20] < 0.2
    assert out[20, 36] < P[20, 36, 0]                                            # kayik bolge renk kenarina dogru cekilir


def _synthetic_scene():
    """Iki yemek + arka plan: her bolgenin kendine ozgu oznitelik yonu ve rengi var."""
    rng = np.random.default_rng(0)
    h, w, D = 32, 32, 24
    dirs = rng.normal(size=(3, D)).astype(np.float32)
    lab = np.zeros((h, w), int)
    lab[6:20, 4:15] = 1
    lab[10:26, 17:29] = 2
    F = dirs[lab] + 0.15 * rng.normal(size=(h, w, D)).astype(np.float32)
    F /= np.linalg.norm(F, axis=-1, keepdims=True)
    colors = np.array([[230, 230, 230], [200, 60, 40], [60, 150, 60]], np.uint8)
    rgb = np.kron(colors[lab], np.ones((8, 8, 1), np.uint8))
    truth = [np.kron(lab == k, np.ones((8, 8), bool)) for k in (1, 2)]
    return rgb, F, truth


def test_segment_boxes_separates_two_foods_from_sloppy_boxes():
    rgb, F, truth = _synthetic_scene()
    boxes = [[3 / 32, 4 / 32, 17 / 32, 21 / 32], [15 / 32, 9 / 32, 30 / 32, 28 / 32]]      # bilerek genis ve ortusen kutular
    segs, info = segment.segment_boxes(rgb, boxes, feats=F)
    assert info["n"] == 2 and info["bg_seed"] == "dis"
    for s, t in zip(segs, truth):
        inter, union = (s.mask & t).sum(), (s.mask | t).sum()
        assert inter / union > 0.85
        assert s.method == "dino" and s.polygons and s.confidence > 0.6
    assert not (segs[0].mask & segs[1].mask).any()                               # ayni piksel iki yemege verilmez


def test_segment_boxes_handles_missing_and_duplicate_boxes():
    rgb, F, truth = _synthetic_scene()
    b = [3 / 32, 4 / 32, 17 / 32, 21 / 32]
    segs, info = segment.segment_boxes(rgb, [None, b, list(b)], feats=F)
    assert segs[0] is None and segs[1].method == "ortak" and segs[2].method == "ortak"
    assert (segs[1].mask == segs[2].mask).all()
    assert segment.segment_boxes(rgb, [None], feats=F)[1] == {"n": 0}


# ----------------------------------------------------------------------------- kalibrasyon ve SAM arka ucu
def test_calibration_scales_sources(monkeypatch):
    monkeypatch.setattr(portion, "KALIB", {"grok_a": 0.0, "grok_b": 1.0, "alan_k": {}})
    raw = kaynaklar(portion.estimate_item(olcum(), KAP))
    monkeypatch.setattr(portion, "KALIB", {"grok_a": math.log(0.5), "grok_b": 1.0, "alan_k": {"yigin": 0.5}})
    cal = kaynaklar(portion.estimate_item(olcum(), KAP))
    assert cal["alan"]["gram"] == pytest.approx(raw["alan"]["gram"] / 2, abs=3)
    assert cal["grok"]["gram"] == pytest.approx(raw["grok"]["gram"] / 2, abs=3) and cal["grok"]["ham"] == 180
    assert "düzeltme" in cal["alan"]["aciklama"] and "düzeltildi" in cal["grok"]["aciklama"]
    assert "düzeltme" not in raw["alan"]["aciklama"]


def test_shipped_calibration_is_sane():
    k = portion.KALIB
    assert 0.8 <= k["grok_b"] <= 1.2 and abs(k["grok_a"]) < 0.5
    assert all(f in portion.FORMS and 0.4 <= v <= 2.0 for f, v in k["alan_k"].items())
    assert portion.SIGMA["onsel_min"] >= portion.SIGMA["grok"]                   # tipik porsiyon olcumlerden zayif tutulur


def test_pick_backend_respects_explicit_choice():
    assert segment.pick_backend("dino") == "dino" and segment.pick_backend("sam") == "sam"
    assert segment.pick_backend("auto") in ("sam", "dino")


def test_sam_backend_gives_overlap_to_smaller_mask(monkeypatch):
    from nefis import sam

    H, W = 80, 120
    big = np.zeros((H, W), bool)
    big[10:70, 10:110] = True                                                    # tabaktaki yemek
    small = np.zeros((H, W), bool)
    small[30:50, 40:70] = True                                                   # ustundeki garnitur (buyugun icinde)

    def fake(rgb, boxes, model_id=None):
        masks = [big, small][:len(boxes)]
        return masks, [np.where(m, 6.0, -6.0).astype(np.float32) for m in masks], [0.95] * len(masks)

    monkeypatch.setattr(sam, "masks_from_boxes", fake)
    rgb = np.zeros((H, W, 3), np.uint8)
    boxes = [[10 / W, 10 / H, 110 / W, 70 / H], [40 / W, 30 / H, 70 / W, 50 / H]]
    segs, info = segment.segment_boxes(rgb, boxes, backend="sam")
    assert info == {"n": 2, "backend": "sam"} and all(s.method == "sam" for s in segs)
    assert not (segs[0].mask & segs[1].mask).any()                               # ayni piksel iki ogeye verilmez
    assert segs[1].mask[40, 55] and not segs[0].mask[40, 55] and segs[0].mask[15, 20]
    assert segs[1].polygons and segs[0].confidence == pytest.approx(0.95)
