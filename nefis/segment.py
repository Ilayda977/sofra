"""Kutudan maskeye: bir tespit kaynaginin (Grok, ileride kendi tespit modelimiz) verdigi kutulari piksel maskesine cevirir.

Egitim ya da maske etiketi gerektirmez. Yontem (goruntu basina, saniyeler icinde):
  1. DINOv2 (kayitli ViT-B/14) ile yama oznitelikleri cikarilir (uzun kenar ~900 px -> ~64x64 yama).
  2. Tohumlar: kutularin disi = arka plan (masa, tabak kenari, catal...), her kutunun orta bolgesi = o yemek.
  3. Bu tohumlarla goruntuye ozel kucuk bir dogrusal siniflandirici egitilir, kutu icindeki yamalar etiketlenir, emin olunan
     yamalarla bir kez daha egitilir (kendi kendine duzeltme). Bir yama yalnizca kutusu onu kapsayan yemege atanabilir.
  4. Yama olasiliklari piksel cozunurlugune cikarilir ve renk kenarlarina oturtulur (renkli guided filter), kucuk parcalar
     atilir; son olarak maskenin kenari dar bir seritte GrabCut ile inceltilir (yama ozniteliklerinin disa tasmasini giderir).

Neden boyle: elimizde maske etiketli veri yok ve hazir bir segmentasyon agirligi indirilmedi. Kutu + yogun oznitelik, ayni tabakta
yan yana duran yemekleri (pilav + kuru fasulye) ayirabiliyor; cunku her yemegin kendi tohumu var. `segment_boxes` arayuzu sabit,
ileride arkasina SAM benzeri bir model konabilir.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

DINO_ID = "facebook/dinov2-with-registers-base"
PATCH = 14
LONG_SIDE = 896          # oznitelik cikarirken uzun kenar (14'un kati olacak sekilde yuvarlanir)
WORK_SIDE = 768          # piksel duzeyi inceltmenin yapildigi cozunurluk
BOX_PAD_REL = 0.10       # kutular kendi kenarinin bu orani kadar genisletilir: tespit kutulari cogu zaman biraz dar/kaymis
BOX_PAD_MIN = 0.015      # en az bu kadar (goruntu boyutuna oranla)
CORE_SCALE = 0.55        # kutunun ortasindaki tohum elipsinin kutuya orani
MIN_OUTSIDE = 0.04       # arka plan tohumu icin kutularin disinda kalmasi gereken en az yama orani
SAME_BOX_IOU = 0.7       # kutulari bu kadar ortusen iki oge ayri maskelenemez

_dino = {"model": None, "device": "cpu"}
_lock = threading.Lock()


@dataclass
class SegItem:
    mask: np.ndarray                     # bool, goruntu boyutunda
    area_frac: float                     # maskenin goruntuye orani
    fill: float                          # maske alani / kutu alani
    confidence: float                    # maskedeki ortalama olasilik (0-1); dusukse maske guvenilmez
    bbox: list[float] | None             # maskenin sikica saran kutusu (0-1)
    method: str = "dino"                 # dino | sam | kutu (maske cikarilamadi, kutu elipsi) | ortak (kutusu baska ogeyle ayni)
    polygons: list[list[list[float]]] = field(default_factory=list)


def _load():
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import AutoModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(DINO_ID, local_files_only=True).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    _dino.update(model=model, device=dev, n_skip=1 + int(getattr(model.config, "num_register_tokens", 0)))


def available() -> bool:
    """DINOv2 agirligi yerelde var mi (indirme yapilmaz)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(DINO_ID, "model.safetensors"), str)
    except Exception:
        return False


def dense_features(rgb: np.ndarray, long_side: int = LONG_SIDE) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> L2 normlu yama oznitelikleri (h, w, C) float32."""
    import cv2
    import torch

    H, W = rgb.shape[:2]
    s = long_side / max(H, W)
    h = max(4, round(H * s / PATCH))
    w = max(4, round(W * s / PATCH))
    im = cv2.resize(rgb, (w * PATCH, h * PATCH), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    x = (im.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    with _lock:
        if _dino["model"] is None:
            _load()
        t = torch.from_numpy(x).permute(2, 0, 1)[None].to(_dino["device"])
        if _dino["device"] == "cuda":
            t = t.half()
        with torch.no_grad():
            out = _dino["model"](pixel_values=t).last_hidden_state[0, _dino["n_skip"]:].float()
        f = torch.nn.functional.normalize(out, dim=-1).reshape(h, w, -1).cpu().numpy()
    return f


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_overlap_frac(boxes: list) -> list[float]:
    """Her kutunun, baska bir kutuyla ortusen alaninin kendi alanina orani (en buyuk tek ortusme)."""
    out = []
    for i, a in enumerate(boxes):
        best = 0.0
        if a:
            area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
            for j, b in enumerate(boxes):
                if i == j or not b:
                    continue
                ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                best = max(best, ix * iy / area)
        out.append(round(best, 3))
    return out


def _fit_linear(X: np.ndarray, y: np.ndarray, n_cls: int, steps: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """Sinif dengeli softmax regresyonu (goruntuye ozel, birkac yuz ornek). Agirlik (C, D) ve sapma (C,) dondurur."""
    import torch

    dev = _dino["device"]
    Xt = torch.from_numpy(X).to(dev) * 8.0
    yt = torch.from_numpy(y.astype(np.int64)).to(dev)
    cnt = torch.bincount(yt, minlength=n_cls).float().clamp(min=1)
    wcls = (1.0 / cnt) / (1.0 / cnt).sum() * n_cls
    Wt = torch.zeros(n_cls, X.shape[1], device=dev, requires_grad=True)
    bt = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.Adam([Wt, bt], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ Wt.T + bt, yt, weight=wcls) + 2e-4 * (Wt ** 2).sum()
        loss.backward()
        opt.step()
    return (Wt.detach() * 8.0).cpu().numpy(), bt.detach().cpu().numpy()


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def _guided_filter_color(I: np.ndarray, P: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Renkli guided filter (He ve ark.). I: (H, W, 3) 0-1, P: (H, W, C) -> (H, W, C). Olasilik haritalarini renk kenarina oturtur."""
    import cv2

    k = (2 * r + 1, 2 * r + 1)
    box = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    mI = box(I)
    H, W = I.shape[:2]
    cov = np.empty((H, W, 3, 3), np.float32)
    for a in range(3):
        for b in range(a, 3):
            v = box(I[..., a] * I[..., b]) - mI[..., a] * mI[..., b]
            cov[..., a, b] = v
            cov[..., b, a] = v
    cov += np.eye(3, dtype=np.float32) * eps
    inv = np.linalg.inv(cov)
    out = np.empty_like(P)
    for c in range(P.shape[2]):
        p = P[..., c]
        mp = box(p)
        cip = np.stack([box(I[..., a] * p) - mI[..., a] * mp for a in range(3)], -1)
        a_ = np.einsum("hwij,hwj->hwi", inv, cip)
        b_ = mp - (a_ * mI).sum(-1)
        out[..., c] = (box(a_) * I).sum(-1) + box(b_)
    return out


def _ellipse_weight(yy: np.ndarray, xx: np.ndarray, box: list[float]) -> np.ndarray:
    """Kutu merkezine eliptik uzaklik: 0 merkez, 1 kutu kenari."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    rx, ry = max((x2 - x1) / 2, 1e-4), max((y2 - y1) / 2, 1e-4)
    return np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)


def _clean(mask: np.ndarray, keep_small: bool) -> np.ndarray:
    """Kucuk parcalari at, delikleri kapat. keep_small: sayilabilir/dagilmis yemeklerde ufak parcalar da korunur."""
    import cv2

    m = mask.astype(np.uint8)
    if not m.any():
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        thr = areas.max() * (0.02 if keep_small else 0.08)
        ok = np.concatenate([[False], areas >= thr])
        m = ok[lab].astype(np.uint8)
    inv = 1 - m                                       # delik = maskenin icinde kalan, kenara degmeyen bosluk
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    Hh, Ww = m.shape
    for j in range(1, n):
        x, y, w, h, a = stats[j]
        touches = x == 0 or y == 0 or x + w >= Ww or y + h >= Hh
        if not touches and a < 0.04 * m.sum():
            m[lab == j] = 1
    return m.astype(bool)


def _refine_edge(img: np.ndarray, m: np.ndarray, others: np.ndarray, band: int) -> np.ndarray:
    """Maskenin kenarini renge gore inceltir (GrabCut), yalnizca kenarin +-band piksellik seridinde.

    Neden: ViT yama oznitelikleri nesnenin bir yama disina "tasar"; maske yemekten sistematik olarak biraz buyuk cikar ve
    alan (dolayisiyla gram) siser. Seridin ici kesin yemek, disi kesin arka plan sayilir; arasi renk modeline birakilir.
    others: baska yemeklere ait pikseller (bu yemege katilamaz). Sonuc cok degisirse (renkler ayirt edilemiyor) eski maske kalir.
    """
    import cv2

    ys, xs = np.where(m)
    if len(xs) < 40:
        return m
    H, W = m.shape
    pad = 3 * band
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad), max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
    roi = np.ascontiguousarray(img[y0:y1, x0:x1])
    mm = m[y0:y1, x0:x1].astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    sure_fg = cv2.erode(mm, k)
    sure_bg = (cv2.dilate(mm, k) == 0) | others[y0:y1, x0:x1]
    gc = np.where(mm == 1, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[sure_fg == 1] = cv2.GC_FGD
    gc[sure_bg] = cv2.GC_BGD
    if int(sure_fg.sum()) < 30 or int(sure_bg.sum()) < 30:
        return m
    try:
        cv2.grabCut(roi, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return m
    new = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    if not (0.6 * mm.sum() <= new.sum() <= 1.25 * mm.sum()):
        return m
    out = m.copy()
    out[y0:y1, x0:x1] = new
    return out


def mask_polygons(mask: np.ndarray, max_polys: int = 12, tol: float = 0.0035) -> list[list[list[float]]]:
    """Maskenin dis cevre(ler)i; koordinatlar 0-1. Arayuzde cizmek icin."""
    import cv2

    H, W = mask.shape
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:max_polys]
    out = []
    for c in cs:
        if cv2.contourArea(c) < 12:
            continue
        ap = cv2.approxPolyDP(c, tol * max(H, W), True)[:, 0, :]
        if len(ap) >= 3:
            out.append([[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in ap])
    return out


def pick_backend(prefer: str = "auto") -> str:
    """Hangi maske yontemi kullanilacak: SAM 2.1 agirligi bilgisayarda varsa "sam", yoksa "dino"."""
    if prefer in ("sam", "dino"):
        return prefer
    from . import sam

    return "sam" if sam.available() else "dino"


def _apply_twins(out: list, twin: dict[int, int]) -> None:
    for i, j in twin.items():
        if out[j] is not None:
            out[j].method = "ortak"
            out[i] = SegItem(mask=out[j].mask, area_frac=out[j].area_frac, fill=out[j].fill, confidence=out[j].confidence,
                             bbox=out[j].bbox, method="ortak", polygons=out[j].polygons)


def _segment_sam(rgb: np.ndarray, boxes: list, idx: list[int], keep_small: list[bool] | None, sam_model: str | None) -> dict[int, SegItem]:
    """SAM 2.1 ile her kutunun maskesi. Birden cok maskenin sahiplendigi piksel tek bir ogeye verilir."""
    from . import sam

    H, W = rgb.shape[:2]
    bx = [list(map(float, boxes[i])) for i in idx]
    masks, logits, scores = sam.masks_from_boxes(rgb, bx, sam_model or sam.SAM_ID)
    n = len(idx)
    if n > 1:
        claim = np.stack(masks)
        if (claim.sum(0) > 1).any():
            # Cakisan pikselde kucuk maske onceliklidir (ustte duran / daha ozgul nesne: yemegin ustundeki garnitur);
            # boyutlar yakinsa modelin daha emin oldugu (logit'i yuksek) maske kazanir.
            areas = np.array([max(1, int(m.sum())) for m in masks], np.float32)
            pri = np.stack(logits) - 2.0 * np.log(areas / areas.min())[:, None, None]
            pri[~claim] = -np.inf
            win = pri.argmax(0)
            masks = [claim[a] & (win == a) for a in range(n)]
    yy, xx = np.meshgrid((np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W, indexing="ij")
    clean = [_clean(masks[a], bool(keep_small[i]) if keep_small else False) for a, i in enumerate(idx)]
    taken = np.zeros((H, W), bool)                    # temizlik (delik kapama) komsu maskeye birkac piksel tasirabilir:
    for a in sorted(range(n), key=lambda a: int(clean[a].sum())):   # kucukten buyuge, her piksel tek ogede kalsin
        clean[a] = clean[a] & ~taken
        taken |= clean[a]
    out: dict[int, SegItem] = {}
    for a, i in enumerate(idx):
        m = clean[a]
        b = bx[a]
        box_px = max(1.0, (b[2] - b[0]) * (b[3] - b[1]) * H * W)
        fill = float(m.sum()) / box_px
        method = "sam"
        if fill < 0.06:
            m = _ellipse_weight(yy, xx, b) <= 0.9
            fill = float(m.sum()) / box_px
            method = "kutu"
        ys, xs = np.where(m)
        bbox = [round(xs.min() / W, 4), round(ys.min() / H, 4), round((xs.max() + 1) / W, 4), round((ys.max() + 1) / H, 4)] if len(xs) else None
        out[i] = SegItem(mask=m, area_frac=float(m.mean()), fill=round(fill, 3), confidence=round(min(1.0, max(0.0, scores[a])), 3),
                         bbox=bbox, method=method, polygons=mask_polygons(m))
    return out


def segment_boxes(rgb: np.ndarray, boxes: list[list[float] | None], *, feats: np.ndarray | None = None,
                  keep_small: list[bool] | None = None, refine: bool = True, backend: str = "dino",
                  sam_model: str | None = None) -> tuple[list[SegItem | None], dict]:
    """Her kutu icin bir maske. boxes: [x1, y1, x2, y2] 0-1 (None olabilir). Donen ikinci deger: hata ayiklama bilgisi.

    backend: "dino" (egitimsiz, DINOv2 oznitelikleri; asagidaki yontem) ya da "sam" (SAM 2.1). Hangisinin kullanilacagini
    cagiran belirler (bkz. pick_backend).
    """
    import cv2

    H, W = rgb.shape[:2]
    idx = [i for i, b in enumerate(boxes) if b and b[2] - b[0] > 0.01 and b[3] - b[1] > 0.01]
    out: list[SegItem | None] = [None] * len(boxes)
    if not idx:
        return out, {"n": 0}
    # Kutulari neredeyse ayni olan ogeler (ic ice karisik yemekler: karniyarik + ustundeki domates) tohumla ayrilamaz:
    # ilki maskelenir, digerleri ayni maskeyi "ortak" olarak alir (alan hesabinda kullanilmaz).
    twin: dict[int, int] = {}
    keep = []
    for i in idx:
        for j in keep:
            if box_iou(boxes[i], boxes[j]) >= SAME_BOX_IOU:
                twin[i] = j
                break
        else:
            keep.append(i)
    idx = keep
    if backend == "sam":
        for i, s in _segment_sam(rgb, boxes, idx, keep_small, sam_model).items():
            out[i] = s
        _apply_twins(out, twin)
        return out, {"n": len(idx), "backend": "sam"}
    F = dense_features(rgb) if feats is None else feats
    h, w, D = F.shape
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    n = len(idx)
    bx = [list(map(float, boxes[i])) for i in idx]
    pad = []
    for b in bx:
        px, py = max(BOX_PAD_MIN, BOX_PAD_REL * (b[2] - b[0])), max(BOX_PAD_MIN, BOX_PAD_REL * (b[3] - b[1]))
        pad.append([max(0.0, b[0] - px), max(0.0, b[1] - py), min(1.0, b[2] + px), min(1.0, b[3] + py)])
    inbox = np.stack([(xx >= p[0]) & (xx <= p[2]) & (yy >= p[1]) & (yy <= p[3]) for p in pad])          # (n, h, w)
    dist = np.stack([_ellipse_weight(yy, xx, b) for b in bx])                                           # (n, h, w)
    area = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in bx])
    outside = ~inbox.any(0)

    # --- tohumlar
    core = dist <= CORE_SCALE
    for a in range(n):                                # ic ice kutular: kucuk kutunun cekirdegi buyuk kutunun tohumundan cikar
        for b in range(n):
            if a != b and area[b] < area[a]:
                core[a] &= ~(dist[b] <= 0.8)
        if core[a].sum() < 4:                         # cok kucuk kutu: en yakin yamalar
            flat = np.argsort(dist[a].ravel())[:4]
            core[a] = False
            core[a].ravel()[flat] = True
    seed = np.full((h, w), -1, np.int64)              # 0 = arka plan, 1..n = yemekler
    bg_weak = False
    if outside.mean() >= MIN_OUTSIDE:
        seed[outside] = 0
    else:
        # Yakin cekim: kutular goruntuyu kapliyor. Arka plan tohumu olarak kutu koselerini dene (yuvarlak tabagin koseleri),
        # ama koseler cekirdege benziyorsa (yemek kadraji dolduruyor) arka plan yok sayilir.
        bg_weak = True
        corner = (dist > 1.18).all(0) | outside
        if corner.sum() >= 6:
            cm = F[corner].mean(0)
            cm /= np.linalg.norm(cm) + 1e-6
            core_all = core.any(0)
            km = F[core_all].mean(0)
            km /= np.linalg.norm(km) + 1e-6
            if float(cm @ km) < 0.55:
                seed[corner] = 0
    for a in range(n):
        seed[core[a] & (seed != 0)] = a + 1
    has_bg = bool((seed == 0).any())

    Ff = F.reshape(-1, D)
    allow = np.concatenate([np.ones((1, h, w), bool), inbox], 0).reshape(n + 1, -1).T                  # (hw, n+1)
    prior = np.concatenate([np.zeros((1, h, w)), np.clip(1.0 - dist, -1.0, 1.0) * 0.6], 0).reshape(n + 1, -1).T
    if not has_bg:
        allow[:, 0] = False
        allow[~allow.any(1), 0] = True
    P = None
    sflat = seed.ravel().copy()
    for it in range(2):
        m = sflat >= 0
        if has_bg and (sflat[m] == 0).sum() < 3:
            has_bg = False
        Wl, bl = _fit_linear(Ff[m], sflat[m], n + 1)
        z = Ff @ Wl.T + bl + prior
        z[~allow] = -1e9
        P = _softmax(z)
        if it == 0:                                   # emin olunan yamalarla yeniden egit; dis arka plan tohumu sabit kalir
            conf = P.max(1)
            lab = P.argmax(1)
            new = np.where(conf > 0.85, lab, -1)
            new[seed.ravel() == 0] = 0
            for a in range(n):                        # bir yemek tohumsuz kalirsa ilk cekirdegine don
                if (new == a + 1).sum() < 4:
                    new[core[a].ravel()] = a + 1
            sflat = new
    Pm = P.reshape(h, w, n + 1).astype(np.float32)

    # --- piksel duzeyi: buyut, renk kenarina oturt
    s = min(1.0, WORK_SIDE / max(H, W))
    Hs, Ws = max(8, round(H * s)), max(8, round(W * s))
    small = cv2.resize(rgb, (Ws, Hs), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    Pu = cv2.resize(Pm, (Ws, Hs), interpolation=cv2.INTER_CUBIC)
    if Pu.ndim == 2:
        Pu = Pu[..., None]
    Pu = np.clip(Pu, 0, 1)
    r = max(4, round(max(Hs, Ws) / 64))
    Pg = np.clip(_guided_filter_color(small, Pu, r, 2e-3), 0, 1)
    yy2, xx2 = np.meshgrid((np.arange(Hs) + 0.5) / Hs, (np.arange(Ws) + 0.5) / Ws, indexing="ij")
    for a in range(n):                                # kutunun disina tasma yok
        p = pad[a]
        Pg[..., a + 1] *= ((xx2 >= p[0]) & (xx2 <= p[2]) & (yy2 >= p[1]) & (yy2 <= p[3]))
    lab = Pg.argmax(-1)
    lab[Pg.max(-1) < 0.2] = 0
    small_u8 = (small * 255).astype(np.uint8)
    band = max(3, round(max(Hs, Ws) / 64))            # yaklasik bir yama genisligi
    for a, i in enumerate(idx):
        ks = bool(keep_small[i]) if keep_small else False
        m = _clean(lab == a + 1, ks)
        if refine and m.any():
            m = _clean(_refine_edge(small_u8, m, (lab > 0) & (lab != a + 1), band), ks)
        if m.any():                                   # kenar pürüzünü al (alan korunur): hafif bulaniklastir, yeniden esikle
            sm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.5, max(Hs, Ws) / 260.0)) > 0.5
            if sm.sum() > 0.6 * m.sum():
                m = sm
        b = bx[a]
        box_px = max(1.0, (b[2] - b[0]) * (b[3] - b[1]) * Hs * Ws)
        fill = float(m.sum()) / box_px
        method = "dino"
        if fill < 0.06:                               # maske cikmadi: kutunun ic elipsine dus
            m = (_ellipse_weight(yy2, xx2, b) <= 0.9)
            fill = float(m.sum()) / box_px
            method = "kutu"
        conf = float(Pg[..., a + 1][m].mean()) if m.any() else 0.0
        full = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        ys, xs = np.where(full)
        bbox = [round(xs.min() / W, 4), round(ys.min() / H, 4), round((xs.max() + 1) / W, 4), round((ys.max() + 1) / H, 4)] if len(xs) else None
        out[i] = SegItem(mask=full, area_frac=float(full.mean()), fill=round(fill, 3), confidence=round(conf, 3), bbox=bbox,
                         method=method, polygons=mask_polygons(m))
    _apply_twins(out, twin)
    return out, {"n": n, "backend": "dino", "grid": [h, w], "bg_seed": "dis" if not bg_weak else ("kose" if has_bg else "yok"),
                 "outside_frac": round(float(outside.mean()), 3)}
