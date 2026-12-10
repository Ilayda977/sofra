"""Maske ve kutulari fotografin ustune cizen kucuk yardimcilar (rapor gorselleri icin; arayuz kendi cizimini yapar)."""
from __future__ import annotations

import numpy as np

# Arayuzdeki kategorik sirayla ayni tonlar (mavi, turuncu, yesil, mor, sari, camgobegi, pembe, kahve)
COLORS = [(42, 120, 214), (235, 104, 52), (27, 175, 122), (140, 92, 214), (222, 170, 24), (20, 160, 190), (214, 76, 140), (140, 110, 80)]


def overlay(rgb: np.ndarray, masks: list[np.ndarray | None], boxes: list[list[float] | None] | None = None,
            labels: list[str] | None = None, alpha: float = 0.45, extra_ellipses: list[tuple] | None = None) -> np.ndarray:
    """Maskeleri yari saydam boyar, cevresini cizer; istenirse kutulari (ince) ve etiketleri ekler."""
    import cv2

    out = rgb.copy()
    H, W = rgb.shape[:2]
    t = max(1, round(max(H, W) / 500))
    for i, m in enumerate(masks):
        if m is None or not m.any():
            continue
        c = np.array(COLORS[i % len(COLORS)], np.float32)
        out[m] = (out[m].astype(np.float32) * (1 - alpha) + c * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (255, 255, 255), t + 2, cv2.LINE_AA)
        cv2.drawContours(out, cs, -1, tuple(int(v) for v in c), t, cv2.LINE_AA)
    for i, b in enumerate(boxes or []):
        if not b:
            continue
        c = tuple(int(v) for v in COLORS[i % len(COLORS)])
        p1, p2 = (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H))
        cv2.rectangle(out, p1, p2, (255, 255, 255), t + 1, cv2.LINE_AA)
        cv2.rectangle(out, p1, p2, c, max(1, t - 1), cv2.LINE_AA)
    for g in extra_ellipses or []:                        # kap geometrileri: elips (cv2 RotatedRect) ya da dortgen (4 kose)
        if g.get("kose"):
            pts = np.array(g["kose"], np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, (255, 255, 255), t + 2, cv2.LINE_AA)
            cv2.polylines(out, [pts], True, (70, 70, 70), t, cv2.LINE_AA)
        elif g.get("elips"):
            cx, cy, d1, d2, ang = g["elips"]
            rr = ((float(cx), float(cy)), (float(d1), float(d2)), float(ang))
            cv2.ellipse(out, rr, (255, 255, 255), t + 2, cv2.LINE_AA)
            cv2.ellipse(out, rr, (70, 70, 70), t, cv2.LINE_AA)
    if labels:
        out = draw_labels(out, masks, boxes, labels)
    return out


def _font(size: int):
    from PIL import ImageFont

    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_labels(rgb: np.ndarray, masks, boxes, labels: list[str]) -> np.ndarray:
    """Her ogenin ustune (maskenin agirlik merkezine) numarali, okunur bir etiket koyar. Turkce harfler icin PIL kullanilir."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)
    H, W = rgb.shape[:2]
    f = _font(max(13, round(max(H, W) / 55)))
    for i, text in enumerate(labels):
        if not text:
            continue
        m = masks[i] if i < len(masks) else None
        if m is not None and m.any():
            ys, xs = np.where(m)
            cx, cy = float(xs.mean()), float(ys.mean())
        elif boxes and boxes[i]:
            b = boxes[i]
            cx, cy = (b[0] + b[2]) / 2 * W, (b[1] + b[3]) / 2 * H
        else:
            continue
        l, t, r, btm = d.textbbox((0, 0), text, font=f)
        tw, th = r - l, btm - t
        x = min(max(4, cx - tw / 2), W - tw - 8)
        y = min(max(4, cy - th / 2), H - th - 8)
        c = COLORS[i % len(COLORS)]
        d.rounded_rectangle([x - 5, y - 3, x + tw + 5, y + th + 5], radius=5, fill=(255, 255, 255), outline=c, width=2)
        d.text((x - l, y - t), text, fill=(20, 24, 28), font=f)
    return np.asarray(im)


def grid(images: list[np.ndarray], cols: int = 3, cell: int = 520, pad: int = 8, bg: int = 245) -> np.ndarray:
    """Gorselleri ayni genislige getirip izgaraya dizer."""
    import cv2

    rs = []
    for im in images:
        h, w = im.shape[:2]
        s = cell / max(h, w)
        r = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        c = np.full((cell, cell, 3), bg, np.uint8)
        y0, x0 = (cell - r.shape[0]) // 2, (cell - r.shape[1]) // 2
        c[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        rs.append(c)
    rows = (len(rs) + cols - 1) // cols
    out = np.full((rows * cell + (rows + 1) * pad, cols * cell + (cols + 1) * pad, 3), bg, np.uint8)
    for k, c in enumerate(rs):
        y, x = divmod(k, cols)
        out[pad + y * (cell + pad): pad + y * (cell + pad) + cell, pad + x * (cell + pad): pad + x * (cell + pad) + cell] = c
    return out


def banner(width: int, text: str, height: int = 0) -> np.ndarray:
    """Gorselin ustune konacak, yazili acik renk serit."""
    from PIL import Image, ImageDraw

    size = max(16, round(width / 42))
    height = height or round(size * 2.1)
    im = Image.new("RGB", (width, height), (250, 249, 246))
    d = ImageDraw.Draw(im)
    d.text((round(size * 0.6), round((height - size) / 2) - 2), text, fill=(24, 26, 30), font=_font(size))
    return np.asarray(im)
