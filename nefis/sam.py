"""SAM 2.1 ile kutudan maske (hazir segmentasyon modeli; nefis/segment.py'nin ikinci arka ucu).

Agirlik: facebook/sam2.1-hiera-* (Apache-2.0), Hugging Face onbelleginden safetensors olarak yuklenir; indirme burada yapilmaz.
Model her kutu icin o kutunun icindeki "nesneyi" maskeler. Yemeklerin sinifini bilmez; kutular Grok'tan (ya da ileride kendi
tespit modelimizden) gelir.
"""
from __future__ import annotations

import threading

import numpy as np

# Kucuk model yeterli: elle cizilmis 538 maskede kucuk ve orta boy ayni sonucu verdi (ortalama IoU 0,934 ve 0,936).
SAM_ID = "facebook/sam2.1-hiera-small"
_sam: dict = {}
_lock = threading.Lock()


def available(model_id: str = SAM_ID) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache(model_id, "model.safetensors"), str)
    except Exception:
        return False


def _load(model_id: str):
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Sam2Model, Sam2Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Sam2Model.from_pretrained(model_id, local_files_only=True).to(dev).eval()
    proc = Sam2Processor.from_pretrained(model_id, local_files_only=True)
    _sam[model_id] = (model, proc, dev)
    return _sam[model_id]


def masks_from_boxes(rgb: np.ndarray, boxes: list[list[float]], model_id: str = SAM_ID) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """boxes: [x1, y1, x2, y2] 0-1. Donus: (ikili maskeler, logit haritalari, modelin kendi IoU tahminleri), goruntu boyutunda."""
    import torch

    if not boxes:
        return [], [], []
    H, W = rgb.shape[:2]
    px = [[b[0] * W, b[1] * H, b[2] * W, b[3] * H] for b in boxes]
    with _lock:
        model, proc, dev = _sam.get(model_id) or _load(model_id)
        inputs = proc(images=rgb, input_boxes=[px], return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**inputs, multimask_output=False)
        logits = proc.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"], binarize=False)[0]   # (n, 1, H, W)
        scores = out.iou_scores.float().cpu().reshape(len(boxes), -1)[:, 0].tolist()
    lg = [logits[i, 0].numpy() for i in range(len(boxes))]
    return [x > 0 for x in lg], lg, [float(s) for s in scores]
