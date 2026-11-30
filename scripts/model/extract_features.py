"""Veri seti v1 gorsellerinin SigLIP2 (ViT-B/16, 224) gomme vektorlerini cikarir.

Model bilgisayardaki HuggingFace onbelleginden cevrimdisi yuklenir (indirme yok).
Cikti : data/dataset/v1/features/siglip2_b16_224.npy  (N x 768, float16, images.csv sirasiyla)
        data/dataset/v1/features/siglip2_b16_224.ids.txt
Kullanim: python scripts/model/extract_features.py [--workers 4] [--batch 256]
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data" / "raw" / "images"
V1 = ROOT / "data" / "dataset" / "v1"
MODEL_NAME = "google/siglip2-base-patch16-224"
SIZE = 224


def load_image(path: Path) -> torch.Tensor:
    """SigLIP on islemesi: 224x224'e (en-boy oranini korumadan) bilinear kucult, [-1, 1] araligina getir."""
    try:
        im = Image.open(path)
        im.draft("RGB", (SIZE * 2, SIZE * 2))
        im = im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    except Exception:
        a = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    return torch.from_numpy(a).permute(2, 0, 1)


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(IMG / self.paths[i])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    from transformers import AutoModel

    df = pd.read_csv(V1 / "images.csv", keep_default_na=False)
    out_dir = V1 / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True, dtype=torch.float16).cuda().eval()
    dl = DataLoader(Images(df.path.tolist()), batch_size=a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    feats = np.zeros((len(df), model.config.vision_config.hidden_size), dtype=np.float16)
    t0, k = time.time(), 0
    with torch.no_grad():
        for x in dl:
            f = model.get_image_features(pixel_values=x.cuda(non_blocking=True).half())
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            feats[k:k + len(f)] = f.cpu().numpy().astype(np.float16)
            k += len(f)
            if (k // a.batch) % 40 == 0:
                print(f"  {k}/{len(df)}  {k / (time.time() - t0):.0f} gorsel/sn", flush=True)
    np.save(out_dir / "siglip2_b16_224.npy", feats)
    (out_dir / "siglip2_b16_224.ids.txt").write_text("\n".join(df.image_id), encoding="utf-8")
    print(f"BITTI {k} gorsel, {time.time() - t0:.0f} sn -> {out_dir / 'siglip2_b16_224.npy'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
