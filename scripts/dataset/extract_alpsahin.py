"""alpsahin/Turkish-Food-Dataset-Combined parquet dosyalarindaki ham gorselleri ve kutu (bbox) etiketlerini dosyaya cikarir.

Bellek dostu: parquet kucuk partiler halinde okunur. Tekrar calistirilabilir (var olan dosya atlanir).
Cikti: data/raw/images/alpsahin__Turkish-Food-Dataset-Combined/extracted/<sinif>/<dosya>  +  extracted/bboxes.jsonl
Kullanim: python -I scripts/dataset/extract_alpsahin.py
"""
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "images" / "alpsahin__Turkish-Food-Dataset-Combined"
OUT = SRC / "extracted"
SAFE = re.compile(r"[^A-Za-z0-9._-]+")

JPEG_MAGIC = bytes([0xFF, 0xD8, 0xFF])
PNG_MAGIC = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])


def ext_of(b: bytes) -> str:
    if b[:3] == JPEG_MAGIC:
        return ".jpg"
    if b[:8] == PNG_MAGIC:
        return ".png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta_path = OUT / "bboxes.jsonl"
    done = set()
    if meta_path.exists():
        with open(meta_path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass
    n_new = n_skip = n_bad = 0
    with open(meta_path, "a", encoding="utf-8") as meta:
        for p in sorted((SRC / "data").glob("*.parquet")):
            pf = pq.ParquetFile(p)
            for batch in pf.iter_batches(batch_size=64, columns=["raw-img", "class", "bbox"]):
                for img, cls, bbox in zip(batch.column("raw-img").to_pylist(), batch.column("class").to_pylist(),
                                          batch.column("bbox").to_pylist()):
                    try:
                        b = img["bytes"]
                        info = json.loads(bbox) if bbox else {}
                        key = info.get("key") or img.get("path") or ""
                        stem = SAFE.sub("_", Path(key).stem)[:120] or f"img_{n_new + n_skip}"
                        cdir = SAFE.sub("_", str(cls))[:80] or "bilinmeyen"
                        rel = f"{cdir}/{stem}{ext_of(b)}"
                        if rel in done:
                            n_skip += 1
                            continue
                        dest = OUT / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(b)
                        meta.write(json.dumps({"file": rel, "class": cls, "width": info.get("width"), "height": info.get("height"),
                                               "boxes": info.get("boxes", [])}, ensure_ascii=False) + "\n")
                        done.add(rel)
                        n_new += 1
                    except Exception as e:  # tek bozuk satir isi durdurmasin
                        n_bad += 1
                        if n_bad <= 5:
                            print("bozuk satir:", type(e).__name__, str(e)[:120], flush=True)
            print(f"{p.name}: toplam yeni={n_new} atlanan={n_skip} bozuk={n_bad}", flush=True)
    print(f"BITTI yeni={n_new} atlanan={n_skip} bozuk={n_bad} toplam={len(done)}")


if __name__ == "__main__":
    main()
