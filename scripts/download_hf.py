"""HuggingFace'ten secili veri seti dosyalarini data/raw/ altina indirir.

Tekrar calistirilabilir: var olan dosyalari atlar (hf_hub_download onbellek + local_dir).
Kullanim:  python -I scripts/download_hf.py [grup ...]     (grup: recipes, images, images_big)
"""
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

# (grup, repo_id, [dosyalar])
TARGETS = [
    ("recipes", "mmkocak/turkish-recipes-175K",
     ["data/train.jsonl", "data/validation.jsonl", "data/test.jsonl", "README.md"]),
    ("recipes", "Ethosoft/Turkish-Recipe-Corpus",
     ["structured/train-00000-of-00001.parquet", "structured/validation-00000-of-00001.parquet",
      "structured/test-00000-of-00001.parquet", "README.md"]),
    ("recipes", "AnIl-c/yemek_tarifleri", ["data/train-00000-of-00001.parquet", "README.md"]),
    ("recipes", "SedatAl/Turkish_Recipe_v3", ["data/train-00000-of-00001.parquet", "README.md"]),
    ("recipes", "Uunan/turkish-cuisine-qa_raw", ["yemek_dataset_v3.json", "README.md"]),
    ("recipes", "104bit/turkish-recipe-dataset", ["recipes_groq_cleaned.json", "README.md"]),
    ("recipes", "mertbozkurt/turkish-recipe", ["datav2.csv", "README.md"]),
    ("recipes", "nypgd/nefis-yemek-tarifleri-dataset", ["data/train-00000-of-00001.parquet", "README.md"]),
    ("images", "yunusserhat/TurkishFoods-25",
     ["data/train-00000-of-00001.parquet", "data/eval-00000-of-00001.parquet",
      "data/test-00000-of-00001.parquet", "README.md"]),
    ("images", "yunusserhat/TurkishFoods-15",
     ["data/train-00000-of-00001.parquet", "data/eval-00000-of-00001.parquet",
      "data/test-00000-of-00001.parquet", "README.md"]),
    ("images_big", "alpsahin/Turkish-Food-Dataset-Combined",
     [f"data/train-{i:05d}-of-00006.parquet" for i in range(6)] + ["README.md"]),
]


def main() -> None:
    groups = set(sys.argv[1:]) or {"recipes", "images"}
    for group, repo, files in TARGETS:
        if group not in groups:
            continue
        sub = "images" if group.startswith("images") else group
        dest = RAW / sub / repo.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            try:
                p = hf_hub_download(repo, f, repo_type="dataset", local_dir=dest)
                print(f"OK  {repo} :: {f} -> {Path(p).stat().st_size / 1e6:.1f} MB", flush=True)
            except Exception as e:  # tek dosya hatasi digerlerini durdurmasin
                print(f"ERR {repo} :: {f} :: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
