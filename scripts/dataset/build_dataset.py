"""Egitim veri seti v1: kopyalari ayikla, etiketleri birlestir, celiskileri ve gurultuyu disla, train/val/test bol.

Girdi : data/dataset/v1/_hashes.csv (hash_images.py), alpsahin .../extracted/bboxes.jsonl
Cikti : data/dataset/v1/images.csv     egitimde kullanilacak tekil gorseller (sinif, bolum, kutu etiketi...)
        data/dataset/v1/excluded.csv   dislananlar ve sebebi
        data/dataset/v1/classes.csv    sinif basina sayilar
        data/dataset/v1/stats.json     ozet
Kurallar:
  - Ayni gorsel = ayni md5 YA DA (pHash farki <= 6 bit VE dHash farki <= 10 bit). Kopyalar tek kayda iner,
    hepsi ayni bolume (train/val/test) duser: sizinti olmaz.
  - Ayni gorsel iki farkli sinifta ise: biri digerinin ust sinifiysa ozel olan kazanir, degilse gorsel dislanir.
  - Veri seti yazarlarinin elle temizledigi alt setlerde ("Selected_*") elenmis gorseller dislanir.
Kullanim: python -I scripts/dataset/build_dataset.py
"""
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nefis.dishes import DISHES, class_key  # noqa: E402

V1 = ROOT / "data" / "dataset" / "v1"
IMG = ROOT / "data" / "raw" / "images"
SEED = 20261130
MIN_SIDE = 96
MIN_CLASS_IMAGES = 100
SOURCE_PRIORITY = ["turkishdine", "tcn_tf102", "alpsahin", "dietapp", "tcn_food24", "tcn_food15", "tcn_food4",
                   "tcn_food24_clean", "tcn_food15_clean", "tcn_food4_clean", "tcn_tf24_from102_clean",
                   "tcn_food15_train", "tcn_food15_test"]
# (ham kaynak, temizlenmis kopya)
CLEAN_PAIRS = [("tcn_food24", "tcn_food24_clean"), ("tcn_food15", "tcn_food15_clean"), ("tcn_food4", "tcn_food4_clean"),
               ("tcn_tf102", "tcn_tf24_from102_clean")]


class UF:
    def __init__(self, n: int):
        self.p = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.p[rb] = ra
            else:
                self.p[ra] = rb


def popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)


def near_pairs(ph: np.ndarray, dh: np.ndarray, max_p: int = 6, max_d: int = 10):
    """pHash farki <= max_p ve dHash farki <= max_d olan (i, j) ciftleri. 8 bantli kova yontemi (fark <= 7 icin tam)."""
    n = len(ph)
    seen = set()
    for band in range(8):
        vals = ((ph >> np.uint64(band * 8)) & np.uint64(0xFF)).astype(np.int64)
        order = np.argsort(vals, kind="stable")
        bounds = np.flatnonzero(np.diff(vals[order])) + 1
        for grp in np.split(order, bounds):
            m = len(grp)
            if m < 2:
                continue
            for s in range(0, m, 2000):                      # buyuk kovalari parcala (bellek)
                a = grp[s:s + 2000]
                d = popcount64(ph[a][:, None] ^ ph[grp][None, :])
                ii, jj = np.nonzero(d <= max_p)
                if len(ii) == 0:
                    continue
                ai, gj = a[ii], grp[jj]
                keep = ai < gj
                ai, gj = ai[keep], gj[keep]
                if len(ai) == 0:
                    continue
                ok = popcount64(dh[ai] ^ dh[gj]) <= max_d
                for x, y in zip(ai[ok].tolist(), gj[ok].tolist()):
                    seen.add((x, y))
    return seen


def main() -> None:
    h = pd.read_csv(V1 / "_hashes.csv", keep_default_na=False, dtype={"dhash": str, "phash": str, "md5": str})
    h = h[h.ok == 1].reset_index(drop=True)
    h["key"] = h["class_raw"].map(class_key)
    unknown = sorted(set(h.key) - set(DISHES))
    if unknown:
        print("UYARI sozlukte olmayan siniflar:", unknown)
    n_files = len(h)

    # ---- temizlik bilgisi: yazarlarin elle sectigi (temiz) dosyalar
    md5_by_source = {s: set(d.md5) for s, d in h.groupby("source")}
    keys_by_source = {s: set(d.key) for s, d in h.groupby("source")}
    verified_md5: set[str] = set()
    rejected_md5: set[str] = set()
    for raw_src, clean_src in CLEAN_PAIRS:
        if raw_src not in md5_by_source or clean_src not in md5_by_source:
            continue
        clean = md5_by_source[clean_src]
        cleaned_classes = keys_by_source[clean_src]
        d = h[h.source == raw_src]
        verified_md5 |= clean
        rejected_md5 |= set(d[d.key.isin(cleaned_classes) & ~d.md5.isin(clean)].md5)
    rejected_md5 -= verified_md5

    # ---- tekil dosyalar (md5) uzerinde yakin-kopya gruplama
    u = h.drop_duplicates("md5").reset_index(drop=True)
    idx_of_md5 = {m: i for i, m in enumerate(u.md5)}
    ph = np.array([int(x, 16) for x in u.phash], dtype=np.uint64)
    dh = np.array([int(x, 16) for x in u.dhash], dtype=np.uint64)
    degenerate = (popcount64(ph) <= 2) | (popcount64(ph) >= 62) | (popcount64(dh) <= 1)
    uf = UF(len(u))
    cand = np.flatnonzero(~degenerate)
    pairs = near_pairs(ph[cand], dh[cand])
    for a, b in pairs:
        uf.union(int(cand[a]), int(cand[b]))
    comp_of_u = np.array([uf.find(i) for i in range(len(u))])
    h["comp"] = h.md5.map(lambda m: comp_of_u[idx_of_md5[m]])
    print(f"dosya: {n_files:,} | tekil md5: {len(u):,} | yakin-kopya cifti: {len(pairs):,} | tekil gorsel (grup): {h.comp.nunique():,}")

    # ---- kutu etiketleri (alpsahin, 256x256 piksel koordinat)
    bbox_by_path: dict[str, list] = {}
    bpath = IMG / "alpsahin__Turkish-Food-Dataset-Combined" / "extracted" / "bboxes.jsonl"
    if bpath.exists():
        with open(bpath, encoding="utf-8") as fh:
            for line in fh:
                o = json.loads(line)
                W, H = float(o.get("width") or 256), float(o.get("height") or 256)
                boxes = []
                for b in o.get("boxes", []):
                    x1, y1 = max(0.0, b["x"] / W), max(0.0, b["y"] / H)
                    x2, y2 = min(1.0, (b["x"] + b["width"]) / W), min(1.0, (b["y"] + b["height"]) / H)
                    if x2 - x1 > 0.02 and y2 - y1 > 0.02:
                        boxes.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
                if boxes:
                    bbox_by_path["alpsahin__Turkish-Food-Dataset-Combined/extracted/" + o["file"]] = boxes

    # ---- grup basina karar
    prio = {s: i for i, s in enumerate(SOURCE_PRIORITY)}
    h["area"] = h.width.astype(np.int64) * h.height.astype(np.int64)
    h["prio"] = h.source.map(lambda s: prio.get(s, 99))
    rows, excluded = [], []
    conflict_examples = collections.Counter()
    for comp, g in h.groupby("comp", sort=False):
        keys = set(g.key)
        reason = None
        if len(keys) > 1:
            specific = {k for k in keys if not any((DISHES.get(o) and DISHES[o].ust == k) for o in keys if o != k)}
            specific = {k for k in specific if not (DISHES.get(k) and DISHES[k].genel and len(specific) > 1)}
            if len(specific) == 1:
                keys = specific
            else:
                reason = "etiket_celiskisi"
                conflict_examples[" | ".join(sorted(keys))] += 1
        key = next(iter(keys)) if len(keys) == 1 else " | ".join(sorted(keys))
        md5s = set(g.md5)
        verified = bool(md5s & verified_md5)
        rejected = bool(md5s & rejected_md5) and not verified
        best = g.sort_values(["area", "prio"], ascending=[False, True]).iloc[0]
        if reason is None and rejected:
            reason = "yazar_temizliginde_elenmis"
        if reason is None and min(best.width, best.height) < MIN_SIDE:
            reason = "cok_kucuk"
        if reason is None and key not in DISHES:
            reason = "sozlukte_yok"
        boxes = None
        for pth in g.path:
            if pth in bbox_by_path:
                boxes = bbox_by_path[pth]
                break
        rec = {"image_id": hashlib.md5(best.md5.encode()).hexdigest()[:16], "path": best.path, "class_key": key,
               "width": int(best.width), "height": int(best.height), "n_copies": len(g), "n_unique_files": len(md5s),
               "sources": ";".join(sorted(set(g.source), key=lambda s: prio.get(s, 99))),
               "verified": "temiz" if verified else ("elenmis" if rejected else "bilinmiyor"),
               "boxes": json.dumps(boxes) if boxes else ""}
        if reason:
            excluded.append({**rec, "reason": reason})
        else:
            rows.append(rec)
    df = pd.DataFrame(rows)

    # ---- az gorselli siniflari disla
    counts = df.class_key.value_counts()
    small = set(counts[counts < MIN_CLASS_IMAGES].index)
    if small:
        for r in df[df.class_key.isin(small)].to_dict("records"):
            excluded.append({**r, "reason": "sinif_cok_kucuk"})
        df = df[~df.class_key.isin(small)].reset_index(drop=True)

    # ---- bolme: sinif icinde sabit tohumla karistir, %80 / %10 / %10
    rng = np.random.default_rng(SEED)
    df = df.sort_values(["class_key", "image_id"]).reset_index(drop=True)
    split = np.empty(len(df), dtype=object)
    for key, idx in df.groupby("class_key").indices.items():
        idx = np.array(idx)
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, round(n * 0.10))
        n_val = max(1, round(n * 0.10))
        split[idx[:n_test]] = "test"
        split[idx[n_test:n_test + n_val]] = "val"
        split[idx[n_test + n_val:]] = "train"
    df["split"] = split
    df["class_name"] = df.class_key.map(lambda k: DISHES[k].ad)
    df["class_type"] = df.class_key.map(lambda k: DISHES[k].tip)
    df = df[["image_id", "path", "class_key", "class_name", "class_type", "split", "width", "height", "n_copies",
             "n_unique_files", "sources", "verified", "boxes"]]
    df.to_csv(V1 / "images.csv", index=False, encoding="utf-8-sig")
    ex = pd.DataFrame(excluded)
    ex.to_csv(V1 / "excluded.csv", index=False, encoding="utf-8-sig")

    cls = df.groupby(["class_key", "class_name", "class_type"]).agg(
        n=("image_id", "size"), train=("split", lambda s: int((s == "train").sum())), val=("split", lambda s: int((s == "val").sum())),
        test=("split", lambda s: int((s == "test").sum())), with_box=("boxes", lambda s: int((s != "").sum())),
        verified=("verified", lambda s: int((s == "temiz").sum())), med_side=("width", "median")).reset_index().sort_values("n", ascending=False)
    cls["class_index"] = range(len(cls))
    cls = cls.sort_values("class_key").reset_index(drop=True)
    cls["class_index"] = range(len(cls))
    cls.to_csv(V1 / "classes.csv", index=False, encoding="utf-8-sig")

    stats = {
        "files_total": int(n_files), "unique_md5": int(len(u)), "unique_images": int(h.comp.nunique()),
        "kept_images": int(len(df)), "excluded": ex.reason.value_counts().to_dict() if len(ex) else {},
        "classes": int(df.class_key.nunique()), "by_type": df.groupby("class_type").agg(siniflar=("class_key", "nunique"), gorseller=("image_id", "size")).to_dict("index"),
        "split": df.split.value_counts().to_dict(), "with_box": int((df.boxes != "").sum()),
        "verified": df.verified.value_counts().to_dict(),
        "short_side": {"p10": float(np.percentile(np.minimum(df.width, df.height), 10)), "median": float(np.median(np.minimum(df.width, df.height))),
                       "p90": float(np.percentile(np.minimum(df.width, df.height), 90))},
        "per_class": {"min": int(cls.n.min()), "median": float(cls.n.median()), "max": int(cls.n.max())},
        "small_classes_dropped": sorted(small), "seed": SEED,
    }
    (V1 / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print("\nen sik etiket celiskileri:", conflict_examples.most_common(25))
    print("\nen az gorselli 15 sinif:", cls.sort_values("n").head(15)[["class_key", "n"]].values.tolist())


if __name__ == "__main__":
    main()
