"""Ilk siniflandirici (taban cizgisi): dondurulmus SigLIP2 gommeleri uzerinde dogrusal katman.

Girdi : data/dataset/v1/images.csv, data/dataset/v1/features/siglip2_b16_224.npy
Cikti : models/food_cls_v1/head.pt, classes.json, metrics.json, per_class.csv, confusions.csv
Ayrica sifir-atis (hic egitimsiz, sinif adlarinin metin gommesiyle) dogrulugunu da olcer: egitimin ne kazandirdigini gosterir.
Kullanim: python scripts/model/train_linear_probe.py
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from nefis.dishes import DISHES  # noqa: E402

V1 = ROOT / "data" / "dataset" / "v1"
OUT = ROOT / "models" / "food_cls_v1"
MODEL_NAME = "google/siglip2-base-patch16-224"
SEED = 20261130


def topk_acc(logits: torch.Tensor, y: torch.Tensor, k: int) -> float:
    return (logits.topk(k, dim=1).indices == y[:, None]).any(1).float().mean().item()


def main() -> None:
    torch.manual_seed(SEED)
    df = pd.read_csv(V1 / "images.csv", keep_default_na=False)
    X = np.load(V1 / "features" / "siglip2_b16_224.npy").astype(np.float32)
    assert len(X) == len(df), (len(X), len(df))
    classes = sorted(df.class_key.unique())
    cidx = {c: i for i, c in enumerate(classes)}
    y = df.class_key.map(cidx).to_numpy()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xt = torch.from_numpy(X).to(dev)
    Xt = F.normalize(Xt, dim=-1)
    yt = torch.from_numpy(y).to(dev)
    tr = torch.from_numpy((df.split == "train").to_numpy()).to(dev)
    va = torch.from_numpy((df.split == "val").to_numpy()).to(dev)
    te = torch.from_numpy((df.split == "test").to_numpy()).to(dev)
    Xtr, ytr = Xt[tr], yt[tr]
    n_cls, d = len(classes), X.shape[1]

    # ---- sifir-atis: sinif adlarinin metin gommesi
    zs = {}
    try:
        from transformers import AutoModel, AutoProcessor
        model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True).to(dev).eval()
        proc = AutoProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
        names = [DISHES[c].ad.split(" (")[0] for c in classes]
        with torch.no_grad():
            tok = proc(text=[f"{n} fotoğrafı" for n in names], padding="max_length", max_length=64, return_tensors="pt").to(dev)
            T = F.normalize(model.get_text_features(**tok).float(), dim=-1)
            lz = Xt[te] @ T.T
            zs = {"top1": round(topk_acc(lz, yt[te], 1) * 100, 2), "top5": round(topk_acc(lz, yt[te], 5) * 100, 2)}
        del model
        torch.cuda.empty_cache()
        print("sifir-atis (egitimsiz) test:", zs, flush=True)
    except Exception as e:
        print("sifir-atis olculemedi:", type(e).__name__, str(e)[:150])

    # ---- dogrusal katman
    head = torch.nn.Linear(d, n_cls).to(dev)
    scale = 30.0                                        # normalize gommeler icin sabit sicaklik
    epochs, bs = 60, 2048
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * (len(Xtr) // bs + 1))
    best, best_state, t0 = 0.0, None, time.time()
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb = Xtr[idx] + 0.02 * torch.randn_like(Xtr[idx])          # hafif gurultu: duzenlilestirme
            loss = F.cross_entropy(head(F.normalize(xb, dim=-1)) * scale, ytr[idx], label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            acc = topk_acc(head(Xt[va]) * scale, yt[va], 1)
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in head.state_dict().items()}
        if ep % 10 == 9:
            print(f"  epoch {ep + 1:>2}  kayip {loss.item():.3f}  val top-1 %{acc * 100:.2f}", flush=True)
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        lt = head(Xt[te]) * scale
        lv = head(Xt[va]) * scale
        prob = lt.softmax(1)
        pred = lt.argmax(1)
    yte = yt[te]
    types = np.array([DISHES[c].tip for c in classes])
    ty = types[yte.cpu().numpy()]
    correct = (pred == yte).cpu().numpy()
    metrics = {
        "model": "SigLIP2 ViT-B/16 224 (dondurulmus) + dogrusal katman", "classes": n_cls, "train": int(tr.sum()), "val": int(va.sum()),
        "test": int(te.sum()), "epochs": epochs, "seconds": round(time.time() - t0, 1),
        "val_top1": round(topk_acc(lv, yt[va], 1) * 100, 2), "test_top1": round(float(correct.mean()) * 100, 2),
        "test_top3": round(topk_acc(lt, yte, 3) * 100, 2), "test_top5": round(topk_acc(lt, yte, 5) * 100, 2),
        "zero_shot": zs, "test_top1_by_type": {t: round(float(correct[ty == t].mean()) * 100, 2) for t in sorted(set(ty))},
        "mean_confidence": round(prob.max(1).values.mean().item(), 3),
    }
    # sinif basina
    yn, pn = yte.cpu().numpy(), pred.cpu().numpy()
    rows = []
    for i, c in enumerate(classes):
        msk = yn == i
        pm = pn == i
        tp = int((msk & pm).sum())
        rows.append({"class_key": c, "ad": DISHES[c].ad, "tip": DISHES[c].tip, "n_test": int(msk.sum()),
                     "recall": round(tp / max(msk.sum(), 1) * 100, 1), "precision": round(tp / max(pm.sum(), 1) * 100, 1)})
    per = pd.DataFrame(rows).sort_values("recall")
    conf = pd.crosstab(pd.Series(yn, name="gercek"), pd.Series(pn, name="tahmin"))
    pairs = []
    for a in conf.index:
        for b in conf.columns:
            if a != b and conf.loc[a, b] >= 3:
                pairs.append({"gercek": classes[a], "tahmin": classes[b], "adet": int(conf.loc[a, b]),
                              "gercek_orani": round(conf.loc[a, b] / max((yn == a).sum(), 1) * 100, 1)})
    pairs = pd.DataFrame(pairs).sort_values("adet", ascending=False)
    metrics["worst_classes"] = per.head(12)[["class_key", "recall", "n_test"]].to_dict("records")
    metrics["top_confusions"] = pairs.head(15).to_dict("records")

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "scale": scale, "classes": classes,
                "backbone": MODEL_NAME, "dim": d}, OUT / "head.pt")
    (OUT / "classes.json").write_text(json.dumps([{"index": i, "key": c, "ad": DISHES[c].ad, "tip": DISHES[c].tip} for i, c in enumerate(classes)],
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    per.to_csv(OUT / "per_class.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(OUT / "confusions.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("worst_classes", "top_confusions")}, ensure_ascii=False))
    print("en zayif siniflar:", [(r["class_key"], r["recall"]) for r in metrics["worst_classes"]])
    print("en sik karisanlar:", [(r["gercek"], "->", r["tahmin"], r["adet"]) for r in metrics["top_confusions"]])


if __name__ == "__main__":
    main()
