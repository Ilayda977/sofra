"""Adim 3: kanonik malzeme tablosu = besin degeri (100 g) + ev olculerinin gram karsiligi.

Her kanonik malzeme icin Grok'tan istenir: 100 g besin degerleri, su bardagi / yemek kasigi / adet / paket... gramlari,
miktar yazilmadiginda tipik kullanim, ve TurKomp listesinden en uygun kayit.
Sonra besin degeri capraz dogrulanir: TurKomp (resmi) > model tahmini; uyusmazliklar isaretlenir.

Girdi : data/processed/calories/canonical.csv, data/processed/nutrition/turkomp_foods.csv, ingredients_tr_en.csv
Cikti : data/processed/calories/ingredient_table.csv
Kullanim: python -I scripts/calories/03_ingredient_table.py [--min-count 8] [--limit N] [--model grok-4.7] [--tag ad]
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from nefis.grok import MODEL_SMART, chat_json, usage_summary  # noqa: E402
from nefis.textnorm import fold  # noqa: E402

P = ROOT / "data" / "processed"
OUT = P / "calories"
BATCH = 30
UNIT_FIELDS = ["g_su_bardagi", "g_yemek_kasigi", "g_adet", "g_paket", "g_demet", "g_dis", "g_dilim", "g_dal", "g_yaprak",
               "g_bas", "g_avuc", "g_tutam", "g_kase", "g_kutu", "g_sise", "g_parca"]
NUM_FIELDS = ["kcal", "protein", "yag", "karb", "lif"] + UNIT_FIELDS + ["varsayilan_g", "su_cekme"]

SYSTEM_HEAD = """Türk mutfağı için bir besin değeri ve ölçü çevirme tablosu hazırlıyorsun. Sana tariflerde geçen KANONİK malzeme adları
verilecek. Her biri için aşağıdaki alanları doldur. Değerler gerçekçi, yayımlanmış gıda kompozisyon tablolarıyla (TürKomp, USDA)
tutarlı olmalı; emin olmadığında en yaygın ticari/ev tipi ürünü esas al.

BESİN DEĞERİ (100 g yenebilir kısım için; malzeme adındaki halde: "nohut" = KURU nohut, "haşlanmış nohut" = pişmiş,
"pirinç" = çiğ pirinç, "makarna" = kuru makarna, "kıyma"/"tavuk göğsü" = çiğ et):
  kcal, protein, yag, karb (toplam karbonhidrat), lif  -> gram (kcal hariç)

ÖLÇÜLER (gram). Türk ev ölçüleri esas alınır:
  g_su_bardagi   : 200 ml'lik su bardağı, normal dolu (un ~110, toz şeker ~170, pirinç ~180, sıvı yağ ~180, süt/su ~200)
  g_yemek_kasigi : yemek (çorba) kaşığı, normal dolu / hafif tepeli (un ~10, toz şeker ~15, sıvı yağ ~10, tereyağı ~15, salça ~25)
  g_adet         : ORTA BOY 1 adedin yenebilir kısmı (yumurta ~50, soğan ~110, domates ~130, patates ~170, limon ~60)
  g_paket        : Türkiye'de tarifte kastedilen 1 paket (kabartma tozu 10, vanilya 5, yaş maya 42, kuru/instant maya 10,
                   margarin 250, tereyağı 250, krema 200, krem şanti tozu 75, puding 130, yufka 1 paket ~500, makarna 500)
  g_demet        : 1 demetin yenebilir kısmı (maydanoz ~50, dereotu ~40, taze soğan ~120, ıspanak bağ ~500)
  g_dis          : 1 diş (sarımsak ~4)
  g_dilim        : 1 dilim (ekmek ~25, kaşar ~20, limon ~8, sucuk ~5)
  g_dal          : 1 dal / sap (taze soğan ~15, maydanoz ~1.5, kereviz sapı ~40)
  g_yaprak       : 1 yaprak (defne ~0.2, marul ~10, yufka yaprağı ~170, asma yaprağı ~3)
  g_bas          : 1 baş (sarımsak ~40, marul ~350, soğan ~110)
  g_avuc         : 1 avuç (ceviz ~25, kuru üzüm ~30, pirinç ~40, maydanoz ~10)
  g_tutam        : 1 tutam / çimdik (tuz ~1, baharat ~0.5, maydanoz ~5)
  g_kase         : 1 kase (~250 ml; yoğurt ~250, çorba ~250)
  g_kutu         : 1 kutu / konserve (krema 200, konserve mısır süzülmüş ~220, ton balığı süzülmüş ~120, yoğurt 1 kutu ~500?) en yaygın boyu ver
  g_sise         : 1 şişe (maden suyu 200, soda 200)
  g_parca        : 1 parça (zencefil ~10, tavuk parçası ~120)
  Bir ölçü o malzeme için anlamsızsa 0 yaz (ör. "un" için g_adet = 0, "yumurta" için g_su_bardagi = 0 değil ~240 olabilir; sıvı/toz/tane
  her şey bardak ve kaşıkla ölçülebilir, onları doldur).

  varsayilan_g   : tarifte miktar YAZILMAMIŞSA 4-6 kişilik bir tarifte tipik toplam kullanım (tuz ~6, karabiber ~1, pul biber ~2,
                   maydanoz ~15, susam ~10, sıvı yağ ~20, üzerine ceviz ~30, pudra şekeri ~15).
  su_cekme       : KURU nişastalı/baklagil malzemeler pişerken kendi ağırlığının kaç katı su çeker (pirinç 1.8, bulgur 1.5,
                   kuru makarna/erişte/şehriye/kuskus 1.3, kuru nohut/fasulye/barbunya/mercimek 1.4, irmik 0, un 0). Diğer her şey 0.
  tur            : "su" (su, maden suyu, soda, buz, sıcak su gibi kalorisiz su), "sivi", "toz_tane", "kati", "macun", "yaprak"
  turkomp        : Aşağıdaki TürKomp listesinden bu malzemeye EN UYGUN kaydın kodu. Çiğ/kuru hali seç (tarifte çiğ kullanılır).
                   Gerçekten aynı gıda değilse ya da hal uyuşmuyorsa (kuru vs pişmiş, taze vs kurutulmuş) boş bırak ("").

Her girdi için bir kayıt döndür, "i" sıra numarasını koru. "birimler" alanı o malzemenin tariflerde hangi ölçülerle geçtiğini gösterir;
özellikle o ölçülerin gramlarına dikkat et.

TÜRKOMP LİSTESİ (kod | ad):
"""

ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "i": {"type": "integer"},
        "tur": {"type": "string", "enum": ["su", "sivi", "toz_tane", "kati", "macun", "yaprak"]},
        **{f: {"type": "number"} for f in NUM_FIELDS},
        "turkomp": {"type": "string"},
    },
    "required": ["i", "tur", *NUM_FIELDS, "turkomp"],
    "additionalProperties": False,
}
SCHEMA = {"type": "object", "properties": {"sonuc": {"type": "array", "items": ITEM_SCHEMA}}, "required": ["sonuc"],
          "additionalProperties": False}


def build_system() -> str:
    tk = pd.read_csv(P / "nutrition" / "turkomp_foods.csv")
    lines = [f"{r.kod} | {r.gida}" for r in tk.sort_values("gida").itertuples()]
    return SYSTEM_HEAD + "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=MODEL_SMART)
    ap.add_argument("--tag", default="malzeme")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="ingredient_table.csv")
    a = ap.parse_args()

    canon = pd.read_csv(OUT / "canonical.csv", keep_default_na=False)
    canon = canon[canon["count"] >= a.min_count].reset_index(drop=True)
    if a.limit:
        canon = canon.head(a.limit)
    system = build_system()
    items = canon.to_dict("records")
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    print(f"kanonik malzeme: {len(items)} | parti: {len(batches)} | model: {a.model}", flush=True)

    def run(batch):
        user = {"girdiler": [{"i": i, "ad": it["canonical"], "birimler": it.get("units", "")} for i, it in enumerate(batch)]}
        try:
            data = chat_json(system, user, SCHEMA, model=a.model, tag=a.tag, timeout=900)
        except Exception as e:
            print("  parti hatasi:", str(e)[:200], flush=True)
            return {}
        res = {}
        for o in data.get("sonuc", []):
            i = o.get("i")
            if isinstance(i, int) and 0 <= i < len(batch):
                res[batch[i]["canonical"]] = o
        return res

    got: dict[str, dict] = {}
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(run, batches):
            got.update(res)
            done += 1
            if done % 5 == 0 or done == len(batches):
                print(f"  {done}/{len(batches)} parti", flush=True)
    missing = [it for it in items if it["canonical"] not in got]
    if missing:
        print(f"eksik {len(missing)} malzeme yeniden deneniyor", flush=True)
        for i in range(0, len(missing), 15):
            got.update(run(missing[i:i + 15]))

    # ---- capraz dogrulama
    tk = pd.read_csv(P / "nutrition" / "turkomp_foods.csv").set_index("kod")
    yk = pd.read_csv(P / "nutrition" / "ingredients_tr_en.csv")
    yk = yk[(yk.olcu_g == 100) & yk.kcal.notna()]
    yk_by = {fold(n): r for n, r in zip(yk.malzeme_tr, yk.to_dict("records"))}

    rows = []
    for it in items:
        o = got.get(it["canonical"])
        if not o:
            continue
        r = {"canonical": it["canonical"], "count": it["count"], "tur": o["tur"],
             "llm_kcal": o["kcal"], "llm_protein": o["protein"], "llm_yag": o["yag"], "llm_karb": o["karb"], "llm_lif": o["lif"]}
        code = (o.get("turkomp") or "").strip()
        t = tk.loc[code] if code in tk.index else None
        y = yk_by.get(fold(it["canonical"]))
        r["tk_kod"] = code if t is not None else ""
        r["tk_ad"] = t["gida"] if t is not None else ""
        r["tk_kcal"] = float(t["kcal_100g"]) if t is not None else None
        r["yk_kcal"] = float(y["kcal"]) if y else None

        def close(x, z, tol=0.25):
            if x is None or z is None:
                return False
            m = max(abs(x), abs(z), 1.0)
            return abs(x - z) / m <= tol or abs(x - z) <= 12

        flags = []
        if t is not None and (close(r["tk_kcal"], o["kcal"]) or close(r["tk_kcal"], r["yk_kcal"])):
            src = "turkomp"
            vals = (float(t["kcal_100g"]), float(t["protein_g"]), float(t["yag_g"]), float(t["karbonhidrat_g"]),
                    float(t["lif_g"]) if pd.notna(t["lif_g"]) else o["lif"])
        else:
            src = "model+yemekcom" if close(r["yk_kcal"], o["kcal"]) else "model"
            vals = (o["kcal"], o["protein"], o["yag"], o["karb"], o["lif"])
            if t is not None:
                flags.append("turkomp_uyusmuyor")
        if r["yk_kcal"] is not None and not close(r["yk_kcal"], vals[0], 0.35):
            flags.append("yemekcom_uyusmuyor")
        atwater = 4 * vals[1] + 4 * vals[3] + 9 * vals[2]
        if vals[0] > 20 and abs(atwater - vals[0]) / max(vals[0], 1) > 0.25:
            flags.append("makro_kcal_tutarsiz")
        r.update({"kcal": round(vals[0], 1), "protein": round(vals[1], 2), "yag": round(vals[2], 2), "karb": round(vals[3], 2),
                  "lif": round(vals[4] if pd.notna(vals[4]) else 0.0, 2), "kaynak": src})
        for f in UNIT_FIELDS + ["varsayilan_g", "su_cekme"]:
            r[f] = o[f]
        lim = {"g_su_bardagi": (30, 330), "g_yemek_kasigi": (1.5, 35), "g_dis": (1, 15), "g_tutam": (0.1, 15), "varsayilan_g": (0.2, 600)}
        for f, (lo, hi) in lim.items():
            if r[f] and not (lo <= r[f] <= hi):
                flags.append(f"{f}_aralik_disi")
        r["bayraklar"] = ";".join(flags)
        r["birimler"] = it.get("units", "")
        r["ornek_adlar"] = it.get("names", "")
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / a.out, index=False, encoding="utf-8-sig")

    print(f"\nyazildi: {OUT / a.out} | {len(df)} malzeme")
    print("besin degeri kaynagi (malzeme sayisi):", df.kaynak.value_counts().to_dict())
    w = df.groupby("kaynak")["count"].sum()
    print("besin degeri kaynagi (satir payi %):", (w / w.sum() * 100).round(1).to_dict())
    fl = df.bayraklar.str.split(";").explode()
    print("bayraklar:", fl[fl != ""].value_counts().to_dict())
    pd.set_option("display.width", 250, "display.max_rows", 80, "display.max_colwidth", 30)
    print(df.head(45)[["canonical", "count", "kcal", "kaynak", "llm_kcal", "tk_kcal", "yk_kcal", "tk_ad", "g_su_bardagi", "g_yemek_kasigi",
                       "g_adet", "g_paket", "varsayilan_g", "bayraklar"]].to_string(index=False))
    print("kullanim:", {k: {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()} for k, v in usage_summary().items() if k == a.tag})


if __name__ == "__main__":
    main()
