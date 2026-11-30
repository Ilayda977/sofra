"""Adim 2: en sik gecen malzeme adlarini Grok ile kanonik ada bagla.

"ılık süt", "süt (yağlı)", "sut" -> "süt";  "tereyağ", "tereyagi" -> "tereyağı";  "süslemeler", "metro" -> "" (gida degil)
Girdi : data/processed/calories/ingredient_names.csv
Cikti : data/processed/calories/name_map.csv       (name -> kanonik, satir sayisi)
        data/processed/calories/canonical.csv      (kanonik -> toplam satir, tarif sayisi, en sik birimler, ornek adlar)
Cagrilar disk onbelleginde tutulur: yeniden calistirmak ucretsizdir.
Kullanim: python -I scripts/calories/02_canonicalize_names.py [N=6000]
"""
import collections
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd  # noqa: E402

from nefis.grok import MODEL_FAST, MODEL_SMART, chat_json, usage_summary  # noqa: E402
from nefis.textnorm import fold  # noqa: E402

OUT = ROOT / "data" / "processed" / "calories"
BATCH = 120

SYSTEM = """Türkçe yemek tariflerinden çıkarılmış malzeme adlarını KANONİK malzeme adına indiriyorsun.
Amaç kalori hesabı: aynı besin değerine sahip yazımlar tek ada toplanmalı, besin değeri farklı olanlar ayrı kalmalı.

Kurallar:
1. Kanonik ad: küçük harf, Türkçe karakterli, yalın ve tekil. Marka, sıfat, doğrama/işleme biçimi, sıcaklık, kalıntı ölçü
   sözcükleri atılır. Örnek: "ılık süt"->"süt", "ince kıyılmış maydanoz"->"maydanoz", "yemek kasığı tereyağı"->"tereyağı",
   "6 su bardağı un"->"un", "peket vanilya"->"vanilya", "mis süt"->"süt", "ülker bisküvi"->"bisküvi".
2. Yazım varyantlarını birleştir: "tereyağ"->"tereyağı", "zeytin yağı"->"zeytinyağı", "pulbiber"->"pul biber",
   "limonun suyu"->"limon suyu", "yumurtanın sarısı"->"yumurta sarısı", "yumurta beyazı"->"yumurta akı",
   "ceviz içi"->"ceviz", "kaşar"/"kaşar rendesi"->"kaşar peyniri", "kuru soğan"->"soğan", "toz şeker"->"şeker",
   "vanilin"/"şekerli vanilin"->"vanilya", "sıvıyağ"/"yağ"/"ayçiçek yağı"/"çiçek yağı"->"sıvı yağ", "salça"->"domates salçası".
3. Kalori yoğunluğunu değiştiren ayrımları KORU:
   - kuru / haşlanmış-pişmiş baklagil ve tahıl: "kuru nohut" ("nohut" da kuru sayılır -> "nohut"), "haşlanmış nohut" ayrı.
   - yağ türü: "tereyağı", "zeytinyağı", "margarin", "sıvı yağ", "kuyruk yağı" ayrı.
   - süt ürünleri: "süt", "krema", "krem şanti", "yoğurt", "süzme yoğurt", "labne", "kaşar peyniri", "beyaz peynir", "lor" ayrı.
   - et: "kıyma" (türü belirsiz), "dana kıyma", "kuzu kıyma", "kuşbaşı et", "tavuk göğsü", "tavuk but" ayrı.
   - un / şeker / çikolata türleri: "un", "tam buğday unu", "mısır unu", "galeta unu"; "şeker", "pudra şekeri", "esmer şeker";
     "bitter çikolata", "sütlü çikolata", "beyaz çikolata" ayrı.
   - "yumurta", "yumurta sarısı", "yumurta akı" ayrı. "domates salçası" ile "biber salçası" ayrı.
   - taze / kuru meyve ("üzüm" / "kuru üzüm"), taze / kuru baharat otu ("nane" / "kuru nane") ayrı.
4. Gıda olmayan, anlamsız ya da ne olduğu anlaşılmayan girdiler için kanonik adı BOŞ bırak (""):
   "süslemeler", "metro", "kabukları", "diğer baharatlar", "üzerine", "t", "renk", "kürdan", "streç film".
5. Birden çok malzeme içeren girdide ilkini al ("tuz karabiber" -> "tuz").
6. Sana verilen BİLİNEN ADLAR listesinde uygun bir ad varsa TAM O YAZIMI kullan; yoksa aynı kurallarla yeni ad üret.

Her girdi için {"i": sıra numarası, "k": kanonik ad} döndür. Hiçbir girdiyi atlama."""

SCHEMA = {
    "type": "object",
    "properties": {"sonuc": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"}, "k": {"type": "string"}},
        "required": ["i", "k"], "additionalProperties": False}}},
    "required": ["sonuc"], "additionalProperties": False,
}


SYSTEM_D = SYSTEM + """

EK: Bu partideki girdiler ilk turda boş bırakılmıştı. Çoğu aslında GERÇEK bir gıda/malzemedir (hazır ürünler dahil:
"kek", "mantı", "simit", "pide", "pandispanya", "jambon", "pesto sos", "sebze suyu"...). Gıda olan her girdi için,
bilinen adlar listesinde olmasa bile, mutlaka bir kanonik ad üret. Yalnızca gerçekten gıda olmayan ("kavanoz",
"buzdolabı poşeti", "malzemeler") ya da tek başına anlamsız ("taze", "beyaz", "kuru", "haşlanmış", "sıvı") girdileri boş bırak.
"ornek_satir" alanı girdinin geçtiği ham tarif satırıdır; bağlam için kullan."""

SYSTEM_E = """Sana Türkçe tariflerden çıkarılmış KANONİK malzeme adları listesi veriliyor ("satir" = kaç tarif satırında geçtiği).
Görev: listede aynı gıdayı anlatan birden çok ad varsa bunları tek ada birleştir.

Birleştir (eski -> yeni; "yeni" listede var olan, daha sık geçen ad olmalı):
- yazım / söz dizimi varyantları: "labne peynir"->"labne", "parmesan"->"parmesan peyniri", "nektari"->"nektarin",
  "dana kuşbaşı"->"kuşbaşı dana eti", "cherry domates"->"kiraz domates", "döğme"->"aşurelik buğday".
- eş anlamlılar: "kurutulmuş domates"->"kuru domates", "kornişon"->"salatalık turşusu", "kıvırcık"->"kıvırcık marul".
- besin değeri pratikte aynı olan alt türler: "kırmızı pul biber"->"pul biber", "limon rendesi"->"limon kabuğu rendesi".
Birleştirme: besin değeri belirgin biçimde farklı olanlar (kuru/haşlanmış, yağ türleri, süt ürünü türleri, et türleri,
taze/kuru meyve, un ve şeker türleri) AYRI kalır.
Gıda olmayan ya da anlamsız adlar için "yeni" alanını boş ("") ver.
Yalnızca değişmesi gerekenleri döndür; değişmeyecek adları listeleme."""

SCHEMA_E = {
    "type": "object",
    "properties": {"birlestir": {"type": "array", "items": {
        "type": "object",
        "properties": {"eski": {"type": "string"}, "yeni": {"type": "string"}},
        "required": ["eski", "yeni"], "additionalProperties": False}}},
    "required": ["birlestir"], "additionalProperties": False,
}


def run_batch(names: list[str], known: list[str], tag: str) -> dict[str, str]:
    user = {"bilinen_adlar": known, "girdiler": [{"i": i, "ad": n} for i, n in enumerate(names)]}
    data = chat_json(SYSTEM, user, SCHEMA, model=MODEL_FAST, tag=tag)
    out = {}
    for item in data.get("sonuc", []):
        i = item.get("i")
        if isinstance(i, int) and 0 <= i < len(names):
            out[names[i]] = (item.get("k") or "").strip().lower()
    return out


def main() -> None:
    n_top = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    names = pd.read_csv(OUT / "ingredient_names.csv", keep_default_na=False)
    top = names.head(n_top)["name"].tolist()

    # Asama A: ilk 600 ad -> bilinen kanonik adlar listesi (sonraki partilerde tutarlilik icin)
    mapping: dict[str, str] = {}
    first = top[:600]
    batches_a = [first[i:i + BATCH] for i in range(0, len(first), BATCH)]
    with ThreadPoolExecutor(5) as ex:
        for res in ex.map(lambda b: run_batch(b, [], "kanonik-A"), batches_a):
            mapping.update(res)
    count = dict(zip(names["name"], names["count"]))
    canon_count = collections.Counter()
    for n, k in mapping.items():
        if k:
            canon_count[k] += count.get(n, 0)
    known = [k for k, _ in canon_count.most_common(450)]
    print(f"asama A: {len(mapping)} ad -> {len(canon_count)} kanonik ad", flush=True)

    # Asama B: kalan adlar, bilinen adlar listesiyle
    rest = top[600:]
    batches_b = [rest[i:i + BATCH] for i in range(0, len(rest), BATCH)]
    done = 0
    with ThreadPoolExecutor(6) as ex:
        for res in ex.map(lambda b: run_batch(b, known, "kanonik-B"), batches_b):
            mapping.update(res)
            done += 1
            if done % 10 == 0:
                print(f"  asama B: {done}/{len(batches_b)} parti", flush=True)

    missing = [n for n in top if n not in mapping]
    if missing:                                         # modelin atladigi girdiler: bir kez daha dene
        print(f"atlanan {len(missing)} ad yeniden deneniyor", flush=True)
        for i in range(0, len(missing), BATCH):
            mapping.update(run_batch(missing[i:i + BATCH], known, "kanonik-C"))

    # Asama D: bos birakilanlar guclu modelle yeniden (hizli model listede olmayan gercek gidalari da bos birakabiliyor)
    example = dict(zip(names["name"], names["example"]))
    blanks = [n for n in top if not mapping.get(n)]
    print(f"asama D: bos kalan {len(blanks)} ad guclu modelle yeniden degerlendiriliyor", flush=True)
    bb = [blanks[i:i + 100] for i in range(0, len(blanks), 100)]

    def run_d(batch: list[str]) -> dict[str, str]:
        user = {"bilinen_adlar": known[:250],
                "girdiler": [{"i": i, "ad": n, "ornek_satir": str(example.get(n, ""))[:90]} for i, n in enumerate(batch)]}
        data = chat_json(SYSTEM_D, user, SCHEMA, model=MODEL_SMART, tag="kanonik-D")
        res = {}
        for item in data.get("sonuc", []):
            i = item.get("i")
            if isinstance(i, int) and 0 <= i < len(batch):
                res[batch[i]] = (item.get("k") or "").strip().lower()
        return res

    with ThreadPoolExecutor(6) as ex:
        for res in ex.map(run_d, bb):
            mapping.update({n: k for n, k in res.items() if k})

    # Asama E: kanonik adlar arasindaki es anlamlilari birlestir (tek cagri, guclu model)
    canon_count = collections.Counter()
    for n, k in mapping.items():
        if k:
            canon_count[k] += count.get(n, 0)
    listing = [{"ad": k, "satir": c} for k, c in canon_count.most_common()]
    merges: dict[str, str] = {}
    for i in range(0, len(listing), 700):
        data = chat_json(SYSTEM_E, {"adlar": listing[i:i + 700], "tum_liste_ilk_300": [x["ad"] for x in listing[:300]]},
                         SCHEMA_E, model=MODEL_SMART, tag="kanonik-E", timeout=900)
        for item in data.get("birlestir", []):
            old, new = (item.get("eski") or "").strip().lower(), (item.get("yeni") or "").strip().lower()
            if old and old in canon_count and old != new:
                merges[old] = new
    for old in list(merges):                             # zincirleri coz: a->b, b->c  =>  a->c
        seen, cur = {old}, merges[old]
        while cur in merges and cur not in seen:
            seen.add(cur)
            cur = merges[cur]
        merges[old] = cur
    print(f"asama E: {len(merges)} kanonik ad birlestirildi/atildi", flush=True)
    pd.DataFrame([{"eski": a, "yeni": b, "satir": canon_count[a]} for a, b in sorted(merges.items(), key=lambda x: -canon_count[x[0]])]
                 ).to_csv(OUT / "canonical_merges.csv", index=False, encoding="utf-8-sig")
    mapping = {n: (merges.get(k, k) if k else "") for n, k in mapping.items()}

    # Yazim varyantlarini birlestir: ayni fold anahtarina dusen kanonik adlardan en sik olan kazanir
    canon_count = collections.Counter()
    for n, k in mapping.items():
        if k:
            canon_count[k] += count.get(n, 0)
    by_key: dict[str, list[str]] = collections.defaultdict(list)
    for k in canon_count:
        by_key[fold(k).replace(" ", "")].append(k)
    merge = {}
    for key, variants in by_key.items():
        best = max(variants, key=lambda v: canon_count[v])
        for v in variants:
            merge[v] = best
    mapping = {n: (merge.get(k, k) if k else "") for n, k in mapping.items()}

    rows = [{"name": n, "canonical": mapping.get(n, ""), "count": count.get(n, 0), "mapped": n in mapping} for n in top]
    pd.DataFrame(rows).to_csv(OUT / "name_map.csv", index=False, encoding="utf-8-sig")

    units_by_name = dict(zip(names["name"], names["units"]))
    nrec = dict(zip(names["name"], names["n_recipes"]))
    agg: dict[str, dict] = {}
    for n in top:
        k = mapping.get(n, "")
        if not k:
            continue
        a = agg.setdefault(k, {"canonical": k, "count": 0, "n_recipes_max": 0, "n_names": 0, "names": [], "units": collections.Counter()})
        a["count"] += count.get(n, 0)
        a["n_recipes_max"] = max(a["n_recipes_max"], nrec.get(n, 0))
        a["n_names"] += 1
        if len(a["names"]) < 6:
            a["names"].append(n)
        for part in str(units_by_name.get(n, "")).split("; "):
            if "=" in part:
                u, c = part.rsplit("=", 1)
                a["units"][u] += int(c)
    canon = pd.DataFrame([{**{k: v for k, v in a.items() if k not in ("names", "units")},
                           "names": " | ".join(a["names"]),
                           "units": "; ".join(f"{u}={c}" for u, c in a["units"].most_common(6))} for a in agg.values()])
    canon = canon.sort_values("count", ascending=False).reset_index(drop=True)
    canon.to_csv(OUT / "canonical.csv", index=False, encoding="utf-8-sig")

    total = int(names["count"].sum())
    mapped_lines = sum(count.get(n, 0) for n in top if mapping.get(n))
    empty_lines = sum(count.get(n, 0) for n in top if n in mapping and not mapping[n])
    print(f"\nislenen ad: {len(top):,} | kanonik ad: {len(canon):,}")
    print(f"satir kapsami: kanonige baglanan %{mapped_lines / total * 100:.1f} | gida degil/belirsiz %{empty_lines / total * 100:.2f} "
          f"| islenmeyen kuyruk %{(total - mapped_lines - empty_lines) / total * 100:.1f}")
    print("ilk 60 kanonik:", ", ".join(f"{r.canonical}({r.count})" for r in canon.head(60).itertuples()))
    print("kullanim:", {k: v for k, v in usage_summary().items() if k.startswith("kanonik")})


if __name__ == "__main__":
    main()
