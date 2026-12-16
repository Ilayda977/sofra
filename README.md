# Sofra: fotoğraftan Türk yemeği tanıma ve kalori

Bir yemek fotoğrafındaki yemekleri bulur (tek yemek, karışık tabak ya da çok tabaklı sofra), porsiyona göre kalorisini ve makrolarını hesaplar.

![Örnek: dört tabaklı sofranın çözümlenmesi](docs/arayuz-ornek-sofra.jpg)

Depoda üç parça var:

1. **Kalori hesabı:** 257 bin Türkçe tarifin malzemelerini grama çevirip yemek başına kalori çıkaran hat.
2. **Eğitim veri seti ve ilk model:** açık yemek fotoğrafı setlerinden kopyaları ayıklanmış 103.892 fotoğraf, 165 sınıf; test doğruluğu %93,4 olan ilk sınıflandırıcı.
3. **Arayüz:** fotoğraf yükleme, yemek kataloğu, tarif arama.

Yöntem, sayılar, bilinen sınırlar ve yol haritası: [docs/kalori-ve-veri-seti-raporu.md](docs/kalori-ve-veri-seti-raporu.md).
Kullanılan veri kaynakları ve lisansları: [docs/veri-kaynaklari-raporu.md](docs/veri-kaynaklari-raporu.md).

## Durum

Çalışan: kalori hesabı, 166 yemeklik kalori tablosu, tek yemek sınıflandırıcısı, arayüz, kutudan maske (SAM 2.1) ve tartılı veriyle kalibre edilmiş karma gram tahmini.
Eksik: kendi tespit modelimiz (yemekleri fotoğrafta bulma işini hâlâ Grok yapıyor) ve gram tahmininin **Türk yemeklerinde** ölçülmesi. Gram ölçümü yapılan iki veri setinde Türk yemeği yok; kendi veri setimizde maske etiketi ve gram bilgisi bulunmuyor.

**Veri ve model dosyaları bu depoda yok** (boyut ve lisans nedeniyle). Aşağıdaki adımlarla yeniden üretilir.

## Kurulum

Python 3.12 ile denendi.

```powershell
pip install -r requirements.txt
```

Grok ile çalışan adımlar için proje kökünde `.env.txt` dosyasında xAI anahtarı olmalı (yalnızca anahtarın kendisi ya da `XAI_API_KEY=...` satırı). Bu dosya `.gitignore` içinde; depoya girmez.

## Veriyi ve modeli üretme

Sırayla, proje kökünden:

```powershell
python -I scripts/download_hf.py recipes images images_big   # HuggingFace setleri
python -I scripts/download_kaggle.py small images            # Kaggle setleri (giriş gerektirmez)
python -I scripts/build_nutrition_tables.py                  # TürKomp ve diğer besin tabloları
python -I scripts/build_extra_recipes.py                     # 175K'da olmayan ek tarifler

python -I scripts/calories/01_parse_recipes.py               # malzeme satırlarını ayrıştır
python -I scripts/calories/02_canonicalize_names.py          # malzeme adlarını kanonik ada bağla (Grok)
python -I scripts/calories/03_ingredient_table.py --min-count 15   # besin değeri + ölçü tablosu (Grok + TürKomp)
python -I scripts/calories/04_compute_recipes.py             # tarif başına kalori
python -I scripts/calories/05_dish_calories.py               # yemek başına kalori ve porsiyonlar (Grok)

python -I scripts/dataset/extract_alpsahin.py                # kutu etiketli setin görsellerini çıkar
python -I scripts/dataset/hash_images.py                     # fotoğraf parmak izleri
python -I scripts/dataset/build_dataset.py                   # kopyaları ayıkla, böl
python -I scripts/dataset/export_yolo.py                     # tespit eğitimi için YOLO biçimi (isteğe bağlı)

python scripts/model/extract_features.py                     # SigLIP2 gömmeleri (ekran kartı)
python scripts/model/train_linear_probe.py                   # ilk sınıflandırıcı
python scripts/app/build_app_data.py                         # arayüz verisi
```

TürKomp tablosu `data/raw/nutrition/` altına elle konur; kaynağı veri kaynakları raporunda yazıyor.
Grok çağrıları `data/processed/llm_cache/` altında saklanır: aynı adımı yeniden çalıştırmak yeniden ücret ödetmez. Harcanan token `data/processed/llm_usage.jsonl` dosyasında tutulur. Baştan üretim liste fiyatıyla yaklaşık 8 dolar tutar.

## Maske ve gram tahmini (karma yöntem)

Fotoğraftaki her yemek için maske ve gram şöyle bulunur:

1. **Grok** yemekleri, kutularını, içinde durdukları kapları (tabak, kase) ve tahmini çaplarını, yemeğin biçimini, yüksekliğini, yoğunluğunu ve doğrudan gram tahminini verir (`nefis/recognize.py`).
2. **Yerel maske:** kutular SAM 2.1 ile piksel maskesine çevrilir (`nefis/sam.py`). Ağırlık bilgisayarda yoksa eğitim gerektirmeyen DINOv2 yöntemine düşülür (`nefis/segment.py`).
3. **Ölçek:** tabağın kenarına elips ya da dikdörtgen oturtulur; uzun eksen tabağın çapına, kısa/uzun eksen oranı kameranın eğimine karşılık gelir (`nefis/portion.py`).
4. **Gram:** maskenin alanı cm²'ye çevrilir, yemeğin biçimine göre yükseklik ve yığın yoğunluğuyla grama dönüştürülür. Bu ölçüm, Grok'un tahmini, adet × birim ağırlık ve tipik porsiyonla log uzayda ağırlıklı olarak birleştirilir; sonuç bir aralıkla verilir.

### Ölçülen doğruluk

Gramı tartıyla ölçülmüş iki açık veri setinde ölçüldü (1 Aralık 2026; Grok `grok-4.7`):

| | Nutrition5k (100 tabak, tepeden çekim) | NutritionVerse-Real (93 tabak, telefonla eğik çekim) |
|---|---|---|
| Toplam gram, ortalama mutlak yüzde hata: yalnız Grok | %56,5 | %29,1 |
| Toplam gram: karma yöntem | %48,4 | %24,0 |
| Toplam gram, ortalama mutlak hata: Grok → karma | 83 g → 71 g | 95 g → 85 g |
| Toplam kalori, ortalama mutlak yüzde hata: Grok → karma | %67,0 → %64,0 | %48,2 → %34,9 |
| Gerçek gram verilen aralığın içinde (hedef %68) | %64 | %82 |

- Öğe düzeyinde (NutritionVerse, maskesi gerçek maskeyle eşleşen 225 yiyecek): Grok %54,4, alan hesabı %35,5, karma %37,6.
- Kalibrasyon parametreleri, görülmemiş tabaklarda sınanarak öğrenildi (5 parça × 3 tekrar): bu sınamada karma yöntem Nutrition5k'de %43, NutritionVerse'te %24 hata verdi. Koda işlenen çarpanlar bilerek 1'e doğru çekildi, çünkü iki veri seti tek tek öğrenildiğinde çelişiyor (ayrıntı `nefis/portion.py` içinde `KALIB`).
- Maske: elle çizilmiş 538 maskeyle ortalama örtüşme (IoU) SAM 2.1 için 0,93, DINOv2 yöntemi için 0,78. Kutular bilerek bozulduğunda 0,90 ve 0,76.
- Derinlik denendi, eklenmedi: Nutrition5k'nin gerçek derinlik ölçümüyle hesaplanan hacim, sade alan hesabından iyi çıkmadı; tek fotoğraftan derinlik tahmin eden model (Depth Anything V2 Metric) kamera uzaklığını 2,4 kat yanlış buldu (`scripts/portion/depth_experiment.py`).

```powershell
python -I scripts/calories/06_dish_physics.py                # yemeklerin fiziksel servis bilgisi (Grok, 6 çağrı)
python -I scripts/download_nutrition5k.py --n 200            # Nutrition5k'den tartılı tabaklar (resmi depo, ~90 MB)
python -I scripts/download_kaggle.py portion                 # NutritionVerse-Real (Kaggle, 1,1 GB)
python scripts/portion/eval_masks.py --n 100                 # maske yöntemlerini elle çizilmiş maskelerle kıyasla (Grok yok)
python scripts/portion/eval_gt.py run --set nv --n 100       # hattı tartılı fotoğraflarda çalıştır (Grok, ~3 dolar / 100 fotoğraf)
python scripts/portion/eval_gt.py report                     # hata tablosu (kayıtlardan, saniyeler içinde)
python scripts/portion/fit_calibration.py                    # kalibrasyonu öğren ve görülmemiş tabaklarda sına
python scripts/portion/run_photos.py --images foto.jpg       # tek fotoğrafta hattın tamamı; maske görseli ve tahmin tablosu
```

SAM 2.1 ağırlığı (`facebook/sam2.1-hiera-small`, 184 MB, Apache-2.0) Hugging Face önbelleğinden okunur; bir kez `huggingface_hub.hf_hub_download` ile indirilmesi gerekir.

Bilinen sınırlar:

- Ölçüm yapılan setlerde Türk yemeği yok: biri kafeterya tabakları, diğeri hamburger, tavuk, ekmek, meyve gibi iri tek parça yiyecekler. Pilav, sulu yemek, çorba gibi yığın ve sıvı yemeklerde doğruluk ölçülmedi; çorba için kalibrasyon verisi hiç yok.
- Alan hesabı tabağın çapına dayanır ve çapı Grok tahmin eder (ölçülen sapma: Nutrition5k'de yaklaşık %10-20 küçük, NutritionVerse'te %2 küçük); arayüzde elle düzeltilebilir. Tabak kadraja sığmıyorsa, yemekler üst üste duruyorsa ya da fotoğraf yakın çekimse alan hesabının ağırlığı kendiliğinden düşer.
- Tek fotoğrafta derinlik yoktur: yükseklik, yemeğin tipik değeri ile Grok'un tahmininden gelir. Grok yüksekliği Nutrition5k'de ortalama %43 fazla tahmin etti.
- "Tipik porsiyon" ve "adet × birim" kaynakları iki sette de sonucu iyileştirmedi; ağırlıkları düşük tutuluyor.
- NutritionVerse-Real'de "meatloaf" içeren 7 tabak ölçümden çıkarıldı: etikette her seferinde bütün rostonun ağırlığı (701 g) yazıyor, fotoğrafta dilim var.
- Arayüzdeki "Tartı ölçümü olarak kaydet" düğmesi kendi tarttığınız yemekleri `data/feedback/` altına yazar; `scripts/portion/calibrate.py` bunlarla aynı ölçümü Türk yemekleri için yapar.

## Arayüzü çalıştırma

```powershell
python -m uvicorn app.server:app --port 8765
```

Sonra tarayıcıda `http://localhost:8765`. Anahtar yoksa "Yerel model" seçeneği çalışır.

## Klasörler

| Yol | İçerik |
|---|---|
| `nefis/` | Ortak kod: malzeme ayrıştırıcı, gram çevirme kuralları, yemek sözlüğü, Grok istemcisi, tanıma motorları, kutudan maske (`sam.py`, `segment.py`), gram tahmini (`portion.py`) |
| `scripts/` | Veri indirme ve kaynak inceleme |
| `scripts/calories/` | Kalori hesabı adımları (01 → 05) ve yemeklerin fiziksel servis bilgisi (06) |
| `scripts/dataset/` | Fotoğraf veri seti: parmak izi, kopya ayıklama, bölme, YOLO aktarımı |
| `scripts/model/` | Özellik çıkarma, ilk sınıflandırıcı, tespit eğitimi |
| `scripts/portion/` | Maske ve gram tahmini: tartılı veriyle ölçüm, kalibrasyon, derinlik deneyi |
| `scripts/app/` | Arayüzün okuduğu verileri üretir |
| `app/` | Sunucu (`server.py`) ve arayüz (`web/`) |
| `tests/` | pytest testleri (`python -m pytest tests -q`) |
| `docs/` | Raporlar |
| `data/`, `models/` | Veri ve model dosyaları (depoda yok) |

## Uyarı

Kalori değerleri tahmindir; tıbbi ya da diyet tavsiyesi yerine geçmez. Kullanılan veri setlerinin bir kısmı ticari kullanıma kapalı ya da lisansı belirsiz; ayrıntı veri kaynakları raporunda.
