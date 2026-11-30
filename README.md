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

Çalışan: kalori hesabı, 166 yemeklik kalori tablosu, tek yemek sınıflandırıcısı, arayüz.
Eksik: kendi segmentasyon modelimiz. Karışık tabak ve sofra şu an Grok görsel modeliyle çözülüyor; veri setinde maske etiketi yok ve hiçbir ölçüm gerçek telefon fotoğrafı üzerinde değil.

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

## Arayüzü çalıştırma

```powershell
python -m uvicorn app.server:app --port 8765
```

Sonra tarayıcıda `http://localhost:8765`. Anahtar yoksa "Yerel model" seçeneği çalışır.

## Klasörler

| Yol | İçerik |
|---|---|
| `nefis/` | Ortak kod: malzeme ayrıştırıcı, gram çevirme kuralları, yemek sözlüğü, Grok istemcisi, tanıma motorları |
| `scripts/` | Veri indirme ve kaynak inceleme |
| `scripts/calories/` | Kalori hesabı adımları (01 → 05) |
| `scripts/dataset/` | Fotoğraf veri seti: parmak izi, kopya ayıklama, bölme, YOLO aktarımı |
| `scripts/model/` | Özellik çıkarma, ilk sınıflandırıcı, tespit eğitimi |
| `scripts/app/` | Arayüzün okuduğu verileri üretir |
| `app/` | Sunucu (`server.py`) ve arayüz (`web/`) |
| `tests/` | pytest testleri (`python -m pytest tests -q`) |
| `docs/` | Raporlar |
| `data/`, `models/` | Veri ve model dosyaları (depoda yok) |

## Uyarı

Kalori değerleri tahmindir; tıbbi ya da diyet tavsiyesi yerine geçmez. Kullanılan veri setlerinin bir kısmı ticari kullanıma kapalı ya da lisansı belirsiz; ayrıntı veri kaynakları raporunda.
