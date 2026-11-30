# Fotoğraftan porsiyon (gram) tahmini: yol haritası

Tarih: 30 Kasım 2026. Kapsam: İlayda'nın üstleneceği porsiyon modülü. Segmentasyon arkadaşta.
Dayanak: gereksinim dokümanı (FR-08, değerlendirme planı), literatür özeti, bu repodaki `docs/kalori-ve-veri-seti-raporu.md` ve bu tarama.

## 1. Durum: elimizde ne var, ne yok

| Parça | Durum | Nerede |
|---|---|---|
| Yemek tanıma | Var. Kendi sınıflandırıcı %93,4 top-1 (aynı kaynaklı test seti); Grok TF-25'te %85,2 top-1 | `scripts/model`; Grok deneyi İlayda'nın yerel `diyet-asistani` projesinde |
| Yemek başına kcal/100 g | Var. 166 yemek, kaynak ve güven etiketli | `scripts/calories` |
| Standart porsiyon gramı ("1 kase = 250 g") | Var ama Grok tahmini, doğrulanmamış | `docs/kalori-ve-veri-seti-raporu.md` §1 |
| Segmentasyon (maske) | Yok. Arkadaş üzerinde çalışacak | — |
| **Gram tahmini** | **Şu an Grok uyduruyor** (`nefis/recognize.py` prompt'u: "gram: tabakta görünen miktarın tahmini"). Bu, "LLM sayı uydurmaz" kuralına aykırı | `nefis/recognize.py` |
| Gerçek telefon fotoğrafında ölçüm | **Hiç yok** | — |

Yani kalori zincirinin `kcal = gram × kcal_100g / 100` tarafının sağ yarısı hazır; senin işin sol yarısı olan **gram**.
Hata da buradan geliyor: literatürde modellere gerçek gram verildiğinde besin hatası yaklaşık yarıya iniyor (ODU çalışması: Gemini 2.5 Flash karbonhidrat hatası %56,6 → gerçek gramla %20,2).

## 2. Problemi parçalara ayırmak

Tek fotoğraftan gram, matematiksel olarak eksik tanımlı bir problem: yakındaki küçük tabakla uzaktaki büyük tabak aynı görünür. Bu yüzden gram dört bilinmeyenin çarpımı gibi düşünülür:

```
gram = (ölçek: piksel → cm)  ×  (alan veya hacim)  ×  (yoğunluk g/cm³)
             ↑ tabak/kap            ↑ maske + derinlik        ↑ yemek tablosu
```

Her çarpanın hatası ayrı ölçülebilir; mülakatta anlatması da kolay olur ("hatanın %X'i ölçekten, %Y'si yoğunluktan geliyor").

Türk sofrasında yemekler üç tipe ayrılıyor; her biri farklı yöntem ister:

| Tip | Örnek | En uygun yöntem |
|---|---|---|
| **Kapta sıvı/yarı sıvı** | mercimek, ezogelin çorbası, cacık, aşure, yoğurt | Kap tipi + kap çapı + doluluk oranı → hacim × yoğunluk |
| **Tabakta yayılan** | pilav, bulgur, kuru fasulye, taze fasulye, et sote, menemen, kısır, salata | Maske alanı (cm²) × yemeğe özgü ortalama kalınlık ya da derinlikten yükseklik |
| **Sayılabilen** | sarma, dolma, köfte, simit, yumurta, zeytin, lahmacun, baklava dilimi | Adet sayısı × birim gram (tablo) |

Bu ayrım projenin özgün katkısı olabilir: genel literatür hepsine aynı yöntemi uyguluyor.

## 3. Önce ölçüm seti (en kritik adım)

Ölçemediğin yöntemi geliştiremezsin. Gereksinimdeki değerlendirme planı "tartı gerekmeden" diyor; ama evdeki bir mutfak tartısıyla (ücretsiz, zaten varsa) kendi tartılı setini kurmak hem en güvenilir ölçüm hem de projenin en özgün verisi olur.

**Kendi tartılı setin (hedef: 60–100 tabak, 2–3 hafta, her öğünde 1–2 dakika):**

1. Boş tabağı/kaseyi tart (dara), çapını bir kez cetvelle ölç.
2. Yemeği koy, tart. Gram = toplam − dara.
3. İki fotoğraf: tam üstten ve ~45° açıdan (kullanıcının gerçekte çektiği açı). Tabağın tamamı karede olsun.
4. Bir satır kayıt: `foto, yemek, gram, kap_tipi, kap_cap_cm, aci`.
5. Mümkünse aynı yemekten farklı miktarlar (yarım, 1, 1,5 porsiyon): model miktar farkını görebilmeli.

Test seti hiç değişmez ve eğitimde kullanılmaz (gereksinimdeki kural).

**Hazır setler (tamamlayıcı):**

| Set | Ne verir | Not |
|---|---|---|
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) | ~5.000 gerçek tabak, üstten RGB + derinlik, bileşen gramları tartılmış | CC BY 4.0. Tamamı çok büyük; yalnızca üstten çekilmiş (overhead) alt kümeyi indir, boyutu indirmeden önce kontrol et. Türk yemeği değil, yöntem geliştirme ve genel kıyas için |
| [MetaFood3D](https://arxiv.org/abs/2409.01966) | 743 yemek nesnesi, 131 kategori, 3D tarama + ağırlık + maske | Erişim durumunu kontrol et; hacim yönteminin doğrulaması için |
| Paketli ürünler | Paket yoğurt, ekmek, hazır çorba: ağırlık ambalajda yazıyor | Gereksinimdeki "tartısız" yol; hızlı ek veri |

**Metrikler:** gram ve kcal için ortalama mutlak yüzde hata (MAPE), ortanca yüzde hata, mutlak hata (g). Yemek tipine göre ayrı tablo.

## 4. Kıyas tabanları (önce bunları ölç)

Yeni bir yöntem ancak bunları geçerse değerlidir:

| Taban | Nasıl | Neden önemli |
|---|---|---|
| **B0: Sabit porsiyon** | Her yemek için tablodaki standart porsiyon gramı | En basit cevap. Çoğu ticari uygulama aslında bunu yapıyor. Bunu geçemeyen model işe yaramaz |
| **B1: Grok gramı** | `nefis/recognize.py`deki mevcut prompt, aynı test seti | Repodaki mevcut davranışın gerçek hatası |
| **B2: Kullanıcı seçimi** | Yarım / 1 / 1,5 porsiyon seçeneğinden en yakını | FR-08'deki yedek yolun üst sınırı |

## 5. Yöntem basamakları (basitten zora)

Her basamak kendi başına çalışır ve ölçülür. Bir öncekini geçmezse bir sonrakine gerek kalmaz.

### Basamak 1: Ölçek bulma (tabak/kap referansı)
- Tabak ya da kasenin kenarını elips olarak bul (OpenCV `fitEllipse`; maske gelene kadar Grok kutusu ya da elle seçim).
- Elipsin büyük ekseni = gerçek çap (profilde bir kez ölçülen tabak çapı, FR-08) → **piksel/cm oranı**.
- Elipsin basıklığından kamera açısı çıkar; elips → daire dönüşümü (homografi) ile maske alanı perspektiften düzeltilir.
- Literatür karşılığı: "plate as reference" yöntemleri. MetaFood 2025 kıyaslamasında tek referansla ölçek %46, sahnedeki birden çok nesneyle ölçek %31 hacim hatası verdi; yani referans sayısı arttıkça iyileşiyor (çatal, kaşık, bardak da kullanılabilir).

### Basamak 2: Kapta yemekler (çorba, cacık, yoğurt)
- Kap tipi (tabak / çukur tabak / kase / çay bardağı / su bardağı) + doluluk oranı.
- Kase hacmi çap ve tipik derinlikten; doluluk, yemek yüzeyinin elipsi ile kap kenarı elipsinin oranından.
- `gram = kap_hacmi × doluluk × yoğunluk`. Çorbada yoğunluk ~1 g/ml'ye yakın olduğu için bu tipte hata en düşük olur; ilk başarı buradan gelebilir.

### Basamak 3: Tabakta yayılan yemekler (alan → gram)
- Maske alanı (cm², perspektif düzeltilmiş) × yemeğe özgü katsayı.
- En basit model: `gram = a_yemek × alan^b`, `a` ve `b` kendi tartılı setinden öğrenilir (yemek başına 2 parametre, az veriyle eğitilebilir, tamamen açıklanabilir).
- Yemek başına yeterli veri yoksa yemek grubuna göre ortak katsayı (pilav grubu, sulu yemek grubu...).

### Basamak 4: Derinlikten hacim
- Tek fotoğraftan derinlik modeli (Depth Anything V2 Small, Apache-2.0; büyük sürümleri ticari olmayan lisanslı, kullanmadan önce kontrol et) → tabak düzlemini oturt → yemek yüksekliği haritası → maske içinde topla = hacim.
- Göreli derinliğin ölçeği yine Basamak 1'deki tabaktan gelir.
- Literatürdeki en iyi tek fotoğraf yöntemi (metrik derinlik + çok aşamalı ölçek düzeltme) hacimde ~%21 hata almış; GPT-5.2'nin doğrudan tahmini ~%34. Yani doğru yapılırsa LLM'i geçmek mümkün.
- Sorunlar: üst üste yığılmış yemeğin altı görünmez (eksik tahmin), pilav gibi taneli yemeklerde boşluk payı.

### Basamak 5: Sayılabilen yemekler
- Tespit modeliyle adet say (sarma, köfte, zeytin) × birim gram.
- Birim gramları tartarak doğrula (5 sarmayı tart, 5'e böl). Şu anki "1 adet sarma = 25 g" Grok tahmini.

### Basamak 6 (sonra): Doğrudan regresyon
- Maske + görüntü özelliğinden doğrudan grama giden küçük bir ağ (Nutrition5k tarzı). Çok veri ister; ancak tartılı set büyüyünce ve 1–4 tavana vurunca.

## 6. Yoğunluk tablosu

Hacimden grama geçiş için her yemeğe g/cm³ değeri (veri modelindeki `food.yogunluk` alanı zaten planlı).

- Kaynaklar: FAO/INFOODS Density Database (ücretsiz), USDA FNDDS / SR Legacy'deki "1 su bardağı = X g" porsiyon tabloları (hacim ve gram birlikte verildiği için yoğunluk çıkar).
- Kendi ölçümün: 1 su bardağı pilavı tart. Taneli yemekte bu "görünür yoğunluk" boşluk payını zaten içerir.
- Her değerin yanında kaynak sütunu (kalori tablosundaki gibi).

## 7. Arkadaşla arayüz (sözleşme)

İkiniz paralel çalışabilsin diye girdi/çıktıyı baştan sabitleyin:

```python
# Segmentasyon → porsiyon
{"maskeler": [{"id": 1, "maske": <H×W bool>, "sinif": "pilav", "guven": 0.91}],
 "kaplar":   [{"id": 1, "maske": <H×W bool>, "tip": "tabak"}],
 "yemek_kap": {1: 1}}

# Porsiyon → kalori hesabı
{"id": 1, "gram": 185, "aralik": [150, 220], "yontem": "alan_regresyon", "guven": "orta"}
```

Onun modeli hazır olana kadar sen kendi test setinde **elle çizilmiş maskeler** (ya da SAM 2 ile tıklayarak üretilmiş maskeler) kullan. Böylece porsiyon hatası segmentasyon hatasından ayrı ölçülür. Sonra ikisi birleşince uçtan uca hata ayrıca ölçülür.

`yontem` ve `guven` alanları gereksinimdeki `meal_item` tablosuyla uyumlu. Güven düşükse arayüz "yarım / 1 / 1,5 porsiyon" seçeneğini gösterir (FR-08, FR-09).

## 8. Takvim (haftada 10–15 saat)

| Hafta | İş | Çıktı |
|---|---|---|
| 1 | Tartı protokolü, ilk 20–30 tartılı tabak; değerlendirme scripti (MAPE) | `porsiyon_test.csv`, `evaluate_portion.py` |
| 1–2 | B0 ve B1 tabanlarını ölç | İlk sonuç tablosu: "Grok'un gram hatası %X" |
| 2 | Basamak 1: tabak elipsi, piksel/cm, perspektif düzeltme + birim testler | `portion/scale.py` |
| 3 | Basamak 2 (kap) ve Basamak 5 (adet), birim gram tartımları | Çorbalar ve sayılabilenler için hata |
| 3–4 | Basamak 3: alan → gram regresyonu, yoğunluk tablosunun ilk hali | Yayılan yemekler için hata |
| 5 | Basamak 4: derinlik denemesi; 3 ile karşılaştır | Hangisinin kazandığına karar |
| 6 | Arkadaşın maskeleriyle birleştirme, uçtan uca ölçüm, README tablosu | Yemek tipine göre B0/B1/kendi yöntemin tablosu |

## 9. Mülakatta anlatılacak cümle

"Fotoğraftan gramı tek bir modelle değil, yemek tipine göre üç yöntemle hesapladım; tabağı ölçek olarak kullandım ve hatayı kendi tarttığım N tabakta ölçtüm: sabit porsiyon %A, Grok %B, benim yöntemim %C hata."

## Kaynaklar

- Vinod ve Zhu, 2026. Food Portion Estimation: From Pixels to Calories (derleme). https://arxiv.org/abs/2602.05078
- Chen ve ark., 2026. Implicit-Scale 3D Reconstruction for Multi-Food Volume Estimation from Monocular Images (MetaFood 2025 kıyaslaması). https://arxiv.org/abs/2602.13041
- Ma ve ark., MFP3D: Monocular Food Portion Estimation Leveraging 3D Point Clouds. https://arxiv.org/abs/2411.10492
- Shao ve ark., Towards Learning Food Portion From Monocular Images With Cross-Domain Feature Adaptation. https://arxiv.org/abs/2103.07562
- Thames ve ark., 2021. Nutrition5k. https://arxiv.org/abs/2103.03375
- Chen ve ark., MetaFood3D. https://arxiv.org/abs/2409.01966
- ODU, büyük çok kipli modellerin besin tahmini kıyası. https://digitalcommons.odu.edu/computerscience_fac_pubs/417
- Noğay, Noğay ve Adeli, 2025. Image-based food groups and portion prediction by using deep learning. Journal of Food Science 90(3). doi:10.1111/1750-3841.70116
