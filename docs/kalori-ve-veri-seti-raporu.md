# Kalori hesabı, eğitim veri seti, ilk model ve arayüz

Tarih: 30 Kasım 2026. Bu rapor, veri kaynakları araştırmasının (`docs/veri-kaynaklari-raporu.md`) devamıdır.

## Sonuç

- **Kalori hesabı yapıldı.** 257.433 tarifin malzemeleri tek tek grama çevrildi; satırların %98,3'ü çözüldü. 220.948 tarifin kalorisi yüksek ya da orta güvenle hesaplandı.
- **166 yemek için kalori tablosu çıktı.** Her yemekte 100 gram değeri, makrolar ve porsiyon ölçüleri var. Değerlerin 43'ü TürKomp ölçümüne, 100'ü tarif hesabına dayanıyor. 93 yemek yüksek, 53 yemek orta, 20 yemek düşük güvenli.
- **Eğitim veri seti kuruldu.** 292.400 dosyadan kopyalar ayıklanınca 103.892 tekil fotoğraf, 165 sınıf kaldı (77 Türk yemeği). Kopyalar aynı bölüme düştüğü için test seti temiz.
- **İlk model eğitildi.** Test setinde (10.394 fotoğraf) ilk tahmin %93,4, ilk üç tahmin %98,4 doğru. Bu model fotoğrafı tek yemek sayıyor.
- **Arayüz çalışıyor.** Fotoğraf yüklenince yemekler kutularla ayrılıyor, porsiyon değiştirilebiliyor, toplam kalori ve makrolar gösteriliyor. Karışık tabak ve çok tabaklı sofra şu an Grok görsel modeliyle çözülüyor.
- **Eksik olan: kendi segmentasyon modelimiz.** Veri setinde maske etiketi yok, fotoğrafların çoğu tek yemek ve 256 piksel. Bunun için yol haritası aşağıda; hazır model ağırlıkları indirmek ve birkaç saatlik eğitim gerekiyor.

## 1. Kalori hesabı

### Yöntem

| Adım | Ne yapıyor | Sonuç |
|---|---|---|
| 1. Ayrıştırma | Her malzeme satırını miktar, birim, boy ve ada böler ("1,5 su bardağı ılık süt" → 1,5 · su bardağı · süt). Kural tabanlı; testlerle korunuyor (projede toplam 64 test) | 2.427.686 satır; %84,1'inde miktar okundu; 72.878 farklı ad |
| 2. Kanonik ad | En sık 6.000 ad Grok ile tek ada bağlandı ("tereyağ", "tereyagi" → "tereyağı"); eş anlamlılar birleştirildi | 813 kanonik malzeme; satırların %96,0'ı doğrudan, %2,7'si içerdiği bilinen malzeme üzerinden eşleşti |
| 3. Malzeme tablosu | Her malzeme için 100 g besin değeri ve ev ölçülerinin gramı (su bardağı, yemek kaşığı, adet, paket, demet...) | 607 malzeme. Besin değeri satırların %86,7'sinde TürKomp'tan, %8,8'inde iki kaynağın uyuştuğu değerden, %4,5'inde yalnızca model tahmininden |
| 4. Tarif kalorisi | Satır gramı × besin değeri, toplam ve kişi başı | Güven: yüksek 175.778 · orta 45.170 · düşük 36.485 |
| 5. Yemek kalorisi | Tarifler başlıktan yemek sınıfına bağlanır, pişmiş ağırlığa bölünüp ortanca alınır; TürKomp ve model tahminiyle karşılaştırılır | 96.773 tarif 128 sınıfa bağlandı |

Varsayımlar tek dosyada: `nefis/grams.py` (ölçü oranları, kızartma yağı, "aldığı kadar un") ve `nefis/dishes.py` (pişirme kayıp oranları).

Özel durumlar: satırda açık gram yazıyorsa ("1 paket krema (200 ml)") o kullanılır. Miktar yazılmamışsa malzemeye özgü varsayılan konur (satırların %14,9'u; çoğu tuz ve baharat). "Kızartmak için yağ"da yemeğe geçen pay, diğer malzemelerin ağırlığının %8'i sayılır. "Aldığı kadar un" 14.882 tarifte hamurun sıvı miktarından tahmin edildi ve o tarifler güven puanı kaybeder.

### Sağlama

**Sitelerin kendi kalorisiyle (porsiyon başına, 6.821 tarif):** hesabım ortanca olarak sitenin 1,26 katı; tariflerin %44'ü ±%33 içinde, %76'sı iki kat içinde. Fark kategoriye göre değişiyor:

| Kategori | Hesap / site (ortanca) |
|---|---:|
| Et yemeği | 1,04 |
| Çorba | 1,07 |
| Sütlü tatlı | 1,14 |
| Pilav | 1,16 |
| Sebze | 1,33 |
| Börek | 1,46 |
| Makarna | 1,49 |

Kişi başı tabakla yenen yemeklerde hesap siteyle tutuyor. Börek, kurabiye ve şerbetli tatlıda siteler çoğunlukla dilim ya da adet kalorisi verirken tarifteki sayı kişi sayısı; yani karşılaştırılan birim aynı değil. Sitelerin hesabı nasıl yaptığı da bilinmiyor, bu yüzden bu sağlama kesin bir doğruluk ölçüsü değil.

**TürKomp'un laboratuvar ölçümüyle (aynı yemek, 100 g):**

| Yemek | Tarif hesabı | TürKomp | Oran |
|---|---:|---:|---:|
| Kazandibi | 165 | 172 | 0,96 |
| Simit | 353 | 368 | 0,96 |
| Sütlaç | 126 | 136 | 0,93 |
| Baklava | 373 | 432 | 0,86 |
| Yaprak sarma | 142 | 184 | 0,78 |
| Lokum | 227 | 376 | 0,60 |
| Aşure | 209 | 93 | 2,25 |

Sütlü tatlı ve hamur işinde tutuyor. Lokum ve aşurede tutmuyor: lokum uzun kaynatmayla suyunu kaybediyor, aşure ise tarifte yazmayan bol suyla pişiyor. Bu yedi yemekte son değer olarak zaten TürKomp kullanılıyor. İlk denemede pişirme kayıplarını az tahmin etmiştim (değerler %15–25 düşük çıkıyordu); oranları pişirme verim bilgisine göre düzelttim, tablodaki sayılar düzeltilmiş hali.

**Model tahminiyle (128 yemek):** ortanca oran 0,95; 94 yemekte fark %20'nin altında, 7 yemekte 1,5 katın üstünde.

### Son değer nasıl seçiliyor

1. TürKomp'ta o yemeğin kendisi varsa TürKomp (43 yemek; çoğu meyve, sebze, temel ürün ve geleneksel tatlı).
2. Yoksa tarif hesabı, başka bir kaynakla %20 içinde tutuyorsa (100 yemek).
3. Tutmuyorsa üç kaynağın ortancası (15 yemek: 7'sinde model tahmini, 8'inde hazır tablo ortanca çıktı).
4. İki kaynak varsa ve tutmuyorsa ikisinin ortalaması (4 yemek).
5. Tarifi ve TürKomp kaydı olmayan 4 gıdada yalnızca model tahmini (çay, Türk kahvesi, mango, patlamış mısır).

Güven: TürKomp ya da üç kaynağın uyuşması "yüksek", iki kaynağın uyuşması "orta", gerisi "düşük".

Porsiyon ölçüleri ("1 kase = 250 g", "1 adet sarma = 25 g") Grok'un tahminidir; ayrı bir kaynakla doğrulanmadı. Tariflerdeki kişi başı miktar bu standart porsiyonlardan genelde büyük (pilav: tarifte kişi başı 271 g, standart porsiyon 180 g).

### Bilinen zayıflıklar

- Pişmiş ağırlık kaba bir modelle tahmin ediliyor (18 pişirme grubu, grup başına iki oran). Kızartma, patlıcan yemekleri ve uzun kaynayan tatlılarda hata büyük.
- Tarif → yemek eşlemesi başlıktan yapılıyor. Arkadaşının `dish_id` gruplaması bitince onunla değiştirilmeli.
- "Baklava" başlıklı tariflerin bir kısmı sütlü ya da pratik türler; klasik baklavadan hafif çıkıyor. Tarif nüfusu ile fotoğraftaki yemek her zaman aynı şey değil.

## 2. Eğitim veri seti (v1)

| | |
|---|---:|
| Toplam dosya (6 kaynak) | 292.400 |
| Birebir aynı dosyalar ayıklanınca | 117.044 |
| Yeniden boyutlanmış kopyalar da ayıklanınca | 104.556 |
| Kullanılan | 103.892 |
| Sınıf | 165 (77 Türk yemeği · 51 dünya mutfağı · 37 meyve, sebze, temel ürün) |
| Eğitim · doğrulama · test | 83.104 · 10.394 · 10.394 |
| Kutu etiketi olan | 48.044 |
| Sınıf başına fotoğraf (en az · ortanca · en çok) | 192 · 437 · 1.877 |

Dışlananlar: veri seti yazarlarının elle temizlerken attığı 451 görsel, iki farklı sınıfta birden geçen 180 görsel, 7 çok küçük görsel ve 100'den az görseli kalan "kraker" sınıfı.

Kopya tespiti: aynı md5, ya da algısal parmak izleri birbirine çok yakın (pHash farkı ≤ 6 bit ve dHash farkı ≤ 10 bit). Kaynaklar büyük ölçüde birbirinin kopyası çıktı: `dietapp`, `TurkishFood102` ve `alpsahin` aynı 256 piksellik görselleri içeriyor.

Kaliteyle ilgili bulgular:

- **Çözünürlük düşük.** Türk yemeği sınıflarının hemen hepsi 256×256, TurkishFoods-25 kökenliler yaklaşık 262×189. Telefon fotoğraflarıyla arada fark var.
- **Fotoğraflar tek yemek.** Kutuların çoğu neredeyse tüm kareyi kaplıyor. Maske etiketi hiç yok.
- **Bazı sınıflar gürültülü.** Yalnızca `alpsahin` setinde olan sınıflarda (pasta, peynir, mısır, kola) insanlı ve ilgisiz kareler var.
- **Genel ve özel sınıflar iç içe.** "Kebap (türü belirsiz)" ile "Adana kebap", "Börek" ile "Su böreği" ayrı sınıflar. Model genel sınıfı söylerse kullanıcı türü seçebiliyor.

Dosyalar: `data/dataset/v1/images.csv` (görsel, sınıf, bölüm, kutu), `classes.csv`, `excluded.csv`, `stats.json`. Tespit eğitimi için YOLO biçimi `data/dataset/v1/yolo/` altında (görseller kopyalanmadı, sabit bağlantı kuruldu). Kutusu olmayan 55.848 görsele tüm kareyi kaplayan zayıf kutu yazıldı; listesi `weak_boxes.txt`.

## 3. İlk model

Dondurulmuş SigLIP2 (ViT-B/16, 224 piksel) gömmeleri üzerinde doğrusal katman. Gövde bilgisayarda zaten vardı, bir şey indirilmedi. Fotoğrafların gömmelerini çıkarmak birkaç dakika, katmanın eğitimi 7 saniye sürdü.

| Test seti (10.394 fotoğraf, 165 sınıf) | |
|---|---:|
| İlk tahmin doğru | %93,4 |
| İlk üç tahminden biri doğru | %98,4 |
| İlk beş tahminden biri doğru | %99,0 |
| Türk yemekleri | %91,7 |
| Dünya mutfağı | %94,1 |
| Meyve, sebze, temel ürün | %94,9 |

En zayıf sınıflar: peynirli börek (%46, su böreğiyle karışıyor), şehriye çorbası (%71), mercimek çorbası (%72), tas kebabı (%73). Karışanlar görsel olarak neredeyse aynı ve kalorileri de yakın; bu yüzden kalori açısından hatanın bedeli düşük.

Bu ölçüm, eğitim verisiyle aynı kaynaktan gelen küçük ve tek yemekli fotoğraflarda. Gerçek telefon fotoğraflarında başarı daha düşük olacaktır; bunu ölçecek bir test seti henüz yok.

## 4. Arayüz

`python -m uvicorn app.server:app --port 8765` ile açılır. Dört bölüm:

- **Analiz:** fotoğraf yükle (sürükle, seç, yapıştır ya da telefonda çek). Yemekler numaralı kutularla işaretlenir; her biri için ad, porsiyon ölçüsü, miktar ve kalori. Ad ve porsiyon değiştirilebilir, yemek eklenip çıkarılabilir. Üstte toplam kalori ve makro dağılımı.
- **Yemekler:** 166 yemeklik katalog. Her yemekte değerin hangi kaynaktan geldiği, kaynakların karşılaştırması, tipik tarifin malzeme dökümü.
- **Tarifler:** 255.866 tarifte arama; her tarifin kalori dökümü satır satır.
- **Veri seti:** bu rapordaki sayıların canlı özeti.

Tanıma için üç seçenek var:

| Motor | Ne yapar | Süre |
|---|---|---|
| Grok (ayrıntılı) | Aynı tabaktaki farklı yemekleri ve sofradaki ayrı tabakları ayırır, gram tahmini verir | 10–100 sn |
| Grok (hızlı) | Aynısı, daha kaba; benzer çorbaları karıştırabiliyor | ~8 sn |
| Yerel model | Fotoğrafın tamamını tek yemek olarak sınıflar; internet gerekmez | 0,2 sn |

Grok seçildiğinde bulduğu her kutu yerel modele de sorulur; ikisi aynı fikirdeyse işaretlenir, değilse yerel modelin adayı tek tıkla seçilebilecek öneri olarak gösterilir. Yerel modelin Grok'u otomatik düzeltmesini kapattım: denemede pilav üstü kuru fasulyede kutular örtüştüğü için doğru etiketi yanlışa çevirdi.

Grok'un kutuları yaklaşık (%5–10 kaymalı) ve maske değil. Gram tahminleri kaba; kullanıcının porsiyonu düzeltmesi bekleniyor.

## 5. Birden çok yemek ve sofra: yol haritası

Bugün karışık tabak ve sofra Grok'a bağımlı. Kendi modelimiz için önerdiğim mimari iki aşamalı:

1. **Yemek bölgelerini bulan, sınıftan bağımsız segmentasyon.** Hazır ve açık maske veri setleri var (FoodSeg103: 7.118 görsel, malzeme düzeyinde maske). Bu aşama Türk yemeği bilmek zorunda değil.
2. **Her bölgeyi sınıflayan model.** Bu elimizde: yukarıdaki sınıflandırıcı, gövdesi de eğitilerek güçlendirilir.

Böylece maske öğrenmek için Türk yemeği maskesi gerekmiyor; elimizdeki 104 bin sınıf etiketi yetiyor.

Sıradaki işler:

| # | İş | Gerekli |
|---|---|---|
| 1 | Sınıflandırıcının gövdesini de eğitmek (ince ayar) | 2–3 saat ekran kartı |
| 2 | Tek yemekli fotoğraflara SAM ile otomatik maske üretmek, örneklemi gözle denetlemek | SAM 2.1 ağırlıkları (100–200 MB indirme; boyutu doğrulamadım), 2–3 saat |
| 3 | FoodSeg103 ile sınıftan bağımsız yemek segmentasyonu eğitmek | veri seti (1 GB dolayında indirme; boyutu ve lisansı indirmeden önce doğrulanmalı), birkaç saat |
| 4 | Tespit modeli: mozaik artırmayla tek yemekli fotoğraflardan çok tabaklı sahne öğretmek. Hat hazır ve denendi (`scripts/model/train_yolo_det.py`) | önceden eğitilmiş YOLO ağırlığı (yaklaşık 20 MB) |
| 5 | **Gerçek sofra fotoğrafı toplamak ve etiketlemek** (300–500 kare): modelin gerçekte ne kadar iyi olduğunu ölçmenin tek yolu | senin ve arkadaşının çekeceği fotoğraflar |
| 6 | Porsiyon: tabağı ölçek alarak maske alanından gram tahmini | tartılmış birkaç yüz örnek |

5. madde en kritik olanı: şu an hiçbir ölçümümüz gerçek telefon fotoğrafı üzerinde değil.

## 6. Grok kullanımı

103 çağrı; 706 bin girdi, 1,23 milyon çıktı tokenı (çoğu güçlü modelin düşünme payı). xAI'nin yanıtlarda bildirdiği tutar toplam 0,36 dolar; ancak `grok-4.7` çağrılarında tutar alanı sıfır geldi. Liste fiyatıyla hesaplarsam toplam yaklaşık 8,4 dolar eder. Gerçek faturayı xAI konsolundan kontrol etmek gerekir.

| İş | Çağrı | Model |
|---|---:|---|
| Malzeme adlarını kanonik ada bağlama | 62 | hızlı model + güçlü model (boş kalanlar, birleştirme) |
| Malzeme besin ve ölçü tablosu | 23 | grok-4.7 |
| Yemek porsiyonları ve tahminleri | 11 | grok-4.7 |
| Fotoğraf çözümleme denemeleri | 5 | ikisi de |
| İki modelin karşılaştırma denemesi | 2 | grok-4.3 ve grok-4.7 |

İki model yan yana denendi: ucuz olan (grok-4.3) ölçü gramlarının çoğunu boş bıraktı, bu yüzden tablo güçlü modelle dolduruldu. Bütün yanıtlar `data/processed/llm_cache/` altında; hesabı yeniden çalıştırmak yeniden ücret ödetmez.

## 7. Bu oturumda ortamda yapılan değişiklikler

- `pip` ile `pyarrow`, `fastapi` (0.119), `uvicorn`, `python-multipart` kuruldu. FastAPI'nin en yeni sürümü ortamdaki `opentelemetry-api` paketini yükseltmişti; onu eski sürümüne (1.42.1) döndürüp uyumlu bir FastAPI sürümü kurdum.
- Model ağırlığı indirilmedi; bilgisayardaki SigLIP2 kullanıldı.
- `C:\Windows\Fonts\arial.ttf` dosyasının bir kopyası ultralytics ayar klasörüne kondu (eğitim sırasında yazı tipi indirmesin diye).
