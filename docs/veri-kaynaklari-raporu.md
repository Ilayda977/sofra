# Türk yemekleri: veri kaynakları araştırması

Tarih: 29 Kasım 2026. Kapsam: tarif, yemek fotoğrafı ve kalori/besin değeri veri setleri. Hepsi indirildi, içlerine bakıldı ve birbirine bağlandı. Arkadaşının `turkish-recipes-175K` pipeline'ına dokunulmadı; bu çalışma onun yanında duran tamamlayıcı kısım.

## Sonuç

- **Scraping'e gerek yok.** Hazır setler yeterli: 9 tarif seti, 6 fotoğraf seti, 6 besin değeri kaynağı indirildi. nefisyemektarifleri.com otomatik istekleri zaten Cloudflare ile engelliyor; engeli aşmaya çalışmadım.
- **Tarif tarafı 175K ile sınırlı değil.** İki başka setten 175K'da olmayan **82.458 tarif** daha ayıkladım (aynı şemada, tek dosya). Birleşik toplam 256.121 benzersiz tarif.
- **Fotoğraf tarafı hazır.** 6 setten 166 farklı sınıf çıktı: 75 Türk yemeği, 51 dünya mutfağı, 40 meyve/sebze/temel ürün. En iyi tek set TurkishDine (117 sınıf, 78.879 foto, CC BY 4.0).
- **Kalori tarafı en zayıf halka.** 175K'da kalori bilgisi tariflerin yalnızca %4,2'sinde var (7.323 tarif). TürKomp (645 gıda, resmi) malzeme bazında güvenilir; hazır yemek kalorileri için bulduğum tablo ise doğrulanmamış.
- **Asıl zor kısım porsiyon.** İki kalori kaynağını karşılaştırdığımda 79 sınıfın 39'u ±%33 içinde tutuyor; 2 kattan fazla sapan 16 sınıfın neredeyse hepsi "1 adet" ile "1 porsiyon" tanım farkından kaynaklanıyor. Fotoğraftan gram tahmini için Türk yemeklerine özel etiketli bir veri seti bulamadım.

## Ürettiğim dosyalar

| Dosya | Ne |
|---|---|
| `data/processed/dish_master.csv` | **Ana tablo.** 166 foto sınıfının her biri için: kaç foto var, 175K'da kaç tarifi var, nefis'te kaç kez geçiyor, porsiyon başı kcal (tariflerden medyan + hazır tablo + TürKomp) |
| `data/processed/recipes_extra_not_in_175k.jsonl` | 175K'da olmayan 82.458 tarif, 175K ile aynı alanlarda (+ kaynak, lisans, URL, puan) |
| `data/processed/recipe_dataset_overlap.csv` | Tarif setlerinin 175K ile örtüşme oranları |
| `data/processed/images/class_inventory.csv` | Sınıf başına hangi sette kaç foto |
| `data/processed/images/classes_by_dataset.csv` | Aynısının ham hali (set, alt-set, ham sınıf adı) |
| `data/processed/nutrition/turkomp_foods.csv` | TürKomp 645 gıda: 100 g başına kcal, protein, yağ, karbonhidrat, lif, su, tuz |
| `data/processed/nutrition/dish_calories_curated.csv` | 899 hazır yemek: kcal/100 g + porsiyon gramı + kcal/porsiyon |
| `data/processed/nutrition/recipe_calories_175k.csv` | 175K'daki kalorili 7.323 tarif (porsiyon başı kcal, 959'unda tam makro) |
| `data/processed/nutrition/ingredients_tr_en.csv` | 798 malzeme, Türkçe/İngilizce ad + 100 g besin değeri |
| `data/processed/nutrition/foods_generic_467.csv` | 467 temel gıda, 100 g başına |

Betikler `scripts/` altında, hepsi tekrar çalıştırılabilir (`python -I scripts/<ad>.py`). Ham veri `data/raw/` altında (yaklaşık 20 GB; `data/raw/_zips/` silinirse 7 GB azalır), repoya girmemeli.

## Tarif veri setleri

| Set | Satır | Lisans | 175K'da zaten olan | Değerlendirme |
|---|---:|---|---:|---|
| [mmkocak/turkish-recipes-175K](https://huggingface.co/datasets/mmkocak/turkish-recipes-175K) | 174.975 | Apache-2.0 | — | Ana set. Kişi sayısı %99 dolu, kalori %4,2. 396 kategori. Başlıkların %33,9'u tekrar ediyor |
| [AnIl-c/yemek_tarifleri](https://huggingface.co/datasets/AnIl-c/yemek_tarifleri) | 101.993 | CC BY-NC 4.0 | %27 | nefisyemektarifleri.com. Puan, oy sayısı, URL var. **53.323 yeni tarif.** %20'sinde yapılış boş |
| [Ethosoft/Turkish-Recipe-Corpus](https://huggingface.co/datasets/Ethosoft/Turkish-Recipe-Corpus) | 74.768 | CC BY 4.0 | %50 | 12 kategori etiketi var. **29.135 yeni tarif** |
| [ezgicinkilic (Kaggle)](https://www.kaggle.com/datasets/ezgicinkilic/turkish-recipe-sharing-platform-dataset) | 800.140 | CC BY-NC 4.0 | — | Sadece başlık + kategori/alt kategori (68 sınıf) + URL. Malzeme yok. Popülerlik ve kategori doğrulaması için |
| [Uunan/turkish-cuisine-qa_raw](https://huggingface.co/datasets/Uunan/turkish-cuisine-qa_raw) | 2.714 | CC BY-NC 4.0 | — | Kültür Portalı kaynaklı yöresel yemekler, il bilgisiyle. 1.101 yemek adı 175K'da hiç yok |
| [104bit](https://huggingface.co/datasets/104bit/turkish-recipe-dataset) / [bit104 (Kaggle)](https://www.kaggle.com/datasets/bit104/turkish-recipes-structured) | 3.320 | MIT | %99 | Malzemeler {isim, miktar, birim} olarak ayrıştırılmış (LLM ile). **Regex ayrıştırıcıyı test etmek için hazır karşılaştırma seti** |
| [mehmetuslu (Kaggle)](https://www.kaggle.com/datasets/mehmetuslu/food-recipe-and-dataset-with-nutritional-values) | 685 tarif + 866 malzeme | EU ODP | %99 | Değeri malzeme tablosunda: TR/EN ad + 100 g besin değeri |
| [SedatAl/Turkish_Recipe_v3](https://huggingface.co/datasets/SedatAl/Turkish_Recipe_v3) | 25.496 | belirtilmemiş | %98 | 175K'nın alt kümesi, ek değer yok |
| [mertbozkurt/turkish-recipe](https://huggingface.co/datasets/mertbozkurt/turkish-recipe) | 5.252 | MIT | %99 (başlık) | 175K'nın alt kümesi, ek değer yok |

İndirmediklerim: `habanoz/yemek_tarif_24k_raw` (ham HTML, 196 MB), `nypgd/nefis-yemek-tarifleri-dataset` (996 satır, sohbet formatı; indirdim ama kullanmadım), birkaç 1–40 satırlık deneme seti.

**Ek tarif dosyası nasıl üretildi:** başlık + ilk 3 malzeme normalize edilip anahtar yapıldı; 175K'da ya da önceki kaynakta olan, 3'ten az malzemesi olan, yapılışı olmayan tarifler elendi.

| Kaynak | Toplam | Eklendi | Zaten var | <3 malzeme | Yapılış yok |
|---|---:|---:|---:|---:|---:|
| AnIl-c | 101.993 | 53.323 | 27.558 | 740 | 20.372 |
| Ethosoft | 74.768 | 29.135 | 40.982 | 4.649 | 2 |

Bu dosyada kişi sayısı alanı boş (kaynaklarda yok), yani kişi başı miktar hesabına doğrudan girmez; yemek adı gruplaması ve malzeme profili için işe yarar.

## Fotoğraf veri setleri

| Set | Sınıf | Foto | Lisans | Not |
|---|---:|---:|---|---|
| [TurkishDine (Kaggle pulfic)](https://www.kaggle.com/datasets/pulfic/turkishfood) | 117 | 78.879 | CC BY 4.0 | **En kullanışlı tek set.** TurkishCuisineNet + Food-101'den derlenmiş, sınıf başına en az 300 foto |
| [TurkishCuisineNet (Kaggle bingolo)](https://www.kaggle.com/datasets/bingolo/turkishcuisinenet) | 102 (+15, 25, 4'lük alt setler) | 46.116 (ana alt set) | CC BY 4.0 | Yayınlı çalışma (Bingöl 2025). Elle temizlenmiş kopyaları da içinde |
| [Turkish Food (Kaggle dietapp)](https://www.kaggle.com/datasets/dietapp/turkish-food) | 102 | 46.116 | belirtilmemiş | TurkishFood102 ile aynı foto sayısı; büyük olasılıkla onun özgün kaynağı |
| [TurkishFoods-25 (HF)](https://huggingface.co/datasets/yunusserhat/TurkishFoods-25) | 25 | 11.461 | Apache-2.0 | Akademik kıyaslama seti (TürkSofrası) |
| [TurkishFoods-15 (HF)](https://huggingface.co/datasets/yunusserhat/TurkishFoods-15) | 15 | 7.411 | Apache-2.0 | Aynı ailenin küçüğü |
| [alpsahin/Turkish-Food-Dataset-Combined (HF)](https://huggingface.co/datasets/alpsahin/Turkish-Food-Dataset-Combined) | 125 | 60.690 | belirtilmemiş | **Kutu (bbox) etiketli tek set**: bir tabakta birden çok yemek tespiti için. Görseller 256×256. 75 Türk yemeği sınıfının 68'i bunda var |

102 sınıflı setlerde yemeklerin yanında meyve, sebze ve içecek sınıfları da var (elma, karpuz, ayran, çay, ekmek...). Roboflow Universe'te birkaç küçük Türk yemeği tespit projesi daha görünüyor (ör. "Türk-15"); içerikleri belirsiz olduğu için indirmedim.

Birleşik envanter: **166 sınıf**. 75 Türk yemeği sınıfının 73'ünde 175K'da en az 20 tarif var, yani foto sınıfı ile tarif tarafı neredeyse tamamen örtüşüyor. Kalori tarafında 166 sınıfın 162'si için en az bir kaynak bulundu (eksikler: hot dog, cannoli, Yunan salatası, meyve suyu).

## Kalori / besin değeri kaynakları

| Kaynak | İçerik | Güven | Not |
|---|---|---|---|
| [TürKomp](https://turkomp.tarimorman.gov.tr/) (Tarım ve Orman Bakanlığı) | 645 gıda, 66 bileşen; 122'si geleneksel gıda (baklava, döner, aşure, kazandibi...) | Yüksek (resmi, laboratuvar ölçümü) | Resmi sitede toplu indirme yok. [GitHub'daki hazır kopyadan](https://github.com/serdarildercaglar/turkomp-gida-veritabani) aldım; o repoda lisans belirtilmemiş, verinin sahibi Bakanlık |
| [MYusufTOSUN/kalori](https://github.com/MYusufTOSUN/kalori) | 899 hazır yemek, kcal/100 g + porsiyon gramları | **Doğrulanmamış** | Elle/otomatik derlenmiş, kaynağı gösterilmemiş, repoda lisans yok. Başlangıç tahmini olarak kullanılabilir, doğruluk iddiası taşımaz |
| 175K'nın kendi kalori alanı | 7.323 tarif, porsiyon başı kcal | Orta | Sitelerin kendi hesabı; porsiyon tanımı tariften tarife değişiyor |
| [berkebykkpr (Kaggle)](https://www.kaggle.com/datasets/berkebykkpr/yemek-veri-tabani) | 467 temel gıda, 100 g başına | Belirsiz | MIT, kaynak belirtilmemiş |
| [USDA FoodData Central SR Legacy](https://fdc.nal.usda.gov/) | ~7.800 gıda, porsiyon tablolarıyla | Yüksek | Kamu malı. İndirildi, henüz işlenmedi. TürKomp'ta olmayan malzemeler için yedek |
| [Türkiye'de fast food (Kaggle)](https://www.kaggle.com/datasets/furkanenesdavarciolu/fast-food-menu-prices-and-nutrition-in-turkey-2026) | 8 zincirden 316 ürün | Yüksek (zincirlerin resmi tabloları) | CC BY-SA |

İşlenmemiş ama önemli: [TÜBER 2022](https://hsgm.saglik.gov.tr/media/attachments/2025/05/12/turkiye-beslenme-rehberi-2022.pdf) (Sağlık Bakanlığı beslenme rehberi, resmi porsiyon ölçüleri PDF içinde).

## Bulgular

**Kalori kaynakları birbirini ne kadar tutuyor?** Hem tariflerden (en az 5 kalorili tarif) hem hazır tablodan değeri olan 79 sınıfı karşılaştırdım. Medyan oran 1,18; 39 sınıf ±%33 içinde; 16 sınıf 2 kattan fazla sapıyor. Sapanlar: yaprak sarma (tarif 315 kcal/porsiyon, tablo 32 kcal/adet), lokum, mercimek köftesi, lahana sarması, midye, tavuk kanat. Yani fark kalori yoğunluğunda değil, **porsiyonun ne olduğunda**. Uygulama tarafında "adet mi porsiyon mu" seçimi her yemek için ayrıca tanımlanmalı.

**Tariflerden doğrudan kalori çıkmaz.** 175K'da kalori alanı %4,2 dolu. Geri kalanı için yol: malzeme → gram → TürKomp'tan kcal → kişi sayısına böl. Ev ölçülerinin gram karşılığında kaynaklar tutarsız (1 su bardağı un için 100–140 g, şeker için 160–200 g arası değerler dolaşıyor); tek bir çevirme tablosu seçip sabitlemek gerekecek.

**Fotoğraftan porsiyon:** Türk yemekleri için gram etiketli açık veri seti yok. Genel amaçlı olarak [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) var (5.000 tabak, tartılmış). Pratik başlangıç: model yemeği tanır, kullanıcı porsiyonu seçer (yarım / 1 / 1,5 porsiyon ya da adet).

## Lisans ve riskler

- **Ticari kullanım düşünülüyorsa** CC BY-NC setler (AnIl-c, ezgicinkilic, Uunan) sorun çıkarır. Ek tarif dosyasında her satırda `license` alanı var; AnIl-c kaynaklı 53.323 satır ayrı süzülebilir.
- Lisansı belirtilmemiş setler (dietapp, alpsahin, SedatAl, iki GitHub reposu) için kullanım hakkı açık değil. TurkishDine ve TurkishCuisineNet CC BY 4.0 olduğundan foto tarafında bunlara ihtiyaç kalmıyor; istisna alpsahin'in kutu etiketleri.
- Tüm tarif setleri sonuçta tarif sitelerinden toplanmış içerik. Veri seti lisansı, sitenin kendi içerik haklarını ortadan kaldırmaz.
- `dish_master.csv`'deki tarif eşleşmeleri başlıkta ifade aramasıyla yapıldı, yaklaşık göstergedir ("börek" 7.681 tarifle eşleşir ama hepsi aynı yemek değil). Kesin eşleşme arkadaşının `dish_id` gruplaması bitince onunla yapılmalı.

## Sonraki adımlar

1. Arkadaşının pipeline'ına `recipes_extra_not_in_175k.jsonl` ikinci girdi olarak verilebilir (+82 bin tarif), `bit104` seti de malzeme ayrıştırıcısının doğruluk testi olarak.
2. Tanınacak yemek listesini sabitle: `dish_master.csv`'deki 75 Türk yemeği iyi bir ilk sürüm.
3. Malzeme → gram çevirme tablosu + TürKomp eşlemesi ile kalori hesabı; `dish_master`'daki değerler bunun sağlaması olarak kullanılır.
4. Her yemek için porsiyon tanımı (adet / kase / porsiyon ve gramı).
