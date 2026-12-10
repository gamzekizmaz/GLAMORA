# Teknik Açıklama: Hangi ders konusu nerede kullanıldı?

Bu belge sunumda "bunu nerede kullandın?" sorusuna doğrudan dosya ve satır göstererek
cevap verebilmen için yazıldı.

## 1. Ders konuları ve projedeki yeri

| Ders konusu | Nerede | Ne işe yarıyor |
|---|---|---|
| Görüntüyü okuma, `imdecode` | `app.py` → `decode()` | Yüklenen fotoğraf baytlarını NumPy dizisine çevirir |
| BGR / RGB / BGRA / HSV dönüşümü | `landmarks.py` → `detect()`, `overlay.py` → `recolor()`, `app.py` → `to_rgb()` | OpenCV BGR saklar, MediaPipe ve Streamlit RGB ister; renk değişimi HSV'de yapılır |
| Ayna çevirme `cv2.flip` | `canli_kamera.py` | Kullanıcı kendini aynada görür gibi görür |
| Yeniden boyutlandırma `cv2.resize` | `overlay.py` → `resize_to_width()` | Takıyı yüz/el ölçüsüne göre büyütür/küçültür (küçültürken INTER_AREA, büyütürken INTER_LINEAR) |
| Afin dönüşüm / döndürme | `overlay.py` → `rotate_with_anchor()` | `getRotationMatrix2D` + `warpAffine`; tuvali büyütüp köşelerin kesilmesini önler |
| NumPy slicing (ROI) | `overlay.py` → `alpha_blend()`, `crop_to_content()` | Takının konacağı bölgeyi keser; görüntü dışına taşan kısmı kırpar |
| Maskeleme / alfa kanalı | `overlay.py` → `alpha_blend()` | `sonuç = α·takı + (1−α)·arka plan` |
| Eşikleme `cv2.threshold` | `overlay.py` → `remove_background()` | Beyaz zemini (açık pikseller) takıdan ayırır (`THRESH_BINARY_INV`) |
| Morfoloji `morphologyEx` | `overlay.py` → `remove_background()` | AÇMA: küçük lekeleri siler; KAPAMA: takının içindeki küçük delikleri kapatır |
| Kontur `findContours`, `contourArea`, `drawContours` | `overlay.py` → `remove_background()` | Toz/gürültü gibi küçük parçaları eler |
| Sınır kutusu `boundingRect`, `findNonZero` | `overlay.py` → `crop_to_content()` | Saydam boş kenarları atıp takıyı sıkı kırpar |
| Gauss bulanıklaştırma | `overlay.py` → `remove_background()`, `add_shadow()` | Maske kenarını yumuşatır, gölge üretir |
| Çizim fonksiyonları | `scripts/make_jewelry.py` | `circle`, `ellipse`, `fillPoly`, `line` ile takılar çizildi |
| CNN (vize sonrası) | `landmarks.py` (MediaPipe) | Yüz ve el noktalarını bulan önceden eğitilmiş derin ağlar |

## 2. Yapay zekâ kısmı: MediaPipe

- **FaceLandmarker:** Önce yüzü bulan küçük bir dedektör (BlazeFace), sonra yüz bölgesinde
  478 noktayı (3B) tahmin eden bir CNN. Çıktı 0..1 arasında normalize koordinat.
- **HandLandmarker:** Önce avuç içi dedektörü, sonra elde 21 nokta tahmin eden CNN.
- **IMAGE / VIDEO modu:** Fotoğrafta her kare bağımsız işlenir. Canlı kamerada VIDEO modu
  önceki karedeki konumu kullanarak takip eder; daha hızlı ve daha az titrek.
- Modeller `.task` dosyası olarak `models/` klasöründe. Bu projede model **eğitilmedi**;
  hazır model kullanıldı (transfer / hazır model kullanımı). Eğitim bizim problemimiz değil:
  bizim problemimiz takıyı doğru yere oturtmak.

### Kullanılan noktalar
| Nokta | Numara | Kullanım |
|---|---|---|
| Göz dış köşeleri | 33, 263 | Baş eğikliği (açı) |
| Burun ucu, burun kanadı | 4, 48 | Hızma yeri |
| Alın üstü / çene altı | 10, 152 | Yüz boyu, "aşağı" yönü, kolye ve taç yeri |
| Yüz kenarları | 234, 454 | Yüz genişliği, kulak memesi tahmini |
| Çene hattı | 172, 397 | Küpe için aşağı inme sınırı |
| El: bilek | 0 | Bileklik yeri |
| El: parmak kökleri | 5, 9, 13, 17 | El genişliği, yüzük genişliği |
| El: ikinci boğumlar | 6, 10, 14, 18 | Parmak yönü (yüzük açısı) |

## 3. Geometri: yer, boyut, açı

- **Uzaklık:** `√(dx² + dy²)` → yüz genişliği, parmak kalınlığı.
- **Açı:** `θ = −atan2(dy, dx)`. Eksi işaret: görüntüde y ekseni aşağı doğru büyür,
  ama `getRotationMatrix2D` pozitif açıyı saat yönünün tersine döndürür.
- **Yüzük:** Parmak yönüne dik durmalı, bu yüzden `parmak açısı − 90°`.
- **Yön vektörü:** `aşağı = (çene − alın) / |çene − alın|`. Kolye: `çene + aşağı × yüz boyu × 0.14`.
  Baş eğilince bu vektör de eğilir, kolye de onunla gelir.
- **Tutturma noktası (anchor):** Her takıda vücuda değen nokta farklı: kolyede üst orta, tacın
  alt ortası, yüzükte merkez. Döndürmeden sonra bu noktanın yeni yeri aynı afin matrisle
  hesaplanır (`M @ [x, y, 1]`).

## 4. Canlı kamerada titreme

Model her karede noktaları birkaç piksel farklı bulur; takı titrer. Çözüm üstel hareketli ortalama:

```
yeni = 0.5 × ölçüm + 0.5 × önceki
```

Küçük katsayı daha yumuşak ama daha gecikmeli hareket demek. (`config.SMOOTHING_ALPHA`)

## 5. Hocanın sorabileceği sorular

**S: Neden derin öğrenmeyi sıfırdan eğitmedin?**
C: Yüz/el noktası bulmak için yüz binlerce etiketli görüntü gerekir. Google'ın açık kaynak
modeli zaten bu iş için eğitilmiş. Bizim katkımız bu noktalardan takının yerini, boyutunu ve
açısını hesaplayıp klasik görüntü işlemeyle bindirmek. Gerçek ürünlerde de böyle yapılır.

**S: Alfa karışım nedir?**
C: PNG'nin 4. kanalı (α) her pikselin ne kadar opak olduğunu söyler. α=1 ise takı pikseli,
α=0 ise arka plan görünür, arada ise karışır. Kenarların yumuşak görünmesini sağlar.

**S: Takı görüntünün dışına taşarsa ne oluyor?**
C: `alpha_blend` içinde kare ile takının kesişim bölgesini hesaplıyorum ve sadece o kısmı
NumPy slicing ile karıştırıyorum. Testi var: `test_alpha_blend_partially_outside`.

**S: Döndürünce köşeler neden kesilmiyor?**
C: Döndürülmüş dikdörtgenin yeni sınır kutusunu (`w·cos + h·sin`) hesaplayıp tuvali büyütüyorum
ve matrisin öteleme kısmını buna göre kaydırıyorum.

**S: Arka plan temizlemede neden morfoloji kullandın?**
C: Eşikleme sonrası tozdan küçük beyaz noktalar (açma ile silinir) ve takının parlayan
yerlerinde küçük delikler (kapama ile kapanır) kalıyor.

**S: Rengi neden HSV'de değiştiriyorsun?**
C: HSV'de renk tonu tek kanalda (H). Parlaklığa (V) dokunmadan tonu değiştirince parlama ve
gölgeler korunuyor. BGR'de üç kanal birlikte değiştiği için bu zor.

**S: Neden BGR'den RGB'ye çeviriyorsun?**
C: OpenCV görüntüyü BGR sırasında okur, MediaPipe ve Streamlit RGB bekler. Çevirmezsek
kırmızı ile mavi yer değiştirir ve model daha kötü sonuç verir.

**S: Modelin doğruluğu ne kadar?**
C: Bu projede bir sınıflandırma doğruluğu yok; MediaPipe'ın kendi yayınladığı değerler
geçerli. Bizim testlerimiz geometrinin doğru olduğunu (kolye çenenin altında mı, yüzük parmağa
dik mi, takı kenardan taşınca çöküyor mu) sahte noktalarla kontrol ediyor.

**S: CI/CD ne yapıyor?**
C: Her push'ta GitHub Actions üç işletim sisteminde paketleri kurar, takı görsellerini yeniden
üretir, `pytest` testlerini ve arayüzün açılış testini çalıştırır. Bir şey bozulursa kırmızı
görünür ve hangi testin bozulduğu yazar.
