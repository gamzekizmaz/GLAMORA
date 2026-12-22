# 💍 Glamora

**Sanal Takı Deneme (Virtual Jewelry Try-On)**

Kamerayı aç, takıyı seç, üzerinde gör. Kolye, küpe, taç, hızma, alın takısı, yüzük ve bileklik; yüzünün ve elinin
hareketine göre yerinde kalır, büyür, küçülür ve döner.

![Takı kataloğu](assets/katalog.png)

## Hangi gerçek hayat sorununu çözüyor?

İnternetten takı alan biri, ürünün üzerinde nasıl duracağını görmeden karar veriyor. Bu da
kararsızlığa ve iadeye yol açıyor; mağazaya gidip denemek ise zaman alıyor. Bu uygulama bir takı
mağazasının web sitesine ya da mağazadaki bir ekrana konabilecek **sanal deneme aynası**dır.
Mağaza beyaz zeminde çektiği ürün fotoğrafını yükler, sistem arka planı kendisi temizler ve
takı hemen denenebilir hale gelir.

## Özellikler

| Özellik | Açıklama |
|---|---|
| 🎥 Canlı kamera | Saniyede ~20-30 kare, takılar hareketi takip eder, titreme yumuşatılır |
| 📷 Fotoğraf ile deneme | Streamlit arayüzünde kamera ile çek ya da fotoğraf yükle, önce/sonra karşılaştır, indir |
| 💎 7 takı türü, 22 model | Kolye (5), küpe (5), yüzük (4), bileklik (3), taç (2), hızma (2), alın takısı |
| 🎨 Metal rengi | Orijinal / Altın / Rose gold / Gümüş (HSV renk uzayında) |
| 💍 Parmak seçimi | Yüzük; yüzük, orta, işaret ya da serçe parmağa takılabilir |
| 🛍️ Kendi takını ekle | Beyaz zeminli ürün fotoğrafından otomatik saydam PNG (eşikleme + morfoloji + kontur) |
| 🔬 Ara adımlar | Noktalar, ölçekleme, döndürme ve alfa maskesi adım adım gösterilir (sunum için) |

## Nasıl çalışıyor?

```
Kamera karesi (BGR)
   │  cv2.flip (ayna)  →  cv2.cvtColor BGR→RGB
   ▼
MediaPipe (yapay zekâ)            yüz: 478 nokta, el: 21 nokta
   │
   ▼
Geometri (src/tryon.py)           yer = nokta + yön × oran
   │                              boyut = yüz/el genişliği × oran
   │                              açı = arctan2 (göz çizgisi / parmak yönü)
   ▼
Klasik görüntü işleme (src/overlay.py)
   cv2.resize → getRotationMatrix2D + warpAffine → HSV renk → NumPy slicing ile ROI
   → alfa karışım:  sonuç = α·takı + (1−α)·arka plan
   ▼
Sonuç karesi
```

## Kurulum ve çalıştırma

Gerekenler: [Anaconda](https://www.anaconda.com/download) ve internet (ilk kurulum için).
Proje klasöründe **Anaconda Prompt** açıp:

```bash
conda env create -f environment.yml     # ilk sefer, 5-10 dk
conda activate sanal-taki

streamlit run app.py --server.port 8502 # arayüz → http://localhost:8502
python canli_kamera.py                  # canlı kamera penceresi
pytest -v                               # testler
```

Jupyter defteri ile adım adım çalıştırmak için:

```bash
pip install notebook matplotlib
jupyter notebook Taki_Deneme.ipynb      # Run → Run All Cells
```

> Not: `mediapipe`, `opencv-contrib-python` paketini getirir. Aynı ortamda `opencv-python` da
> varsa ikisi çakışabilir; tek birini kullanın.

### Canlı kamera tuşları
`1` kolye · `2` küpe · `3` taç · `4` yüzük · `5` bileklik · `6` hızma · `7` alın takısı
(her basış sıradaki modele geçer, sonra kapatır) · `p` parmak · `r` renk · `n` noktaları göster · `s` ekran görüntüsü kaydet (`outputs/`) · `q` çıkış

Kamera açılmazsa: *Ayarlar > Gizlilik ve güvenlik > Kamera > Masaüstü uygulamalarının kameranıza erişmesine izin ver*
açık olmalı; kamerayı kullanan başka programlar (Zoom, Teams) kapatılmalı.

## Klasör yapısı

```
GLAMORA/
├── app.py                  Streamlit arayüzü (5 sayfa, Türkçe)
├── canli_kamera.py         OpenCV penceresinde canlı deneme
├── Taki_Deneme.ipynb       Jupyter defteri (adım adım)
├── src/
│   ├── config.py           bütün oranlar ve nokta numaraları
│   ├── landmarks.py        MediaPipe yüz/el noktaları + titreme yumuşatma
│   ├── overlay.py          ölçekleme, döndürme, renk, alfa karışım, arka plan silme
│   ├── tryon.py            her takının yeri, boyutu, açısı
│   └── catalog.py          takı listesi ve tutturma noktaları
├── scripts/
│   ├── make_jewelry.py     takı görsellerini OpenCV ile çizer
│   ├── make_catalog_image.py
│   └── smoke_app.py        CI: arayüz sayfaları açılıyor mu?
├── assets/jewelry/         saydam takı PNG'leri
├── models/                 MediaPipe .task modelleri (yüz 3.7 MB, el 7.8 MB)
├── tests/                  pytest testleri
└── .github/workflows/ci.yml  GitHub Actions
```

## CI/CD (GitHub Actions)

Her `git push` sonrası `.github/workflows/ci.yml` çalışır:
1. Windows ve Ubuntu (GitHub sunucusu) üzerinde Python 3.11 kurar,
2. paketleri yükler,
3. takı görsellerini koddan yeniden üretir,
4. `pytest` ile testleri çalıştırır,
5. Streamlit arayüzünün bütün sayfalarının hatasız açıldığını kontrol eder.

Sonuç GitHub'da **Actions** sekmesinde yeşil ✓ ya da kırmızı ✗ olarak görünür.

## Sınırlar (dürüst değerlendirme)

- Takılar 2 boyutlu resimdir; baş çok yana dönünce (profil) küpe ve kolye gerçekçiliği azalır.
- Saç ya da el takının önüne geçerse takı yine de üstte çizilir (örtüşme/occlusion hesabı yok).
- Kulak memesi modelde ayrı bir nokta olmadığı için yüz kenarı noktasından tahmin ediliyor.
- Kötü ışıkta MediaPipe yüzü/eli bulamayabilir; uygulama bunu ekranda uyarı olarak yazar.

## Kaynaklar

- MediaPipe Face Landmarker ve Hand Landmarker (Google, Apache 2.0): https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- OpenCV belgeleri: https://docs.opencv.org/
- Takı görselleri bu projede OpenCV ile çizilmiştir (telif sorunu yok).
