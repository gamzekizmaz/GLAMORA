# 💍 Glamora: Sanal Takı Deneme (Virtual Jewelry Try-On)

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

Ayrıntılı anlatım ve hocanın sorabileceği sorular: [docs/teknik_aciklama.md](docs/teknik_aciklama.md)
Sunum akışı: [docs/sunum_rehberi.md](docs/sunum_rehberi.md)

## Kurulum ve çalıştırma

### En kolay yol (çift tıkla)
- Arayüz: `Baslat_Windows.bat` · Canlı kamera: `Canli_Kamera_Windows.bat`

Başlatıcı Anaconda'yı bulur, ortam yoksa kurar ve tarayıcıda `http://localhost:8502` adresini açar.

### Jupyter defteri (terminalsiz)
- `Jupyter_Ac_Windows.bat` dosyasına çift tıklayın.
- Tarayıcıda `Taki_Deneme.ipynb` açılır. Menüden **Run → Run All Cells** seçin.
- Klasöre `foto.jpg` koyarsanız o kullanılır, koymazsanız kameradan fotoğraf çekilir.
- Açılan siyah pencereyi Jupyter kullanılırken kapatmayın.

### Elle (Anaconda)
```bash
conda env create -f environment.yml
conda activate sanal-taki
streamlit run app.py          # arayüz
python canli_kamera.py        # canlı kamera penceresi
pytest -v                     # testler
```

### Elle (pip)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

> Not: `mediapipe`, `opencv-contrib-python` paketini getirir. Aynı ortamda `opencv-python` da
> varsa ikisi çakışabilir; tek birini kullanın.

### Canlı kamera tuşları
`1` kolye · `2` küpe · `3` taç · `4` yüzük · `5` bileklik · `6` hızma · `7` alın takısı
(her basış sıradaki modele geçer, sonra kapatır) · `p` parmak · `r` renk · `n` noktaları göster · `s` ekran görüntüsü kaydet (`outputs/`) · `q` çıkış

Uygulama her zaman bilgisayarın kendi (varsayılan) kamerasını açar.

### Windows bilgisayara kurulum (sunum bilgisayarı)
1. Projeyi al: GitHub'dan **Code > Download ZIP** ile indirip klasöre çıkar (ya da `git clone`).
2. [Anaconda](https://www.anaconda.com/download) kur (kurulumda "Just Me" seç, varsayılan klasör kalsın).
3. Klasördeki `Baslat_Windows.bat` dosyasına çift tıkla. İlk sefer ortamı kurar (5-10 dk, internet gerekir),
   sonra tarayıcıda `http://localhost:8502` açılır.
4. Canlı kamera: `Canli_Kamera_Windows.bat`. Kamera açılmazsa *Ayarlar > Gizlilik ve güvenlik > Kamera >
   Masaüstü uygulamalarının kameranıza erişmesine izin ver* açık olmalı; Teams/Zoom gibi kamerayı kullanan
   programları kapat.
5. Windows SmartScreen uyarısı çıkarsa *Ek bilgi > Yine de çalıştır*.

## Klasör yapısı

```
sanal-taki-deneme/
├── app.py                  Streamlit arayüzü (5 sayfa, Türkçe)
├── canli_kamera.py         OpenCV penceresinde canlı deneme
├── Taki_Deneme.ipynb       Jupyter defteri (adım adım, terminalsiz)
├── *.bat                   çift tıklamalı başlatıcılar (arayüz, kamera, Jupyter)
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
├── docs/                   teknik açıklama ve sunum rehberi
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
