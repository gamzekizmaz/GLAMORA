# Sunum Rehberi (yaklaşık 8-10 dakika)

## Hazırlık (sunumdan önce)
1. Windows'ta `Baslat_Windows.bat` dosyasını bir kez çalıştır: ortam kurulsun (ilk sefer birkaç dakika).
2. Kamerayı dene: `Canli_Kamera_Windows.bat`.
3. Işığı yüzüne önden gelecek şekilde ayarla (arkadan pencere ışığı yüz bulmayı zorlaştırır).
4. GitHub sayfasında **Actions** sekmesinde son çalışmanın yeşil olduğunu kontrol et.

## Akış

1. **Sorun (1 dk):** "İnternetten takı alırken üzerimde nasıl duracağını göremiyorum; bu iade ve
   kararsızlık demek."
2. **Canlı demo (2-3 dk):** Canlı kamerayı aç. `1` kolye, `2` küpe, `4` yüzük, `6` hızma, `7` alın takısı. Başını eğ: takılar
   döner. Elini yaklaştır/uzaklaştır: yüzük büyür/küçülür. `r` ile rengi değiştir. `n` ile noktaları
   göster: "Yapay zekâ bu noktaları buluyor, gerisini ben hesaplıyorum."
3. **Nasıl çalışıyor (2-3 dk):** Streamlit'te **💎 Takı Dene** sayfasında bir fotoğraf çek, "Ara adımları
   göster"i aç: noktalar → resize → döndürme → alfa maskesi. Formülü göster.
4. **Klasik görüntü işleme (1-2 dk):** **🛍️ Kendi Takını Ekle** sayfasında beyaz zeminli bir takı
   fotoğrafı yükle: eşikleme → morfoloji → kırpılmış saydam takı. Eşik kaydırıcısını oynat.
5. **Mühendislik (1 dk):** Testler (`pytest -v`), GitHub Actions (3 işletim sistemi), commit geçmişi.
6. **Sınırlar (30 sn):** Profilde küpe, saçın takının önüne geçmesi (occlusion). "Geliştirmek için
   segmentasyon modeliyle saç/el maskesi çıkarılabilir."

## Ezberlenecek 5 cümle
- "MediaPipe yüzde 478, elde 21 nokta buluyor."
- "Açıyı arctan2 ile göz çizgisinden ya da parmak yönünden hesaplıyorum."
- "Takıyı cv2.resize ile ölçekliyor, getRotationMatrix2D ve warpAffine ile döndürüyorum."
- "NumPy slicing ile bölgeyi kesip alfa karışımla bindiriyorum: α·takı + (1−α)·arka plan."
- "Ürün fotoğrafının arka planını eşikleme, morfoloji ve konturla siliyorum."
