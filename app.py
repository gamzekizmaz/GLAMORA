from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src import config
from src.catalog import DEFAULT_ANCHORS, KIND_LABELS, JewelryItem, load_catalog
from src.landmarks import LandmarkDetector, draw_landmarks
from src.overlay import METAL_TINTS, angle_between, recolor, remove_background, resize_to_width, rotate_with_anchor
from src.tryon import KIND_FIELDS, Selection, apply_jewelry, necklace_placement, ring_placement

st.set_page_config(page_title="Sanal Takı Deneme", page_icon="💍", layout="wide")


@st.cache_resource
def get_detector():
    return LandmarkDetector(video=False)


@st.cache_resource
def get_catalog():
    return load_catalog()


def to_rgb(bgr):
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        return cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGBA)
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode(upload) -> np.ndarray | None:
    data = np.frombuffer(upload.getvalue(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = 1280 / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def checker(h, w, cell=12):
    y, x = np.indices((h, w))
    board = (((x // cell) + (y // cell)) % 2) * 40 + 200
    return np.dstack([board] * 3).astype(np.uint8)


def show_png(bgra, caption):
    bg = checker(*bgra.shape[:2])
    a = bgra[:, :, 3:4] / 255.0
    st.image(to_rgb((a * bgra[:, :, :3] + (1 - a) * bg).astype(np.uint8)), caption=caption)


def full_catalog():
    cat = {k: list(v) for k, v in get_catalog().items()}
    for item in st.session_state.get("custom_items", []):
        cat[item.kind].insert(0, item)
    return cat


def page_home():
    st.title("💍 Sanal Takı Deneme")
    st.markdown(
        """
**Sorun:** İnternetten takı alan biri, ürünün üzerinde nasıl duracağını göremeden karar veriyor.
Bu yüzden iade oranı yüksek, mağazaya gitmek de zaman alıyor.

**Çözüm:** Kamerayı aç, takıyı seç, üzerinde gör. Kolye, küpe, taç, yüzük ve bileklik
yüzünün ve elinin hareketine göre yerinde durur, büyür, küçülür ve döner.

**Nasıl çalışıyor?** İki katman var:
1. **Yapay zekâ katmanı (MediaPipe):** Görüntüde yüzün 478, elin 21 noktasını bulur.
2. **Klasik görüntü işleme katmanı (OpenCV + NumPy):** Bu noktalardan takının yerini,
   boyutunu ve açısını hesaplar; takıyı ölçekler, döndürür ve alfa karışımla görüntüye bindirir.

Soldaki menüden bir sayfa seç.
"""
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Takı modeli", sum(len(v) for v in get_catalog().values()))
    c2.metric("Takı türü", len(KIND_LABELS))
    c3.metric("Bulunan nokta", "478 yüz + 21 el")


def selection_widgets(cat) -> Selection:
    sel = Selection()
    st.sidebar.subheader("Takılar")
    for kind, label in KIND_LABELS.items():
        names = ["Yok"] + [it.name for it in cat[kind]]
        default = 1 if kind in ("kolye", "kupe", "yuzuk") and len(names) > 1 else 0
        choice = st.sidebar.selectbox(label, names, index=default, key=f"sel_{kind}")
        if choice != "Yok":
            setattr(sel, KIND_FIELDS[kind], next(it for it in cat[kind] if it.name == choice))
    st.sidebar.subheader("Ayarlar")
    sel.finger = st.sidebar.selectbox("Yüzük hangi parmakta?", list(config.FINGERS))
    sel.tint = st.sidebar.radio("Metal rengi", list(METAL_TINTS), horizontal=True)
    sel.scale = st.sidebar.slider("Boyut", 0.6, 1.6, 1.0, 0.05)
    sel.shadow = st.sidebar.checkbox("Gölge", value=True)
    return sel


def page_tryon():
    st.title("💎 Takı Dene")
    cat = full_catalog()
    sel = selection_widgets(cat)

    source = st.radio("Görüntü kaynağı", ["📷 Kamera", "🖼️ Fotoğraf yükle"], horizontal=True)
    if source.startswith("📷"):
        upload = st.camera_input("Yüzün ya da elin görünecek şekilde fotoğraf çek")
    else:
        upload = st.file_uploader("Fotoğraf seç", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        st.info("Canlı (hareketli) deneme için soldaki menüden **🎥 Canlı Kamera** sayfasına geç.")
        return

    img = decode(upload)
    if img is None:
        st.error("Fotoğraf okunamadı.")
        return
    det = get_detector().detect(img)
    out, notes = apply_jewelry(img, det, sel)
    for n in notes:
        st.warning(n)

    c1, c2 = st.columns(2)
    c1.image(to_rgb(img), caption="Önce")
    c2.image(to_rgb(out), caption="Sonra")
    ok, png = cv2.imencode(".png", out)
    if ok:
        st.download_button("⬇️ Sonucu indir", png.tobytes(), "sanal_taki.png", "image/png")

    with st.expander("🔬 Ara adımları göster (sunum için)"):
        st.caption(f"Bulunan yüz: {len(det.faces)}  •  bulunan el: {len(det.hands)}")
        st.image(to_rgb(draw_landmarks(img, det)), caption="1) MediaPipe noktaları (kırmızı: kullandıklarımız)")
        demo_steps(det, sel)


def demo_steps(det, sel: Selection):
    if det.faces and sel.kolye is not None:
        item, p = sel.kolye, necklace_placement(det.faces[0], sel.scale * sel.kolye.size)
    elif det.hands and sel.yuzuk is not None:
        item, p = sel.yuzuk, ring_placement(det.hands[0], sel.finger, sel.scale * sel.yuzuk.size)
    else:
        st.caption("Adım adım gösterim için kolye (yüz) ya da yüzük (el) seç.")
        return
    tinted = recolor(item.image, sel.tint)
    scaled = resize_to_width(tinted, p.width)
    rotated, _ = rotate_with_anchor(scaled, p.angle, item.anchor)
    c = st.columns(4)
    with c[0]:
        show_png(tinted, f"2) Takı PNG ({item.image.shape[1]}x{item.image.shape[0]})")
    with c[1]:
        show_png(scaled, f"3) resize → {scaled.shape[1]} px genişlik")
    with c[2]:
        show_png(rotated, f"4) döndürme: {p.angle:.1f}°")
    with c[3]:
        st.image(rotated[:, :, 3], caption="5) alfa maskesi (beyaz = opak)")
    st.latex(r"\text{sonuç} = \alpha \cdot \text{takı} + (1-\alpha)\cdot \text{arka plan}")


def page_live():
    st.title("🎥 Canlı Kamera")
    st.markdown(
        """
Canlı modda takılar sen hareket ettikçe yerinde kalır (saniyede ~20-30 kare).
Hız için OpenCV penceresinde çalışır.

**Tuşlar:** `1` kolye, `2` küpe, `3` taç, `4` yüzük, `5` bileklik, `6` hızma, `7` alın takısı
(her basış sıradaki modele geçer) • `p` parmak • `r` renk • `n` noktaları göster • `s` ekran görüntüsü kaydet • `q` çıkış
"""
    )
    if st.button("▶️ Canlı kamerayı aç", type="primary"):
        script = Path(__file__).with_name("canli_kamera.py")
        subprocess.Popen([sys.executable, str(script)], cwd=script.parent)
        st.success("Kamera penceresi açılıyor. Kapatmak için pencerede q tuşuna bas.")
    st.caption("Her zaman bilgisayarın kendi kamerası açılır. Açılmazsa: "
               "Ayarlar > Gizlilik ve güvenlik > Kamera > Masaüstü uygulamalarının erişimine izin ver.")


def page_upload_jewelry():
    st.title("🛍️ Kendi Takını Ekle")
    st.markdown(
        "Beyaz zemin üzerinde çekilmiş bir ürün fotoğrafı yükle. Sistem arka planı klasik "
        "görüntü işleme ile siler ve takıyı denemeye hazır hale getirir."
    )
    kind = st.selectbox("Takı türü", list(KIND_LABELS), format_func=KIND_LABELS.get)
    name = st.text_input("Takının adı", "Benim takım")
    thr = st.slider("Eşik değeri (bundan açık pikseller arka plan sayılır)", 150, 254, config.BG_THRESHOLD)
    upload = st.file_uploader("Ürün fotoğrafı", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        return
    raw = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        st.error("Fotoğraf okunamadı.")
        return
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)
    k = np.ones((config.MORPH_KERNEL, config.MORPH_KERNEL), np.uint8)
    morph = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k, iterations=2)
    result = remove_background(raw, threshold=thr)
    c = st.columns(4)
    c[0].image(to_rgb(raw), caption="1) Orijinal")
    c[1].image(mask, caption="2) Eşikleme (THRESH_BINARY_INV)")
    c[2].image(morph, caption="3) Morfoloji (açma + kapama)")
    with c[3]:
        show_png(result, "4) Kırpılmış saydam takı")
    if st.button("➕ Kataloğa ekle", type="primary"):
        item = JewelryItem(name, kind, result, DEFAULT_ANCHORS[kind])
        st.session_state.setdefault("custom_items", []).append(item)
        st.success(f"'{name}' eklendi. **💎 Takı Dene** sayfasında listenin başında.")


def page_how():
    st.title("🔬 Nasıl Çalışıyor?")
    st.markdown(
        """
| Adım | Ne yapılıyor | Kullanılan teknik |
|---|---|---|
| 1 | Kameradan kare al, aynala | `cv2.VideoCapture`, `cv2.flip` |
| 2 | BGR → RGB çevir, modele ver | `cv2.cvtColor` |
| 3 | Yüz (478) ve el (21) noktalarını bul | MediaPipe FaceLandmarker / HandLandmarker (CNN) |
| 4 | Noktalardan yer, boyut, açı hesapla | Öklid uzaklığı, `arctan2`, birim vektör |
| 5 | Takıyı ölçekle | `cv2.resize` (INTER_AREA / INTER_LINEAR) |
| 6 | Takıyı döndür | `cv2.getRotationMatrix2D` + `cv2.warpAffine` |
| 7 | Rengini değiştir | BGR → HSV, H kanalını değiştir |
| 8 | Görüntüye bindir | NumPy slicing ile ROI + alfa karışım |
| 9 | Titremeyi azalt | Üstel hareketli ortalama |
| + | Ürün fotoğrafının arka planını sil | `threshold`, `morphologyEx`, `findContours`, `boundingRect` |
"""
    )
    st.subheader("Döndürmeyi dene")
    cat = get_catalog()
    items = [it for v in cat.values() for it in v]
    item = st.selectbox("Takı", items, format_func=lambda it: it.name)
    angle = st.slider("Açı (derece)", -90, 90, 20)
    tint = st.radio("Renk", list(METAL_TINTS), horizontal=True, key="how_tint")
    img = recolor(resize_to_width(item.image, 260), tint)
    rot, (ax, ay) = rotate_with_anchor(img, angle, item.anchor)
    shown = rot.copy()
    cv2.circle(shown, (int(ax), int(ay)), 5, (0, 0, 255, 255), -1)
    c1, c2 = st.columns(2)
    with c1:
        show_png(img, "Orijinal")
    with c2:
        show_png(shown, f"{angle}° döndürülmüş (kırmızı nokta = tutturma noktası)")
    st.caption(f"Örnek: (0,0) → (1,-1) doğrusunun açısı = {angle_between((0, 0), (1, -1)):.0f}° "
               "(OpenCV'de y ekseni aşağı doğru büyür, bu yüzden işaret ters çevrilir).")


PAGES = {
    "🏠 Ana Sayfa": page_home,
    "💎 Takı Dene": page_tryon,
    "🎥 Canlı Kamera": page_live,
    "🛍️ Kendi Takını Ekle": page_upload_jewelry,
    "🔬 Nasıl Çalışıyor?": page_how,
}

choice = st.sidebar.radio("Menü", list(PAGES))
PAGES[choice]()
