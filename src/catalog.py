from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .overlay import remove_background

KOLYE, KUPE, YUZUK, BILEKLIK, TAC = "kolye", "kupe", "yuzuk", "bileklik", "tac"
HIZMA, ALIN = "hizma", "alin"

KIND_LABELS = {
    KOLYE: "📿 Kolye",
    KUPE: "✨ Küpe",
    YUZUK: "💍 Yüzük",
    BILEKLIK: "⌚ Bileklik",
    TAC: "👑 Taç",
    HIZMA: "💎 Hızma (burun)",
    ALIN: "🌙 Alın takısı",
}

DEFAULT_ANCHORS = {
    KOLYE: (0.5, 0.0),
    KUPE: (0.5, 0.0),
    YUZUK: (0.5, 0.5),
    BILEKLIK: (0.5, 0.35),
    TAC: (0.5, 1.0),
    HIZMA: (0.5, 0.5),
    ALIN: (0.5, 0.0),
}


@dataclass(eq=False)
class JewelryItem:
    name: str
    kind: str
    image: np.ndarray
    anchor: tuple[float, float]
    size: float = 1.0


BUILTIN = [
    ("kolye_altin_damla.png", "Altın damla kolye", KOLYE, 1.0),
    ("kolye_inci.png", "İnci kolye", KOLYE, 1.0),
    ("kupe_altin_halka.png", "Altın halka küpe", KUPE, 1.3),
    ("kupe_safir_damla.png", "Safir damla küpe", KUPE, 0.8),
    ("yuzuk_tek_tas.png", "Tek taş yüzük", YUZUK, 1.0),
    ("yuzuk_gumus_alyans.png", "Gümüş alyans", YUZUK, 1.0),
    ("bileklik_tasli.png", "Taşlı bileklik", BILEKLIK, 1.0),
    ("kolye_gerdanlik.png", "Taşlı gerdanlık", KOLYE, 0.85),
    ("kolye_madalyon.png", "Gümüş madalyon kolye", KOLYE, 1.0),
    ("kolye_kalp.png", "Kalp kolye", KOLYE, 1.0),
    ("kupe_inci.png", "İnci küpe", KUPE, 0.55),
    ("kupe_yildiz.png", "Yıldız küpe", KUPE, 0.8),
    ("kupe_zincir.png", "Uzun zincir küpe", KUPE, 0.6),
    ("yuzuk_zumrut.png", "Zümrüt yüzük", YUZUK, 1.0),
    ("yuzuk_uclu_tas.png", "Üç taşlı yüzük", YUZUK, 1.0),
    ("bileklik_gumus_zincir.png", "Gümüş zincir bileklik", BILEKLIK, 1.0),
    ("bileklik_inci.png", "İnci bileklik", BILEKLIK, 1.0),
    ("tac_prenses.png", "Prenses tacı", TAC, 1.0),
    ("tac_gumus_tiara.png", "Gümüş tiara", TAC, 0.95),
    ("hizma_pirlanta.png", "Pırlanta hızma", HIZMA, 1.0),
    ("hizma_halka.png", "Altın halka hızma", HIZMA, 1.3),
    ("alin_takisi.png", "Alın takısı", ALIN, 0.6),
]


def load_catalog() -> dict[str, list[JewelryItem]]:
    catalog: dict[str, list[JewelryItem]] = {k: [] for k in KIND_LABELS}
    for fname, label, kind, size in BUILTIN:
        path = config.JEWELRY_DIR / fname
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            continue
        catalog[kind].append(JewelryItem(label, kind, img, DEFAULT_ANCHORS[kind], size))
    return catalog


def item_from_upload(data: bytes, kind: str, name: str = "Yüklenen takı") -> JewelryItem:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Görüntü okunamadı")
    return JewelryItem(name, kind, remove_background(img), DEFAULT_ANCHORS[kind])
