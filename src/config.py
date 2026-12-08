from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
JEWELRY_DIR = ROOT / "assets" / "jewelry"
OUTPUTS_DIR = ROOT / "outputs"

FACE_MODEL = MODELS_DIR / "face_landmarker.task"
HAND_MODEL = MODELS_DIR / "hand_landmarker.task"

FACE_IDX = {
    "sol_goz_dis": 33,
    "sag_goz_dis": 263,
    "alin_ust": 10,
    "cene_alt": 152,
    "yuz_sol": 234,
    "yuz_sag": 454,
    "cene_sol": 172,
    "cene_sag": 397,
    "burun_ucu": 4,
    "burun_kanat_sol": 48,
    "alin_orta": 151,
}

HAND_IDX = {
    "bilek": 0,
    "isaret_kok": 5,
    "orta_kok": 9,
    "yuzuk_kok": 13,
    "yuzuk_bogum": 14,
    "serce_kok": 17,
}

FINGERS = {
    "Yüzük parmağı": (13, 14),
    "Orta parmak": (9, 10),
    "İşaret parmağı": (5, 6),
    "Serçe parmak": (17, 18),
}

NECKLACE_WIDTH_RATIO = 1.15
NECKLACE_DROP_RATIO = 0.14
EARRING_WIDTH_RATIO = 0.16
EARRING_DROP_RATIO = 0.14
EARRING_OUT_RATIO = 0.03
CROWN_WIDTH_RATIO = 1.05
CROWN_LIFT_RATIO = 0.08
NOSE_WIDTH_RATIO = 0.055
TIKKA_WIDTH_RATIO = 0.16
TIKKA_LIFT_RATIO = 0.0
RING_WIDTH_RATIO = 0.80
RING_POSITION = 0.38
BRACELET_WIDTH_RATIO = 1.25
BRACELET_BACK_RATIO = 0.10

SMOOTHING_ALPHA = 0.5

BG_THRESHOLD = 235
MORPH_KERNEL = 3
EDGE_BLUR = 3

SHADOW_OFFSET = (2, 3)
SHADOW_STRENGTH = 0.35
