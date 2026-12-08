from __future__ import annotations

import cv2
import numpy as np

from src import config
from src.overlay import remove_background

AA = cv2.LINE_AA
WHITE = (255, 255, 255)

GOLD_DARK, GOLD_LIGHT = (20, 105, 170), (110, 205, 245)
SILVER_DARK, SILVER_LIGHT = (120, 120, 125), (215, 215, 220)


def gradient(h: int, w: int, dark, light) -> np.ndarray:
    t = np.abs(np.linspace(-1.0, 1.0, h))[:, None, None]
    t = 0.5 + 0.5 * np.cos(t * np.pi)
    dark, light = np.array(dark, np.float32), np.array(light, np.float32)
    img = dark + (light - dark) * t
    return np.repeat(img, w, axis=1).astype(np.uint8)


def paint_metal(canvas: np.ndarray, mask: np.ndarray, dark, light) -> None:
    tex = gradient(canvas.shape[0], canvas.shape[1], dark, light)
    canvas[mask > 0] = tex[mask > 0]


def gem(canvas, center, radius, color, facets=True):
    cv2.circle(canvas, center, radius + 2, (60, 60, 60), -1, AA)
    cv2.circle(canvas, center, radius, color, -1, AA)
    if facets:
        light = tuple(int(min(c + 70, 225)) for c in color)
        cv2.circle(canvas, (center[0] - radius // 3, center[1] - radius // 3),
                   max(radius // 3, 2), light, -1, AA)


def chain_points(w, h, top_y, depth, n):
    xs = np.linspace(0.06 * w, 0.94 * w, n)
    u = (xs - w / 2) / (0.44 * w)
    ys = top_y + depth * (1 - u ** 2)
    return np.stack([xs, ys], axis=1).astype(int)


def necklace_pendant():
    w, h = 600, 420
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    pts = chain_points(w, h, 10, 250, 70)
    for x, y in pts:
        cv2.circle(mask, (int(x), int(y)), 5, 255, -1, AA)
    cx, cy = w // 2, 270
    drop = np.array([[cx, cy], [cx - 45, cy + 70], [cx, cy + 135], [cx + 45, cy + 70]], np.int32)
    cv2.fillPoly(mask, [drop], 255, AA)
    cv2.circle(mask, (cx, cy - 5), 12, 255, 4, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    gem(canvas, (cx, cy + 70), 30, (40, 30, 190))
    return canvas


def necklace_pearl():
    w, h = 600, 360
    canvas = np.full((h, w, 3), 255, np.uint8)
    pts = chain_points(w, h, 18, 280, 31)
    for i, (x, y) in enumerate(pts):
        r = 17 if abs(i - 15) < 6 else 14
        cv2.circle(canvas, (int(x), int(y)), r + 1, (150, 160, 170), -1, AA)
        cv2.circle(canvas, (int(x), int(y)), r, (200, 215, 228), -1, AA)
        cv2.circle(canvas, (int(x) - r // 3, int(y) - r // 3), r // 3, (222, 228, 232), -1, AA)
    return canvas


def earring_hoop():
    w, h = 220, 260
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, 20), 10, 255, -1, AA)
    cv2.circle(mask, (w // 2, 140), 95, 255, 16, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    return canvas


def earring_drop():
    w, h = 160, 340
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, 18), 14, 255, -1, AA)
    cv2.line(mask, (w // 2, 30), (w // 2, 170), 255, 6, AA)
    paint_metal(canvas, mask, SILVER_DARK, SILVER_LIGHT)
    gem(canvas, (w // 2, 18), 10, (200, 80, 20))
    drop = np.array([[w // 2, 160], [w // 2 - 50, 250], [w // 2, 320], [w // 2 + 50, 250]], np.int32)
    cv2.fillPoly(canvas, [drop], (60, 60, 60), AA)
    shrunk = np.array([[w // 2, 170], [w // 2 - 42, 250], [w // 2, 310], [w // 2 + 42, 250]], np.int32)
    cv2.fillPoly(canvas, [shrunk], (190, 110, 30), AA)
    cv2.fillPoly(canvas, [np.array([[w // 2 - 12, 215], [w // 2 - 25, 250], [w // 2 - 8, 250]], np.int32)],
                 (230, 170, 90), AA)
    return canvas


def ring(dark, light, with_gem: bool):
    w, h = 300, 200
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, 70), (140, 70), 0, 20, 160, 255, 34, AA)
    paint_metal(canvas, mask, dark, light)
    if with_gem:
        cx, cy = w // 2, 120
        claws = np.array([[cx - 40, cy + 10], [cx, cy - 45], [cx + 40, cy + 10], [cx, cy + 40]], np.int32)
        cv2.fillPoly(canvas, [claws], (60, 60, 60), AA)
        inner = np.array([[cx - 32, cy + 10], [cx, cy - 36], [cx + 32, cy + 10], [cx, cy + 32]], np.int32)
        cv2.fillPoly(canvas, [inner], (225, 200, 150), AA)
        cv2.line(canvas, (cx - 32, cy + 10), (cx + 32, cy + 10), (200, 170, 120), 2, AA)
        cv2.line(canvas, (cx, cy - 36), (cx, cy + 32), (200, 170, 120), 2, AA)
    else:
        for x in range(70, 240, 28):
            y = int(70 + 70 * np.sin(np.arccos((x - w / 2) / 140)))
            cv2.line(canvas, (x, y - 10), (x + 8, y + 8), dark, 2, AA)
    return canvas


def bracelet():
    w, h = 520, 150
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, 0), (250, 110), 0, 15, 165, 255, 26, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    for t in np.linspace(25, 155, 9):
        x = int(w / 2 + 250 * np.cos(np.radians(t)))
        y = int(110 * np.sin(np.radians(t)))
        gem(canvas, (x, y), 9, (90, 40, 170) if int(t) % 2 else (60, 140, 40), facets=False)
    return canvas


def crown():
    w, h = 600, 300
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    base_top, base_bot = 210, 285
    peaks = [(20, 60), (110, 150), (190, 30), (300, 120), (410, 30), (490, 150), (580, 60)]
    poly = [(10, base_bot)] + [(10, base_top)]
    for i, (px, py) in enumerate(peaks):
        poly.append((px, py))
        if i < len(peaks) - 1:
            poly.append(((px + peaks[i + 1][0]) // 2, base_top - 30))
    poly += [(590, base_top), (590, base_bot)]
    cv2.fillPoly(mask, [np.array(poly, np.int32)], 255, AA)
    for px, py in peaks:
        cv2.circle(mask, (px, py), 14, 255, -1, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    for px, py in peaks:
        gem(canvas, (px, py), 9, (40, 30, 190))
    for x, c in [(150, (190, 110, 30)), (300, (40, 30, 190)), (450, (60, 140, 40))]:
        gem(canvas, (x, 248), 18, c)
    return canvas


DESIGNS = {
    "kolye_altin_damla.png": necklace_pendant,
    "kolye_inci.png": necklace_pearl,
    "kupe_altin_halka.png": earring_hoop,
    "kupe_safir_damla.png": earring_drop,
    "yuzuk_tek_tas.png": lambda: ring(GOLD_DARK, GOLD_LIGHT, True),
    "yuzuk_gumus_alyans.png": lambda: ring(SILVER_DARK, SILVER_LIGHT, False),
    "bileklik_tasli.png": bracelet,
    "tac_prenses.png": crown,
}


def star_points(cx, cy, r_out, r_in, n=5, rot=-90):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = np.radians(rot + i * 180 / n)
        pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts, np.int32)


def heart_points(cx, cy, s):
    t = np.linspace(0, 2 * np.pi, 80)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([cx + x * s, cy + y * s], axis=1).astype(np.int32)


def choker():
    w, h = 600, 230
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    pts = chain_points(w, h, 10, 120, 80)
    cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 255, 14, AA)
    paint_metal(canvas, mask, SILVER_DARK, SILVER_LIGHT)
    for i, (x, y) in enumerate(pts[8:-8:6]):
        gem(canvas, (int(x), int(y) + 4), 9, (40, 30, 190) if i % 2 else (200, 80, 20), facets=False)
    cx = w // 2
    for k, (dy, r) in enumerate([(150, 12), (185, 16)]):
        cv2.line(canvas, (cx, 130 + 20 * k), (cx, dy - r), (150, 150, 155), 3, AA)
        gem(canvas, (cx, dy), r, (60, 140, 40))
    return canvas


def medallion():
    w, h = 600, 440
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    for x, y in chain_points(w, h, 10, 280, 60):
        cv2.circle(mask, (int(x), int(y)), 4, 255, -1, AA)
    cx, cy = w // 2, 350
    cv2.circle(mask, (cx, cy - 68), 10, 255, 4, AA)
    cv2.circle(mask, (cx, cy), 60, 255, -1, AA)
    paint_metal(canvas, mask, SILVER_DARK, SILVER_LIGHT)
    cv2.circle(canvas, (cx, cy), 48, (150, 150, 155), 3, AA)
    cv2.fillPoly(canvas, [star_points(cx, cy, 30, 13)], (110, 110, 118), AA)
    return canvas


def heart_necklace():
    w, h = 600, 400
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    pts = chain_points(w, h, 10, 270, 120)
    cv2.polylines(mask, [pts.reshape(-1, 1, 2)], False, 255, 4, AA)
    cv2.fillPoly(mask, [heart_points(w // 2, 325, 3.4)], 255, AA)
    paint_metal(canvas, mask, (70, 90, 190), (170, 185, 245))
    cv2.fillPoly(canvas, [heart_points(w // 2, 325, 2.4)], (60, 40, 200), AA)
    return canvas


def earring_pearl():
    w, h = 120, 120
    canvas = np.full((h, w, 3), 255, np.uint8)
    cv2.circle(canvas, (60, 60), 50, (150, 160, 170), -1, AA)
    cv2.circle(canvas, (60, 60), 48, (200, 215, 228), -1, AA)
    cv2.circle(canvas, (44, 44), 16, (224, 230, 234), -1, AA)
    return canvas


def earring_star():
    w, h = 200, 300
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, 16), 12, 255, -1, AA)
    cv2.line(mask, (w // 2, 26), (w // 2, 110), 255, 5, AA)
    cv2.fillPoly(mask, [star_points(w // 2, 200, 90, 38)], 255, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    gem(canvas, (w // 2, 200), 16, (200, 80, 20))
    return canvas


def earring_chain():
    w, h = 90, 420
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, 14), 12, 255, -1, AA)
    for y in range(30, 330, 14):
        cv2.ellipse(mask, (w // 2, y), (5, 8), 0, 0, 360, 255, 3, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    gem(canvas, (w // 2, 14), 8, (40, 30, 190), facets=False)
    drop = np.array([[w // 2, 330], [w // 2 - 28, 370], [w // 2, 412], [w // 2 + 28, 370]], np.int32)
    cv2.fillPoly(canvas, [drop], (60, 60, 60), AA)
    inner = np.array([[w // 2, 338], [w // 2 - 21, 370], [w // 2, 404], [w // 2 + 21, 370]], np.int32)
    cv2.fillPoly(canvas, [inner], (40, 30, 190), AA)
    return canvas


def ring_stone(stone_color, n_stones: int):
    w, h = 300, 200
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, 70), (140, 70), 0, 20, 160, 255, 30, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    cx, cy = w // 2, 128
    if n_stones == 1:
        cv2.rectangle(canvas, (cx - 34, cy - 26), (cx + 34, cy + 26), (60, 60, 60), -1, AA)
        cv2.rectangle(canvas, (cx - 28, cy - 20), (cx + 28, cy + 20), stone_color, -1, AA)
        cv2.rectangle(canvas, (cx - 16, cy - 10), (cx + 16, cy + 10), tuple(min(c + 50, 225) for c in stone_color), 2, AA)
    else:
        for dx, r in ((-42, 15), (0, 21), (42, 15)):
            gem(canvas, (cx + dx, cy - (6 if dx == 0 else 0)), r, stone_color)
    return canvas


def bracelet_chain():
    w, h = 520, 140
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    for t in np.linspace(12, 168, 40):
        x = int(w / 2 + 245 * np.cos(np.radians(t)))
        y = int(10 + 105 * np.sin(np.radians(t)))
        cv2.ellipse(mask, (x, y), (9, 6), float(t + 90), 0, 360, 255, 3, AA)
    paint_metal(canvas, mask, SILVER_DARK, SILVER_LIGHT)
    return canvas


def bracelet_pearl():
    w, h = 520, 150
    canvas = np.full((h, w, 3), 255, np.uint8)
    for t in np.linspace(14, 166, 17):
        x = int(w / 2 + 240 * np.cos(np.radians(t)))
        y = int(14 + 110 * np.sin(np.radians(t)))
        cv2.circle(canvas, (x, y), 14, (150, 160, 170), -1, AA)
        cv2.circle(canvas, (x, y), 13, (200, 215, 228), -1, AA)
        cv2.circle(canvas, (x - 4, y - 4), 4, (224, 230, 234), -1, AA)
    return canvas


def tiara():
    w, h = 600, 230
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, 330), (290, 130), 0, 200, 340, 255, 14, AA)
    for k, (cx, cy, s) in enumerate([(160, 150, 0.8), (230, 120, 1.0), (300, 70, 1.5), (370, 120, 1.0), (440, 150, 0.8)]):
        cv2.ellipse(mask, (cx, cy + int(28 * s)), (int(22 * s), int(46 * s)), 0, 0, 360, 255, 5, AA)
    paint_metal(canvas, mask, SILVER_DARK, SILVER_LIGHT)
    for cx, cy, s in [(160, 150, 0.8), (230, 120, 1.0), (300, 70, 1.5), (370, 120, 1.0), (440, 150, 0.8)]:
        gem(canvas, (cx, cy + int(28 * s)), int(11 * s), (225, 200, 150))
    return canvas


def nose_stud():
    w, h = 80, 80
    canvas = np.full((h, w, 3), 255, np.uint8)
    cv2.circle(canvas, (40, 40), 34, (120, 120, 125), -1, AA)
    cv2.circle(canvas, (40, 40), 28, (225, 205, 165), -1, AA)
    cv2.circle(canvas, (31, 31), 9, (240, 228, 205), -1, AA)
    return canvas


def nose_ring():
    w, h = 120, 120
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (60, 60), 46, 255, 9, AA)
    mask[:30, 48:72] = 0
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    return canvas


def maang_tikka():
    w, h = 180, 420
    canvas = np.full((h, w, 3), 255, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, 12), 10, 255, -1, AA)
    for y in range(26, 270, 12):
        cv2.circle(mask, (w // 2, y), 4, 255, 2, AA)
    cv2.circle(mask, (w // 2, 330), 62, 255, -1, AA)
    paint_metal(canvas, mask, GOLD_DARK, GOLD_LIGHT)
    gem(canvas, (w // 2, 330), 30, (40, 30, 190))
    for a in range(0, 360, 45):
        x = int(w / 2 + 46 * np.cos(np.radians(a)))
        y = int(330 + 46 * np.sin(np.radians(a)))
        cv2.circle(canvas, (x, y), 6, (200, 215, 228), -1, AA)
    for dx in (-40, 0, 40):
        cv2.circle(canvas, (w // 2 + dx, 400), 7, (200, 215, 228), -1, AA)
    return canvas


DESIGNS.update({
    "kolye_gerdanlik.png": choker,
    "kolye_madalyon.png": medallion,
    "kolye_kalp.png": heart_necklace,
    "kupe_inci.png": earring_pearl,
    "kupe_yildiz.png": earring_star,
    "kupe_zincir.png": earring_chain,
    "yuzuk_zumrut.png": lambda: ring_stone((80, 150, 30), 1),
    "yuzuk_uclu_tas.png": lambda: ring_stone((200, 80, 20), 3),
    "bileklik_gumus_zincir.png": bracelet_chain,
    "bileklik_inci.png": bracelet_pearl,
    "tac_gumus_tiara.png": tiara,
    "hizma_pirlanta.png": nose_stud,
    "hizma_halka.png": nose_ring,
    "alin_takisi.png": maang_tikka,
})


def main():
    config.JEWELRY_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in DESIGNS.items():
        bgr = fn()
        bgra = remove_background(bgr)
        cv2.imwrite(str(config.JEWELRY_DIR / name), bgra)
        print(f"{name}: {bgra.shape[1]}x{bgra.shape[0]}")


if __name__ == "__main__":
    main()
