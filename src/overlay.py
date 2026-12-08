from __future__ import annotations

import cv2
import numpy as np

from . import config


def remove_background(bgr: np.ndarray, threshold: int = config.BG_THRESHOLD) -> np.ndarray:
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.shape[2] == 4:
        return crop_to_content(bgr)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((config.MORPH_KERNEL, config.MORPH_KERNEL), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean = np.zeros_like(mask)
    if contours:
        biggest = max(cv2.contourArea(c) for c in contours)
        keep = [c for c in contours if cv2.contourArea(c) >= 0.01 * biggest]
        cv2.drawContours(clean, keep, -1, 255, thickness=cv2.FILLED)
        mask = cv2.bitwise_and(mask, clean)

    if config.EDGE_BLUR > 1:
        mask = cv2.GaussianBlur(mask, (config.EDGE_BLUR, config.EDGE_BLUR), 0)

    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = mask
    return crop_to_content(bgra)


def crop_to_content(bgra: np.ndarray, pad: int = 2) -> np.ndarray:
    alpha = bgra[:, :, 3]
    points = cv2.findNonZero((alpha > 10).astype(np.uint8))
    if points is None:
        return bgra
    x, y, w, h = cv2.boundingRect(points)
    y0, x0 = max(y - pad, 0), max(x - pad, 0)
    y1, x1 = min(y + h + pad, bgra.shape[0]), min(x + w + pad, bgra.shape[1])
    return bgra[y0:y1, x0:x1].copy()


def resize_to_width(bgra: np.ndarray, width: float) -> np.ndarray:
    width = max(int(round(width)), 2)
    h, w = bgra.shape[:2]
    height = max(int(round(h * width / w)), 2)
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(bgra, (width, height), interpolation=interp)


def rotate_with_anchor(bgra: np.ndarray, angle_deg: float, anchor: tuple[float, float]):
    h, w = bgra.shape[:2]
    ax, ay = anchor[0] * (w - 1), anchor[1] * (h - 1)
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(np.ceil(h * sin + w * cos))
    new_h = int(np.ceil(h * cos + w * sin))
    M[0, 2] += (new_w - w) / 2.0
    M[1, 2] += (new_h - h) / 2.0

    rotated = cv2.warpAffine(
        bgra, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    new_anchor = M @ np.array([ax, ay, 1.0])
    return rotated, (float(new_anchor[0]), float(new_anchor[1]))


METAL_TINTS = {
    "Orijinal": None,
    "Altın": (25, 1.0),
    "Rose gold": (8, 0.7),
    "Gümüş": (0, 0.0),
}


def recolor(bgra: np.ndarray, tint: str) -> np.ndarray:
    spec = METAL_TINTS.get(tint)
    if spec is None:
        return bgra
    hue, sat_mul = spec
    hsv = cv2.cvtColor(bgra[:, :, :3], cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    metal = ((h >= 10) & (h <= 35)) | (s < 60)
    h[metal] = hue
    s[metal] = np.clip(np.maximum(s[metal], 90) * sat_mul, 0, 255)
    hsv = np.dstack([h, s, v]).astype(np.uint8)
    out = bgra.copy()
    out[:, :, :3] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return out


def alpha_blend(frame: np.ndarray, bgra: np.ndarray, top_left: tuple[int, int],
                opacity: float = 1.0) -> np.ndarray:
    H, W = frame.shape[:2]
    h, w = bgra.shape[:2]
    x, y = int(round(top_left[0])), int(round(top_left[1]))

    fx0, fy0 = max(x, 0), max(y, 0)
    fx1, fy1 = min(x + w, W), min(y + h, H)
    if fx0 >= fx1 or fy0 >= fy1:
        return frame

    jx0, jy0 = fx0 - x, fy0 - y
    jx1, jy1 = jx0 + (fx1 - fx0), jy0 + (fy1 - fy0)

    piece = bgra[jy0:jy1, jx0:jx1]
    a = (piece[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    blended = a * piece[:, :, :3].astype(np.float32) + (1.0 - a) * roi
    frame[fy0:fy1, fx0:fx1] = blended.astype(np.uint8)
    return frame


def add_shadow(frame: np.ndarray, bgra: np.ndarray, top_left: tuple[int, int],
               strength: float = config.SHADOW_STRENGTH) -> np.ndarray:
    if strength <= 0:
        return frame
    alpha = bgra[:, :, 3]
    k = max(3, (min(alpha.shape) // 12) | 1)
    soft = cv2.GaussianBlur(alpha, (k, k), 0)
    shadow = np.zeros_like(bgra)
    shadow[:, :, 3] = (soft.astype(np.float32) * strength).astype(np.uint8)
    dx, dy = config.SHADOW_OFFSET
    return alpha_blend(frame, shadow, (top_left[0] + dx, top_left[1] + dy))


def place(frame: np.ndarray, bgra: np.ndarray, point: tuple[float, float],
          width: float, angle_deg: float, anchor: tuple[float, float],
          shadow: bool = True, opacity: float = 1.0) -> np.ndarray:
    scaled = resize_to_width(bgra, width)
    rotated, (ax, ay) = rotate_with_anchor(scaled, angle_deg, anchor)
    top_left = (point[0] - ax, point[1] - ay)
    if shadow:
        add_shadow(frame, rotated, top_left)
    return alpha_blend(frame, rotated, top_left, opacity=opacity)


def angle_between(p1, p2) -> float:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return -float(np.degrees(np.arctan2(dy, dx)))


def distance(p1, p2) -> float:
    return float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
