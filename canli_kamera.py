from __future__ import annotations

import argparse
import platform
import sys
import time

import cv2

from src import config
from src.catalog import ALIN, BILEKLIK, HIZMA, KOLYE, KUPE, TAC, YUZUK, load_catalog
from src.landmarks import LandmarkDetector, Smoother, draw_landmarks
from src.overlay import METAL_TINTS
from src.tryon import KIND_FIELDS, Selection, apply_jewelry

KEYS = {ord("1"): KOLYE, ord("2"): KUPE, ord("3"): TAC, ord("4"): YUZUK, ord("5"): BILEKLIK,
        ord("6"): HIZMA, ord("7"): ALIN}
CAMERA_INDEX = 0
ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def cycle(items, current):
    if not items:
        return None
    if current is None:
        return items[0]
    i = next((k for k, it in enumerate(items) if it is current), -1)
    return items[i + 1] if i + 1 < len(items) else None


def open_camera():
    backend = {"Windows": cv2.CAP_DSHOW, "Darwin": cv2.CAP_AVFOUNDATION}.get(platform.system(), cv2.CAP_ANY)
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def hud(frame, sel: Selection, fps: float, notes):
    lines = [f"FPS {fps:4.1f}   renk: {sel.tint}   parmak: {sel.finger}".translate(ASCII)]
    for kind, field in KIND_FIELDS.items():
        item = getattr(sel, field)
        lines.append(f"{kind}: {item.name if item else '-'}".translate(ASCII))
    lines += [n.split(":")[0].translate(ASCII) for n in notes]
    lines.append("1-7 taki  p parmak  r renk  n nokta  s kaydet  q cikis")
    for i, text in enumerate(lines):
        y = 22 + i * 20
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argparse.ArgumentParser(description="Canlı sanal takı deneme (bilgisayarın kendi kamerası)").parse_args()

    catalog = load_catalog()
    sel = Selection(kolye=(catalog[KOLYE] or [None])[0], kupe=(catalog[KUPE] or [None])[0])
    tints = list(METAL_TINTS)
    fingers = list(config.FINGERS)
    show_points = False

    cap = open_camera()
    if cap is None:
        raise SystemExit("Kamera açılamadı. "
                         "Ayarlar > Gizlilik > Kamera > Masaüstü uygulamalarının erişimine izin ver.")
    print("Kamera açıldı. Çıkmak için pencerede q tuşuna bas.")

    detector = LandmarkDetector(video=True)
    smooth = Smoother()
    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    fps, last = 0.0, time.time()
    win = "Sanal Taki Deneme (q: cikis)"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        det = smooth(detector.detect(frame))
        out, notes = apply_jewelry(frame, det, sel)
        if show_points:
            out = draw_landmarks(out, det, all_face_points=False)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
        last = now
        view = out.copy()
        hud(view, sel, fps, notes)
        cv2.imshow(win, view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in KEYS:
            field = KIND_FIELDS[KEYS[key]]
            setattr(sel, field, cycle(catalog[KEYS[key]], getattr(sel, field)))
        elif key == ord("r"):
            sel.tint = tints[(tints.index(sel.tint) + 1) % len(tints)]
        elif key == ord("p"):
            sel.finger = fingers[(fingers.index(sel.finger) + 1) % len(fingers)]
        elif key == ord("n"):
            show_points = not show_points
        elif key == ord("s"):
            path = config.OUTPUTS_DIR / f"deneme_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), out)
            print("Kaydedildi:", path)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
