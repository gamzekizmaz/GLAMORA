from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config

try:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision
except ImportError:
    mp = None


@dataclass
class Detections:
    faces: list = field(default_factory=list)
    hands: list = field(default_factory=list)
    handedness: list = field(default_factory=list)


def _to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    return np.array([[p.x * width, p.y * height] for p in landmarks], dtype=np.float32)


class LandmarkDetector:

    def __init__(self, video: bool = False, max_faces: int = 1, max_hands: int = 2,
                 use_face: bool = True, use_hands: bool = True):
        if mp is None:
            raise RuntimeError("mediapipe kurulu değil: pip install mediapipe")
        self.video = video
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        self._ts = 0
        self.face = None
        self.hand = None
        if use_face:
            self.face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(config.FACE_MODEL)),
                    running_mode=mode,
                    num_faces=max_faces,
                    min_face_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )
        if use_hands:
            self.hand = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(config.HAND_MODEL)),
                    running_mode=mode,
                    num_hands=max_hands,
                    min_hand_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            )

    def detect(self, bgr: np.ndarray) -> Detections:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        out = Detections()

        if self.video:
            self._ts += 33
        if self.face is not None:
            res = (self.face.detect_for_video(image, self._ts) if self.video
                   else self.face.detect(image))
            out.faces = [_to_pixels(lm, w, h) for lm in res.face_landmarks]
        if self.hand is not None:
            res = (self.hand.detect_for_video(image, self._ts) if self.video
                   else self.hand.detect(image))
            out.hands = [_to_pixels(lm, w, h) for lm in res.hand_landmarks]
            out.handedness = [c[0].category_name for c in res.handedness]
        return out

    def close(self):
        for d in (self.face, self.hand):
            if d is not None:
                d.close()


class Smoother:

    def __init__(self, alpha: float = config.SMOOTHING_ALPHA):
        self.alpha = alpha
        self.prev: Detections | None = None

    def _mix(self, new: list, old: list) -> list:
        if len(new) != len(old):
            return new
        return [self.alpha * n + (1 - self.alpha) * o for n, o in zip(new, old)]

    def __call__(self, det: Detections) -> Detections:
        if self.prev is not None:
            det = Detections(
                faces=self._mix(det.faces, self.prev.faces),
                hands=self._mix(det.hands, self.prev.hands),
                handedness=det.handedness,
            )
        self.prev = det
        return det


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def draw_landmarks(bgr: np.ndarray, det: Detections, all_face_points: bool = True) -> np.ndarray:
    out = bgr.copy()
    r = max(1, int(min(out.shape[:2]) / 400))
    for face in det.faces:
        if all_face_points:
            for x, y in face:
                cv2.circle(out, (int(x), int(y)), r, (200, 200, 200), -1)
        for name, i in config.FACE_IDX.items():
            x, y = face[i]
            cv2.circle(out, (int(x), int(y)), r * 4, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(out, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * r + 0.2, (0, 0, 255), 1, cv2.LINE_AA)
    for hand in det.hands:
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, tuple(map(int, hand[a])), tuple(map(int, hand[b])), (0, 200, 0), r * 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(hand):
            cv2.circle(out, (int(x), int(y)), r * 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(out, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35 * r + 0.2, (255, 0, 0), 1, cv2.LINE_AA)
    return out
