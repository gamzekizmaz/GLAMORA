import numpy as np
import pytest

from src import config

mp = pytest.importorskip("mediapipe")


def test_model_files_exist():
    assert config.FACE_MODEL.exists() and config.HAND_MODEL.exists()


def test_detector_runs_on_blank_image():
    from src.landmarks import LandmarkDetector
    det = LandmarkDetector(video=False)
    out = det.detect(np.full((240, 320, 3), 127, np.uint8))
    assert out.faces == [] and out.hands == []
    det.close()


def test_detector_video_mode():
    from src.landmarks import LandmarkDetector
    det = LandmarkDetector(video=True)
    for _ in range(3):
        out = det.detect(np.zeros((240, 320, 3), np.uint8))
    assert out.faces == []
    det.close()
