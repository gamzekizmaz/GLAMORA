import cv2
import numpy as np
import pytest

from src.overlay import (alpha_blend, angle_between, crop_to_content, distance, place, recolor,
                         remove_background, resize_to_width, rotate_with_anchor)


def white_with(shape_fn, size=(200, 200)):
    img = np.full((*size, 3), 255, np.uint8)
    shape_fn(img)
    return img


def test_remove_background_makes_white_transparent_and_crops():
    img = white_with(lambda im: cv2.circle(im, (100, 100), 40, (30, 120, 200), -1))
    out = remove_background(img)
    assert out.shape[2] == 4
    assert 78 <= out.shape[0] <= 90 and 78 <= out.shape[1] <= 90
    h, w = out.shape[:2]
    assert out[h // 2, w // 2, 3] == 255
    assert out[0, 0, 3] < 30


def test_remove_background_keeps_ring_hole():
    img = white_with(lambda im: cv2.circle(im, (100, 100), 60, (30, 120, 200), 12))
    out = remove_background(img)
    h, w = out.shape[:2]
    assert out[h // 2, w // 2, 3] == 0


def test_remove_background_drops_small_noise():
    def draw(im):
        cv2.circle(im, (100, 100), 40, (30, 120, 200), -1)
        im[5, 5] = (0, 0, 0)
    out = remove_background(white_with(draw))
    assert out.shape[0] < 100


def test_crop_to_content_empty_image_returns_same():
    empty = np.zeros((10, 10, 4), np.uint8)
    assert crop_to_content(empty).shape == empty.shape


def test_resize_keeps_aspect_ratio():
    img = np.zeros((50, 100, 4), np.uint8)
    out = resize_to_width(img, 40)
    assert out.shape[:2] == (20, 40)


def test_rotate_90_swaps_size_and_moves_anchor():
    img = np.zeros((20, 60, 4), np.uint8)
    rot, (ax, ay) = rotate_with_anchor(img, 90, (0.5, 0.0))
    assert abs(rot.shape[0] - 60) <= 1 and abs(rot.shape[1] - 20) <= 1
    assert ax < 2 and abs(ay - rot.shape[0] / 2) < 2


def test_rotate_keeps_center_anchor():
    img = np.zeros((41, 41, 4), np.uint8)
    rot, (ax, ay) = rotate_with_anchor(img, 33, (0.5, 0.5))
    assert abs(ax - (rot.shape[1] - 1) / 2) < 1 and abs(ay - (rot.shape[0] - 1) / 2) < 1


def test_alpha_blend_opaque_transparent_and_half():
    frame = np.full((10, 10, 3), 100, np.uint8)
    fg = np.zeros((4, 4, 4), np.uint8)
    fg[:, :, :3] = 200
    fg[:, :2, 3] = 255
    fg[:, 2:, 3] = 0
    alpha_blend(frame, fg, (3, 3))
    assert (frame[3:7, 3:5] == 200).all()
    assert (frame[3:7, 5:7] == 100).all()
    half = np.full((2, 2, 4), 200, np.uint8)
    half[:, :, 3] = 128
    f2 = np.full((4, 4, 3), 0, np.uint8)
    alpha_blend(f2, half, (0, 0))
    assert 95 <= f2[0, 0, 0] <= 105


@pytest.mark.parametrize("pos", [(-3, -3), (8, 8), (-2, 7)])
def test_alpha_blend_partially_outside(pos):
    frame = np.zeros((10, 10, 3), np.uint8)
    fg = np.full((5, 5, 4), 255, np.uint8)
    alpha_blend(frame, fg, pos)
    x, y = pos
    expected = (min(x + 5, 10) - max(x, 0)) * (min(y + 5, 10) - max(y, 0))
    assert (frame[:, :, 0] == 255).sum() == expected


def test_alpha_blend_fully_outside_is_noop():
    frame = np.zeros((10, 10, 3), np.uint8)
    alpha_blend(frame, np.full((3, 3, 4), 255, np.uint8), (50, 50))
    assert frame.sum() == 0


def test_place_puts_anchor_on_point():
    frame = np.zeros((100, 100, 3), np.uint8)
    fg = np.full((10, 10, 4), 255, np.uint8)
    place(frame, fg, (50, 50), 10, 0, (0.5, 0.5), shadow=False)
    ys, xs = np.nonzero(frame[:, :, 0])
    assert abs(xs.mean() - 50) <= 1 and abs(ys.mean() - 50) <= 1


def test_recolor_silver_has_low_saturation_and_keeps_alpha():
    gold = np.zeros((5, 5, 4), np.uint8)
    gold[:, :, :3] = (40, 160, 220)
    gold[:, :, 3] = 77
    silver = recolor(gold, "Gümüş")
    hsv = cv2.cvtColor(silver[:, :, :3], cv2.COLOR_BGR2HSV)
    assert hsv[:, :, 1].max() < 10
    assert (silver[:, :, 3] == 77).all()
    assert recolor(gold, "Orijinal") is gold


def test_recolor_leaves_blue_gem_alone():
    gem = np.zeros((3, 3, 4), np.uint8)
    gem[:, :, :3] = (200, 80, 20)
    assert (recolor(gem, "Gümüş")[:, :, :3] == gem[:, :, :3]).all()


def test_angle_and_distance():
    assert angle_between((0, 0), (1, 0)) == pytest.approx(0)
    assert angle_between((0, 0), (0, -1)) == pytest.approx(90)
    assert angle_between((0, 0), (0, 1)) == pytest.approx(-90)
    assert distance((0, 0), (3, 4)) == pytest.approx(5)
