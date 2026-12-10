import numpy as np
import pytest

from src import config
from src.catalog import DEFAULT_ANCHORS, KIND_LABELS, load_catalog
from src.landmarks import Detections, Smoother
from src.tryon import (Selection, apply_jewelry, bracelet_placement, crown_placement,
                       earring_placements, necklace_placement, ring_placement)

F = config.FACE_IDX


def fake_face(cx=200.0, cy=200.0, angle_deg=0.0):
    pts = np.zeros((478, 2), np.float32)
    rel = {
        F["sol_goz_dis"]: (-35, -20), F["sag_goz_dis"]: (35, -20),
        F["alin_ust"]: (0, -70), F["cene_alt"]: (0, 70),
        F["yuz_sol"]: (-50, -10), F["yuz_sag"]: (50, -10),
        F["cene_sol"]: (-42, 35), F["cene_sag"]: (42, 35),
    }
    t = np.radians(-angle_deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    for i, (x, y) in rel.items():
        pts[i] = R @ np.array([x, y]) + (cx, cy)
    return pts


def fake_hand(up=True):
    pts = np.zeros((21, 2), np.float32)
    s = -1 if up else 1
    pts[0] = (200, 300)
    for root, pip, x in ((5, 6, 170), (9, 10, 190), (13, 14, 210), (17, 18, 230)):
        pts[root] = (x, 300 + s * 100)
        pts[pip] = (x, 300 + s * 140)
    return pts


def test_necklace_below_chin_and_level():
    face = fake_face()
    p = necklace_placement(face)
    assert p.point[1] > face[F["cene_alt"]][1]
    assert p.point[0] == pytest.approx(200, abs=1)
    assert p.angle == pytest.approx(0, abs=0.5)
    assert p.width == pytest.approx(100 * config.NECKLACE_WIDTH_RATIO, rel=0.01)


def test_necklace_follows_head_tilt():
    p = necklace_placement(fake_face(angle_deg=20))
    assert p.angle == pytest.approx(20, abs=0.5)


def test_earrings_symmetric_and_outside_face():
    face = fake_face()
    left, right = earring_placements(face)
    assert left.point[0] < face[F["yuz_sol"]][0]
    assert right.point[0] > face[F["yuz_sag"]][0]
    assert left.point[1] == pytest.approx(right.point[1], abs=0.5)
    assert left.point[1] > face[F["yuz_sol"]][1]


def test_crown_above_forehead():
    face = fake_face()
    assert crown_placement(face).point[1] < face[F["alin_ust"]][1]


def test_ring_between_root_and_pip_and_perpendicular():
    hand = fake_hand(up=True)
    p = ring_placement(hand, "Yüzük parmağı")
    assert hand[14][1] < p.point[1] < hand[13][1]
    assert p.angle == pytest.approx(0, abs=0.5)
    assert p.width == pytest.approx(20 * config.RING_WIDTH_RATIO, rel=0.01)


@pytest.mark.parametrize("finger", list(config.FINGERS))
def test_ring_every_finger(finger):
    root, _ = config.FINGERS[finger]
    p = ring_placement(fake_hand(), finger)
    assert p.point[0] == pytest.approx(fake_hand()[root][0], abs=0.5)


def test_bracelet_on_arm_side_of_wrist():
    hand = fake_hand(up=True)
    p = bracelet_placement(hand)
    assert p.point[1] > hand[0][1]
    hand_down = fake_hand(up=False)
    assert bracelet_placement(hand_down).point[1] < hand_down[0][1]


def test_catalog_has_all_kinds_with_alpha():
    cat = load_catalog()
    assert set(cat) == set(KIND_LABELS)
    for kind, items in cat.items():
        assert items, f"{kind} için takı yok (python -m scripts.make_jewelry)"
        for it in items:
            assert it.image.shape[2] == 4
            assert it.anchor == DEFAULT_ANCHORS[kind]


def test_apply_jewelry_changes_pixels_and_reports_missing():
    cat = load_catalog()
    frame = np.full((480, 400, 3), 120, np.uint8)
    det = Detections(faces=[fake_face()], hands=[])
    sel = Selection(kolye=cat["kolye"][0], kupe=cat["kupe"][0], yuzuk=cat["yuzuk"][0])
    out, notes = apply_jewelry(frame, det, sel)
    assert (out != frame).any()
    assert (frame == 120).all()
    assert any("El bulunamadı" in n for n in notes)
    assert not any("Yüz" in n for n in notes)


def test_apply_jewelry_nothing_selected_returns_copy():
    frame = np.zeros((50, 50, 3), np.uint8)
    out, notes = apply_jewelry(frame, Detections(), Selection())
    assert (out == frame).all() and notes == []


def test_smoother_averages_and_resets():
    sm = Smoother(alpha=0.5)
    a = Detections(faces=[np.zeros((478, 2), np.float32)])
    b = Detections(faces=[np.full((478, 2), 10, np.float32)])
    sm(a)
    assert sm(b).faces[0][0, 0] == pytest.approx(5)
    assert len(sm(Detections()).faces) == 0


def test_item_from_upload_png_bytes():
    import cv2
    from src.catalog import item_from_upload
    img = np.full((100, 100, 3), 255, np.uint8)
    cv2.circle(img, (50, 50), 20, (30, 120, 200), -1)
    ok, buf = cv2.imencode(".png", img)
    item = item_from_upload(buf.tobytes(), "yuzuk", "Test")
    assert item.kind == "yuzuk" and item.image.shape[2] == 4
    with pytest.raises(ValueError):
        item_from_upload(b"bozuk", "yuzuk")


def test_nose_stud_on_nose_and_tikka_on_forehead():
    from src.tryon import nose_placement, tikka_placement
    face = fake_face()
    face[F["burun_ucu"]] = (200, 205)
    face[F["burun_kanat_sol"]] = (185, 215)
    p = nose_placement(face)
    assert 185 <= p.point[0] <= 200 and 205 <= p.point[1] <= 215
    t = tikka_placement(face)
    assert t.point[1] <= face[F["alin_ust"]][1]
    assert t.point[0] == pytest.approx(200, abs=1)


def test_every_kind_can_be_applied():
    from src.tryon import KIND_FIELDS
    cat = load_catalog()
    assert set(KIND_FIELDS) == set(KIND_LABELS)
    frame = np.full((480, 400, 3), 120, np.uint8)
    hand = fake_hand()
    det = Detections(faces=[fake_face()], hands=[hand])
    for kind, field in KIND_FIELDS.items():
        for item in cat[kind]:
            sel = Selection(**{field: item})
            out, notes = apply_jewelry(frame, det, sel)
            assert (out != frame).any(), f"{item.name} görüntüye çizilmedi"
            assert notes == []
