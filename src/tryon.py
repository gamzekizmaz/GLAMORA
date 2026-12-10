from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .catalog import ALIN, BILEKLIK, HIZMA, KOLYE, KUPE, TAC, YUZUK, JewelryItem
from .landmarks import Detections
from .overlay import angle_between, distance, place, recolor

F = config.FACE_IDX


@dataclass
class Placement:
    point: tuple[float, float]
    width: float
    angle: float


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array([0.0, 1.0], np.float32)


def face_geometry(face: np.ndarray):
    face_w = distance(face[F["yuz_sol"]], face[F["yuz_sag"]])
    face_h = distance(face[F["alin_ust"]], face[F["cene_alt"]])
    down = _unit(face[F["cene_alt"]] - face[F["alin_ust"]])
    roll = angle_between(face[F["sol_goz_dis"]], face[F["sag_goz_dis"]])
    return face_w, face_h, down, roll


def necklace_placement(face: np.ndarray, size: float = 1.0) -> Placement:
    face_w, face_h, down, roll = face_geometry(face)
    chin = face[F["cene_alt"]]
    point = chin + down * face_h * config.NECKLACE_DROP_RATIO
    return Placement(tuple(point), face_w * config.NECKLACE_WIDTH_RATIO * size, roll)


def earring_placements(face: np.ndarray, size: float = 1.0) -> list[Placement]:
    face_w, face_h, down, roll = face_geometry(face)
    width = face_w * config.EARRING_WIDTH_RATIO * size
    out = []
    for edge, jaw, side in ((F["yuz_sol"], F["cene_sol"], -1), (F["yuz_sag"], F["cene_sag"], 1)):
        right = np.array([down[1], -down[0]])
        drop = min(face_h * config.EARRING_DROP_RATIO, distance(face[edge], face[jaw]) * 0.8)
        lobe = face[edge] + down * drop + side * right * face_w * config.EARRING_OUT_RATIO
        out.append(Placement(tuple(lobe), width, roll))
    return out


def crown_placement(face: np.ndarray, size: float = 1.0) -> Placement:
    face_w, face_h, down, roll = face_geometry(face)
    top = face[F["alin_ust"]] - down * face_h * config.CROWN_LIFT_RATIO
    return Placement(tuple(top), face_w * config.CROWN_WIDTH_RATIO * size, roll)


def nose_placement(face: np.ndarray, size: float = 1.0) -> Placement:
    face_w, face_h, down, roll = face_geometry(face)
    point = 0.75 * face[F["burun_kanat_sol"]] + 0.25 * face[F["burun_ucu"]]
    return Placement(tuple(point), face_w * config.NOSE_WIDTH_RATIO * size, roll)


def tikka_placement(face: np.ndarray, size: float = 1.0) -> Placement:
    face_w, face_h, down, roll = face_geometry(face)
    top = face[F["alin_ust"]] - down * face_h * config.TIKKA_LIFT_RATIO
    return Placement(tuple(top), face_w * config.TIKKA_WIDTH_RATIO * size, roll)


def ring_placement(hand: np.ndarray, finger: str = "Yüzük parmağı", size: float = 1.0) -> Placement:
    root, pip = config.FINGERS[finger]
    neighbor = {13: 9, 9: 13, 5: 9, 17: 13}[root]
    a, b = hand[root], hand[pip]
    point = a + (b - a) * config.RING_POSITION
    width = distance(hand[root], hand[neighbor]) * config.RING_WIDTH_RATIO * size
    angle = angle_between(a, b) - 90.0
    return Placement(tuple(point), width, angle)


def bracelet_placement(hand: np.ndarray, size: float = 1.0) -> Placement:
    wrist, middle = hand[config.HAND_IDX["bilek"]], hand[config.HAND_IDX["orta_kok"]]
    hand_w = distance(hand[config.HAND_IDX["isaret_kok"]], hand[config.HAND_IDX["serce_kok"]])
    arm_dir = _unit(wrist - middle)
    point = wrist + arm_dir * distance(wrist, middle) * config.BRACELET_BACK_RATIO
    angle = angle_between(wrist, middle) - 90.0
    return Placement(tuple(point), hand_w * config.BRACELET_WIDTH_RATIO * size, angle)


@dataclass
class Selection:
    kolye: JewelryItem | None = None
    kupe: JewelryItem | None = None
    tac: JewelryItem | None = None
    hizma: JewelryItem | None = None
    alin: JewelryItem | None = None
    yuzuk: JewelryItem | None = None
    bileklik: JewelryItem | None = None
    finger: str = "Yüzük parmağı"
    tint: str = "Orijinal"
    scale: float = 1.0
    shadow: bool = True


def _put(frame, item: JewelryItem, p: Placement, sel: Selection, cache: dict):
    key = (id(item.image), item.image.shape, sel.tint)
    if key not in cache:
        cache[key] = recolor(item.image, sel.tint)
    place(frame, cache[key], p.point, p.width, p.angle, item.anchor, shadow=sel.shadow)


_TINT_CACHE: dict = {}


def apply_jewelry(frame: np.ndarray, det: Detections, sel: Selection) -> tuple[np.ndarray, list[str]]:
    out = frame.copy()
    notes = []
    need_face = any(x is not None for x in (sel.kolye, sel.kupe, sel.tac, sel.hizma, sel.alin))
    need_hand = any(x is not None for x in (sel.yuzuk, sel.bileklik))
    if need_face and not det.faces:
        notes.append("Yüz bulunamadı: kolye/küpe/taç için yüzün görünmesi gerekiyor.")
    if need_hand and not det.hands:
        notes.append("El bulunamadı: yüzük/bileklik için elin görünmesi gerekiyor.")

    for face in det.faces:
        if sel.kolye is not None:
            _put(out, sel.kolye, necklace_placement(face, sel.scale * sel.kolye.size), sel, _TINT_CACHE)
        if sel.kupe is not None:
            for p in earring_placements(face, sel.scale * sel.kupe.size):
                _put(out, sel.kupe, p, sel, _TINT_CACHE)
        if sel.alin is not None:
            _put(out, sel.alin, tikka_placement(face, sel.scale * sel.alin.size), sel, _TINT_CACHE)
        if sel.hizma is not None:
            _put(out, sel.hizma, nose_placement(face, sel.scale * sel.hizma.size), sel, _TINT_CACHE)
        if sel.tac is not None:
            _put(out, sel.tac, crown_placement(face, sel.scale * sel.tac.size), sel, _TINT_CACHE)
    for hand in det.hands:
        if sel.bileklik is not None:
            _put(out, sel.bileklik, bracelet_placement(hand, sel.scale * sel.bileklik.size), sel, _TINT_CACHE)
        if sel.yuzuk is not None:
            _put(out, sel.yuzuk, ring_placement(hand, sel.finger, sel.scale * sel.yuzuk.size), sel, _TINT_CACHE)
    return out, notes


KIND_FIELDS = {KOLYE: "kolye", KUPE: "kupe", TAC: "tac", YUZUK: "yuzuk", BILEKLIK: "bileklik",
               HIZMA: "hizma", ALIN: "alin"}
