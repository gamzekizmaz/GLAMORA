import cv2
import numpy as np

from src import config
from src.catalog import load_catalog
from src.overlay import alpha_blend, resize_to_width


def main():
    items = [it for v in load_catalog().values() for it in v]
    cell, pad = 220, 10
    sheet = np.full((cell + 40, len(items) * cell, 3), (227, 239, 245), np.uint8)
    for i, it in enumerate(items):
        img = it.image
        w = cell - 2 * pad if img.shape[1] >= img.shape[0] else (cell - 2 * pad) * img.shape[1] / img.shape[0]
        img = resize_to_width(img, w)
        x = i * cell + (cell - img.shape[1]) // 2
        y = (cell - img.shape[0]) // 2
        alpha_blend(sheet, img, (x, y))
        label = it.name.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))
        cv2.putText(sheet, label, (i * cell + 10, cell + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(config.ROOT / "assets" / "katalog.png"), sheet)


if __name__ == "__main__":
    main()
