"""Convert DeepPCB annotations to YOLO format.

DeepPCB layout:
    PCBData/trainval.txt, PCBData/test.txt   lines: "<img>.jpg <ann>.txt"
    groupXXXX/XXXX/<id>_test.jpg               defective image (640x640)
    groupXXXX/XXXX/<id>_temp.jpg               defect-free template
    groupXXXX/XXXX_not/<id>.txt                lines: "x1,y1,x2,y2,type" (type 1..6)

Output (YOLO):
    data/processed/deeppcb/{images,labels}/{train,val,test}/<id>.{jpg,txt}
    labels: "<class> <cx> <cy> <w> <h>" normalised to [0, 1]

Also copies the defect-free templates to data/processed/deeppcb/templates/,
used later for the anomaly-detection model (normal samples).
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path

IMG_SIZE = 640  # all DeepPCB images are 640x640
NUM_CLASSES = 6


def parse_annotation(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line in path.read_text().strip().splitlines():
        parts = [p for p in re.split(r"[,\s]+", line.strip()) if p]
        if len(parts) != 5:
            continue
        x1, y1, x2, y2, t = map(int, parts)
        cls = t - 1
        if not 0 <= cls < NUM_CLASSES:
            raise ValueError(f"Unexpected defect type {t} in {path}")
        cx = (x1 + x2) / 2 / IMG_SIZE
        cy = (y1 + y2) / 2 / IMG_SIZE
        w = (x2 - x1) / IMG_SIZE
        h = (y2 - y1) / IMG_SIZE
        boxes.append((cls, cx, cy, w, h))
    return boxes


def read_split(pcb_root: Path, list_file: str) -> list[tuple[Path, Path]]:
    pairs = []
    for line in (pcb_root / list_file).read_text().strip().splitlines():
        img_rel, ann_rel = line.split()
        img = pcb_root / img_rel
        img = img.with_name(img.stem + "_test.jpg")  # list refers to <id>.jpg
        pairs.append((img, pcb_root / ann_rel))
    return pairs


def write_split(pairs: list[tuple[Path, Path]], out: Path, split: str) -> int:
    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    tpl_dir = out / "templates"
    for d in (img_dir, lbl_dir, tpl_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_boxes = 0
    for img, ann in pairs:
        stem = img.stem.removesuffix("_test")
        shutil.copy2(img, img_dir / f"{stem}.jpg")
        template = img.with_name(f"{stem}_temp.jpg")
        if template.exists():
            shutil.copy2(template, tpl_dir / f"{stem}.jpg")
        boxes = parse_annotation(ann)
        n_boxes += len(boxes)
        (lbl_dir / f"{stem}.txt").write_text(
            "\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes)
            + "\n"
        )
    return n_boxes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/raw/DeepPCB/PCBData"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/deeppcb"))
    ap.add_argument("--val-frac", type=float, default=0.15, help="fraction of trainval held out for val")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)

    trainval = read_split(args.src, "trainval.txt")
    test = read_split(args.src, "test.txt")
    random.Random(args.seed).shuffle(trainval)
    n_val = int(len(trainval) * args.val_frac)
    splits = {"train": trainval[n_val:], "val": trainval[:n_val], "test": test}

    for name, pairs in splits.items():
        n_boxes = write_split(pairs, args.out, name)
        print(f"{name:5s}: {len(pairs):5d} images, {n_boxes:6d} boxes")
    print(f"Wrote YOLO dataset to {args.out}")


if __name__ == "__main__":
    main()
