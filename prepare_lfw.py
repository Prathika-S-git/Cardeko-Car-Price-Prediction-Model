"""Download the LFW (Labeled Faces in the Wild) dataset and write it as data/lfw/<person>/<n>.jpg.

Usage:  python prepare_lfw.py --min-faces 20 --max-people 60
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import fetch_lfw_people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-faces", type=int, default=20, help="keep people with at least N photos")
    ap.add_argument("--max-people", type=int, default=60, help="cap the number of identities (0 = all)")
    ap.add_argument("--out", default="data/lfw")
    args = ap.parse_args()

    # Full 250x250 frames (not the tight default crop) so the detectors have real work to do.
    lfw = fetch_lfw_people(min_faces_per_person=args.min_faces, color=True, resize=1.0,
                           slice_=(slice(0, 250), slice(0, 250)))
    names = lfw.target_names
    if args.max_people:
        keep = np.argsort(-np.bincount(lfw.target))[: args.max_people]  # most-photographed people
    else:
        keep = np.arange(len(names))
    out = Path(args.out)
    counts = {}
    for img, t in zip(lfw.images, lfw.target):
        if t not in keep:
            continue
        img = img * 255 if img.max() <= 1.0 else img
        bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)
        d = out / names[t].replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        counts[t] = counts.get(t, 0) + 1
        cv2.imwrite(str(d / f"{counts[t]:03d}.jpg"), bgr)
    print(f"Wrote {sum(counts.values())} images of {len(counts)} people to {out}/")


if __name__ == "__main__":
    main()
