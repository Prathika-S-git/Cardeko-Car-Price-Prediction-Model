"""Run a trained model on an image, a video file, or a webcam.

  python recognize.py --model models/sface --image photo.jpg --output results/demo.jpg
  python recognize.py --model models/sface --video clip.mp4 --output results/demo.mp4
  python recognize.py --model models/sface --webcam            (press q to quit)
"""
import argparse

import cv2
import numpy as np

from facerec.detection import get_detector
from facerec.evaluation import apply_threshold
from facerec.preprocessing import face_chip
from facerec.recognizers import load_model


def annotate(frame, detector, rec, meta):
    for face in detector.detect(frame):
        chip = face_chip(frame, face)
        pred, dist = rec.query(chip[None])
        label = int(apply_threshold(pred, dist, meta["threshold"])[0])
        name = "unknown" if label < 0 else meta["class_names"][label]
        color = (0, 0, 255) if label < 0 else (0, 200, 0)
        x, y, w, h = face.box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{name} ({dist[0]:.2f})", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder saved by train_evaluate.py, e.g. models/sface")
    ap.add_argument("--detector", help="override detector (default: the one used in training)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image"); src.add_argument("--video"); src.add_argument("--webcam", action="store_true")
    ap.add_argument("--output", help="where to save the annotated image/video")
    args = ap.parse_args()

    rec, meta = load_model(args.model)
    detector = get_detector(args.detector or meta["detector"])
    if meta["detector"] == "none" and not args.detector:
        detector = get_detector("haar")  # whole-image mode makes no sense for live frames

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read {args.image}")
        img = annotate(img, detector, rec, meta)
        cv2.imwrite(args.output or "annotated.jpg", img)
        print("saved", args.output or "annotated.jpg")
        return

    cap = cv2.VideoCapture(0 if args.webcam else args.video)
    writer = None
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = annotate(frame, detector, rec, meta)
        if args.output:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
            writer.write(frame)
        if args.webcam:
            cv2.imshow("Face recognition (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
