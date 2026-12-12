"""Train and evaluate face recognition on a folder dataset.

Example:
  python train_evaluate.py --data data/lfw --detector yunet --methods lbph sface
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from facerec import recognizers
from facerec.detection import get_detector
from facerec.evaluation import (apply_threshold, calibrate_threshold, compute_metrics,
                                confusion_matrix, threshold_curve)
from facerec.preprocessing import load_dataset, make_splits
from facerec.visualize import (plot_confusion, plot_detections, plot_predictions,
                               plot_threshold_curve)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/lfw")
    ap.add_argument("--detector", default="yunet", choices=["haar", "yunet", "none"])
    ap.add_argument("--methods", nargs="+", default=["lbph", "sface"], choices=list(recognizers.REGISTRY))
    ap.add_argument("--min-images", type=int, default=8, help="min usable photos per person")
    ap.add_argument("--max-per-person", type=int, default=0, help="cap photos per person (0 = all)")
    ap.add_argument("--unknown-fraction", type=float, default=0.2, help="share of people held out as 'unknown'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--models-dir", default="models", help="where trained models are saved")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)

    # 1. Load + preprocess ---------------------------------------------------------------------
    print(f"[1/3] Detecting faces with '{args.detector}' ...")
    t0 = time.time()
    samples, stats = load_dataset(args.data, get_detector(args.detector), args.max_per_person)
    print(f"      {stats.detected}/{stats.total_images} images had a face "
          f"({stats.detection_rate:.1%}) in {time.time() - t0:.1f}s")
    plot_detections([s.path for s in samples], [s.box for s in samples], out / f"detections_{args.detector}.png")

    splits, known, unknown = make_splits(samples, args.min_images, args.unknown_fraction, seed=args.seed)
    tr, va, te = splits["train"], splits["val"], splits["test"]
    print(f"      known people: {len(known)} | unknown people: {len(unknown)} | "
          f"train/val/test faces: {len(tr.labels)}/{len(va.labels)}/{len(te.labels)}")

    # 2. Train + evaluate every method ---------------------------------------------------------
    results = {"detector": args.detector,
               "detection": {"images": stats.total_images, "faces_found": stats.detected,
                             "detection_rate": stats.detection_rate},
               "n_known_people": len(known), "n_unknown_people": len(unknown),
               "split_sizes": {k: int(len(v.labels)) for k, v in splits.items()}, "methods": {}}
    for method in args.methods:
        print(f"[2/3] {method}: training ...")
        rec = recognizers.create(method)
        t0 = time.time(); rec.fit(tr.chips, tr.labels); fit_s = time.time() - t0

        pv, dv = rec.query(va.chips)
        thr = calibrate_threshold(va.labels, pv, dv)           # threshold chosen on validation only
        t0 = time.time(); pt, dt = rec.query(te.chips); q_s = time.time() - t0
        m = compute_metrics(te.labels, pt, dt, thr)
        m.update(train_seconds=fit_s, ms_per_face=1000 * q_s / max(len(te.labels), 1))
        results["methods"][method] = m

        decided = apply_threshold(pt, dt, thr)
        plot_confusion(confusion_matrix(te.labels, decided, len(known)), known,
                       out / f"confusion_{method}.png", f"{method}: confusion matrix (row-normalised)")
        ts, fars, frrs = threshold_curve(te.labels, pt, dt)
        plot_threshold_curve(ts, fars, frrs, thr, out / f"threshold_{method}.png", f"{method}: FAR / FRR")
        plot_predictions(te.chips, te.labels, decided, known, out / f"predictions_{method}.png",
                         f"{method}: test predictions (green = correct)")
        recognizers.save_model(rec, f"{args.models_dir}/{method}", known, thr, args.detector)
        print(f"      closed-set acc {m['closed_set_accuracy']:.1%} | open-set acc {m['open_set_accuracy']:.1%} | "
              f"FN {m['false_negatives']} | FP {m['false_positives']} | misID {m['misidentified']}")

    # 3. Save report ---------------------------------------------------------------------------
    (out / "results.json").write_text(json.dumps(results, indent=2))
    pct = lambda v: "n/a" if v is None else f"{v:.1%}"
    lines = [f"# Results (detector: {args.detector}, seed {args.seed})", "",
             f"Face detection rate: {pct(stats.detection_rate)} ({stats.detected}/{stats.total_images} images). "
             f"Known people: {len(known)}, unknown people: {len(unknown)}.", "",
             "| Method | Closed-set acc. | Open-set acc. | Correct | Misidentified | False negatives | "
             "False positives | FPR (unknown accepted) | ms/face |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k, m in results["methods"].items():
        lines.append(f"| {k} | {pct(m['closed_set_accuracy'])} | {pct(m['open_set_accuracy'])} | "
                     f"{m['correct_accept']}/{m['n_known_test']} | {m['misidentified']} | "
                     f"{m['false_negatives']} | {m['false_positives']}/{m['n_unknown_test']} | "
                     f"{pct(m['false_positive_rate'])} | {m['ms_per_face']:.1f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("[3/3] Done. See results/summary.md and the PNGs in results/")


if __name__ == "__main__":
    main()
