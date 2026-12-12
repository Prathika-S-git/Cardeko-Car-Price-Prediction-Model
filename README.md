# Face Recognition System (OpenCV: detection → alignment → recognition)

An end-to-end face recognition pipeline with an **open-set** evaluation: it must recognise enrolled
people *and* reject strangers. Two recognition approaches are implemented and compared:

| Stage | Options |
|---|---|
| Detection | **Haar cascade** (classical), **YuNet** (CNN, also gives 5 landmarks), or `none` for pre-cropped faces |
| Alignment | 5-point similarity transform to a 112×112 template (YuNet) or margin-crop + resize (Haar) |
| Recognition | **LBPH** (Local Binary Pattern Histograms, classical) vs **SFace** (deep 128-d embedding + cosine distance, 1-NN) |
| Unknown handling | A distance threshold, calibrated on a validation set, turns "nearest person" into accept/reject |

## Project structure
```
facerec/detection.py       Haar / YuNet / whole-image detectors, model auto-download
facerec/preprocessing.py   dataset loading, face alignment, open-set train/val/test split
facerec/recognizers.py     LBPH and SFace recognizers, save/load
facerec/evaluation.py      threshold calibration, FAR/FRR, accuracy, confusion matrix
facerec/visualize.py       figures for the report
prepare_lfw.py             downloads the LFW dataset into data/lfw/<person>/*.jpg
train_evaluate.py          train + evaluate + produce results/ (main entry point)
recognize.py               demo on an image, video file or webcam
tests/test_smoke.py        offline plumbing test on synthetic data
```

## Dataset
Default: **LFW (Labeled Faces in the Wild)** via scikit-learn: real-world celebrity photos with varied pose,
lighting and expression. `prepare_lfw.py` keeps people with ≥20 photos (default cap: the 60 most-photographed).
**You can use your own data** (e.g. photos of classmates, with consent): put them in
`data/<name>/<person>/*.jpg`, one folder per person, ≥8 photos each, and pass `--data data/<name>`.

### Preprocessing
1. Read each image (OpenCV, BGR).
2. Detect faces, keep the **largest** one; images with no detection are skipped and counted (detection rate is reported).
3. Align/crop to a **112×112** chip (landmark alignment for YuNet; 15% margin crop for Haar).
4. LBPH only: grayscale → 100×100 → CLAHE (illumination normalisation). SFace uses the BGR chip directly.

### Evaluation protocol (open-set)
* ~20% of identities are held out as **unknown** (never trained on); half calibrate the threshold (validation), half are for testing.
* For known people, photos are split per person: ~50% train / 20% val / 30% test.
* The threshold minimises FAR+FRR on **validation only**; the test set is touched once.

Metrics: closed-set accuracy (nearest enrolled person, no rejection), open-set accuracy, correct accepts,
**misidentifications**, **false negatives** (known person rejected), **false positives** (stranger accepted),
plus confusion matrix and FAR/FRR-vs-threshold curve.

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/test_smoke.py                              # 1. optional sanity check (offline)
python prepare_lfw.py --min-faces 20 --max-people 60    # 2. download dataset (~200 MB first time)
python train_evaluate.py --data data/lfw --detector yunet --methods lbph sface   # 3. train + evaluate
python train_evaluate.py --data data/lfw --detector haar --methods lbph sface    # 4. (optional) compare detectors

python recognize.py --model models/sface --image my_photo.jpg --output results/demo.jpg   # 5. demo
python recognize.py --model models/sface --webcam
```
The YuNet and SFace ONNX models (~0.3 MB / ~37 MB) download automatically from OpenCV Zoo into `models/`
on first use. If you are offline, download them manually from the URLs in `facerec/detection.py`.

Outputs in `results/`: `summary.md` (table to paste below), `results.json`, `detections_<detector>.png`,
`confusion_<method>.png`, `threshold_<method>.png`, `predictions_<method>.png`.

## Results
> Run step 3 and paste `results/summary.md` and the figures here, e.g. `![confusion](results/confusion_sface.png)`.
> (Numbers are not pre-filled: they must come from *your* run.)

## Discussion template: what to look for
* **LBPH vs SFace.** Expect SFace to be markedly better on LFW because its embeddings are learned from millions of faces and
  tolerate pose/lighting changes; LBPH relies on local texture and is sensitive to alignment and illumination. LBPH trains in
  seconds and needs no GPU or model download.
* **Haar vs YuNet.** Haar misses non-frontal, small or occluded faces (lower detection rate) and can fire on non-faces;
  YuNet is more robust and its landmarks enable alignment, which usually improves recognition.
* **Threshold trade-off.** Lowering the threshold reduces false positives (strangers accepted) but raises false negatives; see `threshold_*.png`.
  Security-style systems favour fewer false positives.
* **Challenges to discuss:** pose/lighting/expression variation, class imbalance in LFW (few people dominate), small
  per-person training sets, undetected faces, threshold calibration with few unknown identities, bias across demographics.
* **Possible improvements:** stronger models (ArcFace/FaceNet), data augmentation, multiple enrolment images per person
  averaged into a template, liveness/anti-spoofing, video temporal smoothing, k-fold / repeated random splits for tighter error bars,
  fairness audit across groups.

## Ethics
Only use photos of people who consented. Face recognition can be biased and misused; this project is for learning.
