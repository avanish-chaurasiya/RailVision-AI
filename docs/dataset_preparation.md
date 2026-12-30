# Stage 1, milestone 2: railway dataset preparation and exploratory fine-tuning

This milestone prepares and audits a YOLO bounding-box dataset before any custom training. It is an experimental workflow, not an operational railway detection system. The baseline real-video run succeeded, but the zero-speed and longer-video validations still need to be run. An audit pass is not proof of data quality, licensing, generalization or safety.

## Suggested starter dataset (not vetted or downloaded)

- Candidate: [Railway Research — Railway track obstacle detection, version 1](https://universe.roboflow.com/railway-research/railway-track-obstacle-detection-gca3w/dataset/1). Its publisher lists 619 exported images, a YOLO11 option and a CC BY 4.0 license. The overview lists 12 labels in six case-variant pairs: person, animal, car, tree, rock and trash. It has little provenance documentation. Verify original image rights, source sequences, annotation coverage and suitability before use. Cite the actual dataset and its sources if used; do not upload it or its weights to this public repository.
- Larger candidate: [RailSem19 original dataset](https://www.wilddash.cc/railsem19), 8,500 annotated railway scenes with segmentation and rail geometry; requires review and appropriate format conversion. [A community detection-format conversion](https://universe.roboflow.com/railsem19/railsem19-pvrkq) exists but must independently be checked against original usage terms and annotations.
- Future multisensor candidate: [OSDaR23](https://data.fid-move.de/dataset/osdar23), [paper](https://arxiv.org/abs/2305.03001). RGB/infrared and other sensor streams with annotations require a separate conversion pipeline.
- Future official comparison: [RAIL-BENCH Object](https://www.mrt.kit.edu/railbench/object_detection.php). The [download directory](https://www.mrt.kit.edu/railbench_data/object_and_rail/) lists a 22 GB image archive; the [source terms](https://www.mrt.kit.edu/railbench_data/README.md) restrict it to academic and non-commercial research. Do not assume it is eligible for a commercialization-oriented submission. It also excludes animals/debris from the target class list. Not selected for the first Colab experiment.

The starter candidate is an exploratory convenience recommendation, not an endorsement or a validated training corpus. If its rights or data quality cannot be confirmed, choose a separately authorized source instead.

## 1. Download and store locally in Drive

Open the candidate version page, sign in if required, use **Download**, select **YOLOv11**/YOLO detection ZIP, and download the ZIP (not code containing credentials). The user may alternatively supply an authorized detection dataset with an equivalent layout. Keep the source ZIP intact at:

```
MyDrive/RailVision-AI/datasets/railway_obstacles_yolo.zip
```

No Kaggle or Roboflow API keys are needed for the audit. Never paste third-party download tokens in the notebook, chat or GitHub. Do not acquire data by entering restricted railway areas or using operational equipment without authorization.

## 2. Audit and preparation

Open [notebook 02 in Colab](https://colab.research.google.com/github/avanish-chaurasiya/RailVision-AI/blob/develop/stage1-dataset-prep/notebooks/02_railway_dataset_and_training.ipynb), save a copy in Drive and run through the EDA section. Use the same active Drive project folder containing the baseline output.

The preparation module supports detection labels containing exactly five fields (`class_id center_x center_y width height`). It supports conventional YOLO split directories (`train/images`, `valid/images`, optional `test/images`, or `images/train`, `images/val`, `images/test`, with equivalent `labels` folders). The supplied `data.yaml` defines the source class IDs; its directory paths are not executed or followed. Sources with other structures require an explicit converter. Archives are extracted to temporary local storage with path traversal, symlink, expansion and entry-count checks. Source files are never edited.

```bash
python -m pip install -r requirements-data.txt
python -m railvision.dataset --source datasets/railway_obstacles_yolo.zip --output-dir datasets/prepared/run_001 --provenance "Railway Research, version 1; publisher declares CC BY 4.0; original rights and sequence provenance pending review"
```

The tool normalizes case and whitespace in class names and remaps class IDs, including duplicate case variants, preserving the original provider's split assignments. No random repartition is performed. It detects missing/orphan labels, broken images, invalid class IDs, malformed/out-of-bounds boxes, missing essential splits, absent training classes, duplicate image bytes across splits, repeated identical annotations, and missing class representation in validation. Explicit empty label files are counted as background; missing label files are blockers, not automatically treated as negative scenes.

Outputs (new timestamped audit directory):

- `audit.json` — split sizes, class mapping, counts, blockers, warnings, provenance and limitations.
- `class_counts.csv` — number of bounding-box annotations by split and class.
- `images.csv` — image dimensions, annotation counts and SHA-256 fingerprints.
- `issues.csv` — each issue and its severity.
- `dataset/data.yaml`, `dataset/images/`, `dataset/labels/` — normalized dataset only created if checks pass.

Exact duplicates between splits block preparation; same-split exact duplicates are warnings. Near duplicates, augmented copies, same-video/route leakage, incomplete bounding boxes, incorrect class decisions and image rights cannot be established by these automated checks. Inspect source metadata and samples, review negative frames, and verify the group separation. If unknown, report the training as exploratory; gather independently grouped footage for evaluation. Do not alter a source dataset merely to force a passing audit.

The EDA plots describe box counts rather than unique physical obstacles; small boxes are defined as normalized box area below 1% of image area (not estimated range). No automatic pseudo-labels from the earlier baseline clip are introduced; keep baseline evaluation footage out of training.

## 3. Exploratory training (opt-in only)

After audit and manual review, the notebook offers a fresh YOLO11n fine-tuning run on the T4 GPU. A separate boolean `DATA_REVIEWED` and provenance field deliberately prevent an accidental training run. Set `RUN_TRAINING=True` only after review. Initial configuration is 30 epochs, 640 px, batch size 8, seed 42 — adjustable starter settings, not tuned hyperparameters. Checkpoint and evaluation results go to Drive. The notebook reports validation metrics, not independent service performance. An independent test result requires a genuinely separate test dataset and review; do not cite a training/validation metric as railway safety accuracy.

To run the custom detector on additional authorized footage afterward, use the baseline pipeline with the trusted checkpoint and `--classes all` (or select supported labels explicitly). Continue keeping the demo polygon and speed simulated; signals, FogPASS, actual 2.5 m boundary, thermal vision, distinct audio warnings and reliability requirements remain open.
