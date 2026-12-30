# RailVision AI

**Stage 1, milestone 1 — offline obstacle-detection proof of concept**  
Indian Railways innovation challenge: AI Supported Front Camera System for Locomotives (`IC0000000170`).

> **Research demo only.** This is not a safety-certified device, a real-time locomotive control or braking system, or a substitute for the loco pilot, trackside signals or operating procedures. Never use its detections, advisories, or absence of detections for operational decisions. No range, braking, recall, latency or hardware-compliance claim is made.

## What works in this milestone

- Recorded-video input, an Ultralytics YOLO11n detection adapter (COCO-pretrained `yolo11n.pt` by default), and annotated MP4 output.
- A default human/animal/vehicle label subset. COCO includes common objects, not every railway hazard or species. No railway-trained weights are included.
- A manually configured normalized polygon for visualizing an **illustrative** image-space zone and marking detected objects whose bottom-center enters it. No track segmentation, calibrated distance, or real 2.5 m boundary yet.
- A constant **simulated** speed input. Zero suppresses visual advisories while retaining detections and zone observations. No speed sensor or train integration.
- Per-frame/detection CSVs, JSON summary and diagnostic log, startup checks for video decoding, model initialization, and writable video output.
- Automatic tests of geometry, advisory rules and logs; codec smoke test using a mock detector; Colab notebook for real inference and optional custom training.

[Open Stage 1 notebook in Google Colab](https://colab.research.google.com/github/avanish-chaurasiya/RailVision-AI/blob/develop/stage1-obstacle-baseline/notebooks/01_stage1_obstacle_baseline.ipynb)

## Quick start (recommended: Colab T4)

1. Open the linked notebook. Select **Runtime → Change runtime type → T4 GPU** and connect.
2. Run the setup cells. Mount Google Drive when Colab asks. Make sure your existing folder is `MyDrive/RailVision-AI`.
3. Add a short, recorded front-facing railway video that you are authorized to use to `MyDrive/RailVision-AI/data/sample.mp4`. Do not record from restricted railway property or interfere with railway operations. For a different file name, edit `SOURCE` in the notebook.
4. Run the inference cell (first 120 frames by default). The initial model may download weights over the internet; no Kaggle token is needed. Outputs go to a new timestamped folder under `MyDrive/RailVision-AI/outputs/`.
5. Review the video and CSVs. Inspect the polygon for your own footage and tune it manually; it is not a measured danger zone.
6. Leave the optional training toggle `RUN_TRAINING=False` until a properly labeled YOLO dataset is prepared. No training is needed for baseline inference.

## Local installation and commands

Requires Python 3.10+ and access to install dependencies. Python 3.11 is used for CI; Colab may provide a different version. An NVIDIA GPU is optional for local inference (CPU is slower). GPU support depends on the PyTorch installation/runtime.

```bash
git clone --branch develop/stage1-obstacle-baseline https://github.com/avanish-chaurasiya/RailVision-AI.git
cd RailVision-AI
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m railvision --help
python -m railvision --source data/sample.mp4 --output-dir outputs/demo_001 --device cpu --max-frames 120
```

The input must already exist, be decodable by OpenCV, have positive FPS and even pixel dimensions. For the T4, use `--device 0`; omit `--max-frames` to process the entire video. Output directory **must not already exist**. Default output is video-only MP4 (`mp4v`) without the input audio. The Colab notebook optionally previews it with FFmpeg H.264 conversion. Never supply untrusted model checkpoints.

Example manual zone and simulated speed:

```bash
python -m railvision --source data/sample.mp4 --output-dir outputs/demo_002 --speed-kmh 40 --zone "0.45,0.40;0.55,0.40;0.93,0.99;0.07,0.99" --confidence 0.25 --image-size 640
```

Zone vertices are ordered around a polygon; coordinates are normalized to the video frame, x to the right and y downward. With `--speed-kmh 0`, in-zone observations remain in the logs but advisories are suppressed. Outside-zone or missing detections **do not mean the line is clear**. The default confidence threshold is a demo setting, not a validated safety threshold. Custom `--weights /path/to/best.pt --classes all` includes every trained class; choose an explicit class list if appropriate.

## Output files

| File | Contents |
| --- | --- |
| `annotated.mp4` | Frame overlays, boxes, zone and visual advisory banner; no original audio |
| `detections.csv` | Frame index (0-based), approximate time in seconds, label, category, confidence, bounding box pixels, zone/advisory flags, simulated speed |
| `frames.csv` | One row for every processed frame, including empty frames; detection/advisory counts and model call duration |
| `summary.json` | Configuration, status, termination reason, counts by class, advisory observations and mean model call duration |
| `run.log` | Start-up checks, progress and error diagnostics |

Each detected box in each frame is one **observation**, not a distinct obstacle or incident. There is no tracking ID yet. Time is nominal frame index/FPS, not a GPS timestamp or exact variable-frame-rate timestamp. Mean model-call duration includes first-call warm-up/pre/post-processing associated with the prediction call, not end-to-end latency or an FPS guarantee. A successful process does **not** prove that anything was detected accurately (or that a video was fully decodable); compare output visually. A decoder stopping before a reported frame count produces a `partial` status and exit code 2. A requested frame limit is recorded separately. Failed runs retain partial outputs with a `failed` summary when possible.

## Custom railway training (optional, not performed)

Prepare an authorized, labeled YOLO-format dataset with a `data.yaml`, training/validation images and labels. Split by recording/route/sequence (not nearby random frames) to reduce leakage. See [dataset and safety notes](docs/validation.md). The notebook fine-tunes a fresh `yolo11n.pt` on the T4 using a conservative 640 px, batch 8, 30 epoch starter configuration. All settings are editable; monitor RAM, VRAM and training metrics. Lower batch size if GPU runs out of memory. Training results and weights are saved to Drive, not GitHub. No accuracy is claimed before held-out evaluation.

## Tests

```bash
python -m unittest discover -s tests -v
python -m compileall -q railvision tests
```

The geometry/reporting tests require only Python. The codec smoke test uses OpenCV and NumPy with a synthetic input and fake detector; it skips if OpenCV or the codec is unavailable. It tests I/O plumbing, not ML performance. The Actions workflow installs codec dependencies without downloading a model. An actual YOLO run must be validated separately in Colab with a suitable recorded video.

## Stage 1 feature status

| Module | Status |
| --- | --- |
| Generic obstacle detection | Implemented adapter; real model inference pending Colab verification |
| Visual advisory + simulated speed gate | Implemented (static illustrative polygon) |
| CSV logs and summary | Implemented |
| Basic automated tests | Implemented |
| Railway-specific training | Notebook support only; dataset/weights pending |
| Dashboard and dedicated event analytics | Pending (structured logs available) |
| Track segmentation, curved track corridor, 2.5 m calibration | Untrained / pending |
| Signal recognition (red/yellow/double-yellow/green) and missing-signal red alert | Not implemented |
| Persistent tracking / distinct audio alerts | Not implemented |
| FogPASS, actual train speed, thermal sensor fusion, visibility/anti-blooming, stabilization | Not implemented |
| Industrial health alarms/acknowledgment, 15-day storage, both-end cameras, IEC/IP/vibration/12-year life | Not implemented or validated |
| Official obstacle/signal detection ranges and zero false negatives | Not demonstrated; unrestricted zero misses cannot be guaranteed by this prototype |

## Documentation and licenses

- [Dataset and validation plan](docs/validation.md)
- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Ultralytics documentation for prediction](https://docs.ultralytics.com/modes/predict/)
- [Ultralytics training documentation](https://docs.ultralytics.com/modes/train/)

No dataset, model checkpoint, raw user video or credential is committed. This repository is public; keep such material out of commits. Review upstream software/model and dataset licensing before publishing weights, using third-party assets, or planning a commercial submission. A project license has not been chosen; the repository's public visibility is not a grant of rights to redistribute third-party material.

## Milestone 2 — dataset preparation and exploratory training

See [dataset preparation instructions](docs/dataset_preparation.md) and [Colab notebook 02](https://colab.research.google.com/github/avanish-chaurasiya/RailVision-AI/blob/develop/stage1-dataset-prep/notebooks/02_railway_dataset_and_training.ipynb). The new dataset audit accepts an authorized YOLO detection ZIP or directory, checks annotations and duplicates, remaps case-variant class IDs, generates EDA tables and creates a normalized dataset only when no blockers are found. No actual railway training dataset or custom checkpoint is included. Run `python -m pip install -r requirements-data.txt` for this workflow and its integration tests. Training stays explicitly opt-in after manual review.

## Milestone 3 — potential leakage screening

[Notebook 03](https://colab.research.google.com/github/avanish-chaurasiya/RailVision-AI/blob/develop/stage1-leakage-screening/notebooks/03_dataset_leakage_screening.ipynb) and [leakage-screening notes](docs/leakage_screening.md) use the existing prepared audit and build a separate cleaned copy. Matching filenames, similar difference hashes and optional confirmed sequence IDs are grouped conservatively; lower-priority split members are quarantined from the copy and remaining classes are re-audited. Neither independent sequence coverage nor safety compliance is implied, and actual fine-tuning remains disabled until review.
