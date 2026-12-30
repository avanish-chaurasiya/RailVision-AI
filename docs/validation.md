# Data and validation plan — milestone 1

## Data preparation

The pretrained COCO model is a baseline for common objects. It is not trained for Indian railways. Railway scenes include tiny distant objects, unusual debris, animals, partial occlusions and weather/lighting not necessarily represented in COCO.

Candidate sources for a later data acquisition review: RailSem19 (segmentation), OSDaR23 (multisensor rail sequences), Rail-DB (rail detection) and authorized local footage for Indian railway signals. These have not been downloaded, converted, or validated here. Verify access, permitted uses, annotation types, and provenance before using any dataset. No Kaggle credentials are necessary for this baseline. Keep videos and checkpoints in Drive, never commit tokens or restricted data.

For optional YOLO detection training, prepare a dataset with bounding-box labels (`class_id x_center y_center width height`, all coordinates normalized), unique class IDs, matching images/labels and a documented ontology. Example structure (example names only):

```text
datasets/railway_obstacles/
  data.yaml
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

Example `data.yaml` (replace `path` and class names with your approved dataset values):

```yaml
path: /content/drive/MyDrive/RailVision-AI/datasets/railway_obstacles
train: images/train
val: images/val
test: images/test
names:
  0: person
  1: animal
  2: vehicle
  3: debris
```

Before training: check matching label files, image sizes and aspect ratios, out-of-range box coordinates/classes, duplicate and near-duplicate images, class imbalance, weather/lighting and occlusion coverage. Review false labels and unlabeled obstacles. Split groups by video/route/session; keep a held-out test split unavailable for tuning. Ensure you have genuinely negative background scenes. Maintain a dataset manifest (origin, license, version, route/session, split, weather, annotations). Do not mix training samples into an independently reported test metric.

## Evaluation and gates

1. **Smoke:** run 120 frames on an authorized short video, confirm nonempty output and valid logs, compare manual polygon with the video. Try speed 0 and 40; verify flags. Try a bad file and preexisting output folder. This is plumbing validation, not detection accuracy.
2. **Model validation:** annotated held-out railway frames and separately grouped video sequences; report class-specific precision, recall, AP/mAP, confusion/false alarms, misses by weather, distance band and occlusion (including the challenge's up-to-25% occlusion target). Record thresholds, model version, dataset versions, sample counts and uncertainty. Log all false negatives. A finite sample with no misses is not a guarantee of zero false negatives in service.
3. **Advisory validation:** compare predicted zone flags against independently annotated hazard zones and ground truth, include adjacent tracks, curved tracks, stationary/moving simulated speed, off-zone objects and partially visible objects. Static image-plane geometry cannot validate 2.5 m.
4. **Performance:** measure model warm-up separately, end-to-end processing and warning latency, hardware versions and per-frame percentiles. Video-file runtime is not proof of live edge latency.
5. **Future physical validation:** only under authorized railway engineering/test arrangements using calibrated optical/thermal hardware and known reference targets, distances, weather visibility, actual speed and FogPASS associations. Do not deploy this prototype on a live locomotive or use it to authorize a train movement.

## Open official requirements (from the user's challenge statement)

| Weather | Max train speed | Normal visibility | Target obstacle detection range | Target signal detection range |
| --- | ---: | ---: | ---: | ---: |
| Clear | 160 km/h | Horizon limited | 1000 m | 1000 m |
| Mild fog | 160 km/h | 300 m | 500 m | 550 m |
| Dense fog | 95 km/h | 100 m | 250 m | 280 m |
| Extreme fog | 20 km/h | 5 m | 30 m | 40 m |

Other official targets include a 2.5 m danger zone either side of the track, timely distinct audio alerts by obstacle and all signal aspects, red-aspect alert on failure to detect the relevant aspect, minimum false positives, zero false negatives, optical/thermal sensing, FogPASS integration, power-up health monitoring requiring driver acknowledgement, 15-day recording, both-end mounting and industrial hardware/regulatory compliance. All remain unvalidated or unimplemented in this milestone. It is not sufficient to show object bounding boxes to demonstrate compliance. Hardware/safety work requires qualified railway engineering and independent validation.
