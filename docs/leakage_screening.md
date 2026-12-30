# Stage 1, milestone 3: conservative dataset leakage screening

## Why this milestone exists

The first actual Drive audit (619 images) had 429 training, 123 validation, and 67 test images, with 4,677 bounding-box observations. Its exact-byte/annotation checks passed. A separate review of the image manifest found 24 Roboflow original-filename groups present in multiple splits, comprising 48 image rows. This indicates potential augmentation leakage, not proven identical content. Car and rock have only 7 and 2 training annotations and zero test annotations; no explicit empty-label image was present. Do not infer reliability from this dataset.

## Approach

The new `railvision.clean_dataset` module uses the exact prepared audit directory from notebook 02. It verifies image hashes, current box validity/counts, class names and the image manifest. Then it links samples using:

1. Identical SHA-256 bytes.
2. Matching original filename before a Roboflow `.rf.<hex>` export suffix (not arbitrary image numbers).
3. A 128-bit horizontal/vertical grayscale difference hash; compare normal and mirrored variants. Default Hamming threshold is 6 of 128 bits, a heuristic adjustable between 0 and 32.
4. Optional **supplied** independently known recording/route sequence IDs (`split,image,sequence_id` CSV, complete coverage required).

Related images form conservative transitive groups. If a group appears across splits, retain all members in its highest-priority original split (**test > validation > training**) and exclude the lower-priority members from the new copy. No image changes split, and no original images/labels are removed, edited, pixel-transformed, or replaced. The original audit and ZIP remain intact. The screen is limited to 5,000 images to bound pair comparisons; larger datasets need indexed matching. The group and pair reports provide traceability. Perceptual comparison may wrongly group similar railway scenes or miss crops, edits, near-duplicates or same-recording frames. Review sample pairs and source IDs before training. A passed audit is not evidence of independent source groups, permissions or railway performance.

The new copy is audited again with the milestone-2 checks. If any required split/class disappears or other blockers arise, no trainable YAML is published. Class coverage uses heuristic flags (`absent`, `sparse` for fewer than 20 train or 10 eval boxes, `present` otherwise); these are discussion flags, **not** sufficient sample counts or safety targets. Do not rebalance by moving held-out data, copying rare examples into evaluation, or fabricating annotations/backgrounds. Obtain additional independently sourced images of road vehicles, two-wheelers, debris and empty-track scenes; verify human review and route/session separation.

## Run from Colab

Open [Notebook 03](https://colab.research.google.com/github/avanish-chaurasiya/RailVision-AI/blob/develop/stage1-leakage-screening/notebooks/03_dataset_leakage_screening.ipynb), save a separate copy in Drive, and run through section 4. No additional dataset download is required. It points to the existing audit folder and writes a new timestamped folder under `MyDrive/RailVision-AI/datasets/cleaned/`. Edit `AUDIT_DIR` only if using a different completed milestone-2 audit.

```bash
python -m pip install -r requirements-data.txt
python -m railvision.clean_dataset --audit-dir datasets/prepared/audit_run --output-dir datasets/cleaned/run_001
```

Optional known-source metadata: `--groups-csv path/to/groups.csv`. It must contain one row per manifest image: `split,image,sequence_id`. Prefer verified original recording/route IDs. Never infer sequence IDs solely from numbered filenames. A supplied CSV's factual provenance remains manual.

Outputs: `cleaning.json`, `decisions.csv`, `suspect_pairs.csv`, `class_coverage.csv`, and the second audit under `verified/`. Original candidates are retained separately at the source; no deleted files. `verified/dataset/data.yaml` exists only after a passing second audit. The training cell is disabled by default and requires explicit manual review of licenses, sample pairs, label coverage and source separation; any subsequent metric is exploratory, not reliable performance evidence. A clean result may still be inadequate to train all classes.
