# Model card — IRIS 27 three-class provenance probe

This card describes the checkpoint the HTTP service serves by default when
`IRIS27_DETECTOR=probe`. It is deliberately narrower than the paper's claims.

## Model

| Field | Value |
|---|---|
| Task | Three-class single-image classification: `original`, `restored`, `generated` |
| Backbone | ImageNet-pretrained ResNet-50, frozen, `fc` replaced with identity |
| Head | scikit-learn classifier fitted on 2048-d pooled features, serialised with joblib |
| Input | RGB, resized to 256 then centre-cropped to 224, ImageNet normalization |
| Checkpoint | `results/probe_224_seed_summary` artifacts; not committed (see `.gitignore`) |
| Version | `0.1.0` (`ServiceSettings.model_version`) |

The probe is the cheap, reproducible path (`scripts/train_probe.py`). The
full-fine-tuning path (`scripts/train.py`) is not what the reported numbers or
the service use.

## Training data

| Class | Source | Count |
|---|---|---|
| original | COCO val2017 (`simopippa/reduced_coco_1000_val2017`) | 1,000 |
| restored | Real-ESRGAN `realesr-general-x4v3`, resampled to input size | 1,000 |
| generated | GenImage: BigGAN, VQDM, GLIDE, ADM (250 each) | 1,000 |

Splits are by source image, never by patch. See `docs/DATASETS.md`.

## Metrics (224 px, 3 seeds)

| Metric | Value |
|---|---|
| Accuracy | 86.66% ± 1.45% |
| Macro-F1 | 86.42% ± 1.08% |
| AUROC | 0.956 ± 0.004 |
| Unseen-generator mean AUROC | 0.978 |

These are the same numbers as `docs/RESULTS.md`; the service does not add new
measurements.

## Intended use

- Demonstrating a reproducible provenance classifier behind a real HTTP contract.
- Research on restoration-induced provenance errors.

## Out of scope

- **Not** a general AI-image detector. `generated` means "resembles the four
  GenImage generators in training", not "any synthetic image".
- **Not** forensic evidence. No calibration guarantee, no adversarial
  robustness claim, no provenance of edits.
- **Not** a claim that restoration inflates false positives — that hypothesis
  was tested and **not** reproduced (`docs/RESULTS.md`).

## Limitations

- Distribution shift to unseen generators and unseen restorers degrades accuracy;
  the held-out-generator AUROC above is the honest upper bound available.
- The service has no live-endpoint measurement in this repository; CI exercises
  the contract with a stub detector, not the real checkpoint.
- No bias audit across demographics, languages, or capture devices.
