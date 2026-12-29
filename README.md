# IRIS 27: does restoring a photo make AI-image detectors call it fake?

[![Quality](https://github.com/adityashirsatrao007/iris-2027/actions/workflows/quality.yml/badge.svg)](https://github.com/adityashirsatrao007/iris-2027/actions/workflows/quality.yml)

**Mostly no.** I restored 1,000 real photographs and scored each one before and
after with the released CNNSpot and UnivFD detectors. The share wrongly flagged as
AI-generated stayed under 2% in every run. The claim this project set out to test
was a jump from 0.5% to 15.9%, and it did not reproduce.

| Detector | Restoration | Flagged before | Flagged after |
|---|---|---:|---:|
| CNNSpot, Blur+JPEG(0.5) | Real-ESRGAN | 0.30% | 0.20% |
| CNNSpot, Blur+JPEG(0.5) | Restormer | 0.30% | 0.30% |
| CNNSpot, Blur+JPEG(0.1) | Real-ESRGAN | 1.20% | 0.90% |
| CNNSpot, Blur+JPEG(0.1) | Restormer | 1.20% | 1.70% |
| UnivFD, CLIP ViT-L/14 | Real-ESRGAN | 0.60% | 1.60% |
| UnivFD, CLIP ViT-L/14 | Restormer | 0.60% | 1.60% |

Rates are at a score threshold of 0.5 on the same 1,000 COCO photographs. UnivFD
does rise, from 6 images in 1,000 to 16. Plain JPEG compression at quality 50 moves
it further, to 2.10%, so the rise is not specific to restoration.

## Can a model tell original, restored and generated apart?

I trained a small classifier, logistic regression on frozen ResNet-50 features,
using 3,000 images (1,000 per class). An original and its restored copy never fall
on different sides of the split.

| Test | Accuracy | Macro AUROC |
|---|---:|---:|
| Three classes, 224 px, mean of 3 seeds | 86.66% ± 1.45% | 0.956 ± 0.004 |
| Three classes, 128 px | 82.29% | 0.926 |
| Three classes, all images from one benchmark | 78.57% | 0.900 |

The last row is the stricter test. In the first two, real photos come from COCO and
generated ones from GenImage, so the model can partly learn the source instead of
the generation artefacts. When a generator family is left out of training, mean
AUROC for real against generated is 0.978, with GLIDE the hardest at 0.932.

Confidence intervals, calibration and the full list of threats to validity are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## Try it

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints.txt

# with images in data/raw/original, data/raw/restored and data/raw/generated
python scripts/make_manifest.py --input data/raw --output data/manifest.csv --seed 42
python scripts/train_probe.py --manifest data/manifest.csv --output results/probe_128 --size 128
python scripts/make_report.py --predictions results/probe_128/predictions.csv --output results/probe_128
```

[`docs/USAGE.md`](docs/USAGE.md) covers the Gradio demo, the FastAPI service, GPU
and Colab runs, and importing Hugging Face datasets.

## Data

| Class | Source | Count |
|---|---|---:|
| Original | COCO val2017 | 1,000 |
| Restored | The same photos through Real-ESRGAN, resampled to input size | 1,000 |
| Generated | GenImage: BigGAN, VQDM, GLIDE and ADM, 250 each | 1,000 |

Licences, revisions and limits are in [`docs/DATASETS.md`](docs/DATASETS.md).

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check iris27 service projects tests
```

These need no model weights or GPU. CI runs them on every push and pull request,
and also builds the `Dockerfile` and checks `/health` in the container.

## Repository layout

| Path | Purpose |
|---|---|
| `iris27/` | Data, metrics and seeding code |
| `scripts/` | Data preparation, training, evaluation and the demo |
| `service/` | FastAPI inference service |
| `results/` | The result files behind the numbers above |
| `docs/` | Results, usage, protocol, architecture and model card |
| `projects/` | Two companion projects: a [RAG evaluation lab and an MCP provenance server](projects/README.md) |
| `paper/` | LaTeX source and figures |
| `tests/` | Fast checks that run in CI |
