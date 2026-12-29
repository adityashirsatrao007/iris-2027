# Usage guide

Setup, training, the demo, the HTTP service and dataset import. The measured
results are in [`RESULTS.md`](RESULTS.md).

## Setup

Requires Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints.txt
```

`constraints.txt` pins the versions recorded in `results/ENVIRONMENT.json`
when the reported results were produced. Omit it only when intentionally
testing newer libraries.

Put images under `data/raw/original`, `data/raw/restored`, and `data/raw/generated`. Then:

```powershell
python scripts/make_manifest.py --input data/raw --output data/manifest.csv --seed 42
python scripts/train_probe.py --manifest data/manifest.csv --output results/probe_128 --size 128
python scripts/make_report.py --predictions results/probe_128/predictions.csv --output results/probe_128
```

`scripts/run_all.ps1` reproduces the whole data build plus training from an empty checkout.

## Interactive demo

The recommended local presentation demo is a Gradio dashboard. It accepts one
image, creates a Real-ESRGAN preview, and displays the frozen three-class probe
alongside the released CNNSpot synthetic probability:

```powershell
python -m pip install -r requirements.txt
.\scripts\launch_demo.ps1 -Device cuda
```

Open `http://127.0.0.1:7860`. The first analyzed image downloads the official
Real-ESRGAN weight if it is not already present. The UI also shows an amplified
pixel-difference visualization and provides a **Clear local history** button.
History entries are labeled with the uploaded filename and paired `INPUT` and
`RESTORED` outputs. Re-uploading the same file is detected by SHA-256 and is
not saved as a duplicate.
Use `-Share` only when a temporary public link is needed. This UI is a
qualitative demonstration; the fixed paired results in `RESULTS.md`
remain the authoritative measurements. Uploaded history is local and excluded
from Git.

## HTTP inference service

`service/` is a small FastAPI wrapper for one-image inference. It is separate
from the evaluation protocol: the service answers "what does this image look
like to the detector", while `RESULTS.md` remains the authoritative
measurement.

```powershell
python -m pip install -r requirements-service.txt
uvicorn service.app:app --port 8000
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s --data-binary @image.png -H "content-type: image/png" \
     http://127.0.0.1:8000/predict
```

The default backend is `none`: `/health` returns `200` with
`model_loaded: false`, and `/predict` returns `503` rather than inventing a
score. To serve the probe, mount the joblib checkpoint and set
`IRIS27_DETECTOR=probe` and `IRIS27_PROBE_PATH` (see `.env.example`-style
variables in `ARCHITECTURE.md`).

The contract is enforced by `tests/test_service.py`: content-type allowlist,
byte limit, empty and corrupt bodies, the model-less `503`, and a slow-model
`504`. `ARCHITECTURE.md` documents the request lifecycle and error codes;
`MODEL_CARD.md` states what the checkpoint is and is not.

Build the container (no model artifacts needed):

```bash
docker build -t iris27-service .
docker run -p 8000:8000 iris27-service
```

Add `--build-arg INSTALL_TORCH=true` only if the image must run the probe
backend.

## Models

Two training paths are provided:

- `scripts/train_probe.py` — frozen ImageNet ResNet-50 features + logistic-regression head. Runs in minutes on CPU and is the path used for the reported numbers.
- `scripts/train.py` — full fine-tuning of ResNet-50. Needs a GPU to be practical.

## Running on a GPU

The project supports CUDA when a compatible NVIDIA driver and CUDA-enabled
PyTorch are installed. The demo can use the local GPU with `--device cuda`.

Build the uploadable package once:

```powershell
Compress-Archive -Path scripts,src,notebooks,docs,paper,requirements.txt,README.md -DestinationPath dist/iris27_project.zip -Force
```

Then upload `dist/iris27_project.zip` to `notebooks/iris27_colab.ipynb` in Colab
(Runtime → GPU). The notebook installs dependencies, downloads the corpora,
restores, trains, and hands back a zip of `results/`. On a T4 the whole run is
about 25 minutes.

On any CUDA host the driver can also be called directly:

```bash
python notebooks/colab_run.py --stage all --epochs 8
```

Stages are idempotent, so `--stage restore` or `--stage finetune` reruns only that
part. `scripts/restore_images.py` and `scripts/restore_restormer.py` accept
`--device {auto,cpu,cuda}`; `scripts/train.py` and `scripts/train_probe.py` select
CUDA automatically.

## Importing a Hugging Face image dataset

Install the requirements above, then inspect a public dataset and import its image column:

```powershell
python scripts/import_hf.py --dataset OWNER/DATASET --split train --image-column image --output data/raw/generated
```

Use this only when the dataset documentation confirms that the images are AI-generated. The importer records the dataset ID, revision, split, and row index in `metadata.jsonl`; retain that file for the paper's data statement. Kaggle can also be used, but it requires a Kaggle API token and its license/terms must be checked before redistribution. Do not mix datasets or labels without documenting the source.

See `EXPERIMENT_PROTOCOL.md` before collecting paper results. The exact CNNSpot, UnivFD, Restormer, and Real-ESRGAN checkpoints must be obtained from their official repositories and used according to their licenses.
