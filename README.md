# Vial Defect Detection: MLOps Pipeline

ITU BDS MLOps (Autumn 2026) group project.

We took the course's two Python notebooks (training and deployment) and turned them into a reproducible, automated pipeline:

- the notebook code is split into Python modules with tests
- a **Dagger pipeline written in Go** runs everything inside containers
- a **GitHub Actions workflow** runs that pipeline on every push and pull request, then uploads and validates the trained model

The model is a small convolutional neural network (`SimpleCNN`). It classifies photos of pharmaceutical glass vials as **clean (0)** or **defective (1)**. The images come from the ICPR 2024 *"Identifying Impurities in Liquids of Pharmaceutical Vials"* dataset; see [`docs/pharmaceutical-vial-dataset.md`](docs/pharmaceutical-vial-dataset.md).

---

## Architecture

![Project architecture](docs/project-architecture.png)

```
GitHub Actions (.github/workflows/pipeline.yml)
│
├── test      dagger call test                     → pytest suite
├── train     dagger call train export ...         → model.pkl, uploaded as the "model" artifact
├── validate  course model-validator action        → checks predictions on known images
└── deploy    (in progress, see Deployment)       → DigitalOcean endpoint
```

Every job runs the **same Dagger functions** you can run on your own machine. The workflow is a thin wrapper around Dagger, so "works locally" means "works in CI".

---

## Repository structure

```
.
├── .github/workflows/
│   └── pipeline.yml          # GitHub Actions: test → train → validate
├── pipeline/                 # Dagger module (Go)
│   └── main.go               # Base, Data, Train, Test functions
├── dagger.json               # Dagger module config (engine v0.21.9, source: pipeline/)
├── py_files/
│   ├── training/             # Training code (split from notebooks/01_training.ipynb)
│   │   ├── train.py          # Entry point: data → train → evaluate → MLflow → model.pkl
│   │   ├── requirements.txt  # Python dependencies for training
│   │   ├── pytest.ini
│   │   ├── src/
│   │   │   ├── config.py           # Paths, hyperparameters, S3 settings
│   │   │   ├── data/
│   │   │   │   └── make_dataset.py     # Downloads images from S3, loads metadata
│   │   │   ├── features/
│   │   │   │   └── build_features.py   # Transforms, Dataset, train/val/test split, DataLoaders
│   │   │   ├── models/
│   │   │   │   ├── model.py            # SimpleCNN architecture
│   │   │   │   ├── train_model.py      # Training loop, threshold tuning, evaluation
│   │   │   │   └── wrapper.py          # MLflow pyfunc wrapper used for inference
│   │   │   └── utils/mlflow_utils.py   # MLflow setup
│   │   └── tests/            # pytest suite (model, data split, transforms)
│   └── deployment/           # Serving code (split from notebooks/02_deployment.ipynb)
│       ├── deploy.py         # Select/promote the model in MLflow and export it
│       ├── serve.py          # Starts the FastAPI app + MLflow scoring server
│       └── src/
│           ├── config_deploy.py
│           ├── deploy/       # registry.py (model selection), export.py
│           └── serve/        # app.py (/health, /invocations, /drift), drift.py
├── data/                     # DVC-tracked metadata (*.csv.dvc); images are not in git
├── .dvc/                     # DVC config and cache for the metadata files
├── infra/digitalocean/
│   └── app.yaml              # DigitalOcean App Platform spec
├── notebooks/                # Original course notebooks (kept for reference)
└── docs/                     # Diagrams and dataset documentation
```

Each package follows the [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) conventions (`data/make_dataset.py`, `features/build_features.py`, `models/train_model.py`). Training and serving are **two separate packages** on purpose: they run in separate containers with different dependencies, matching the two groups of Dagger functions in the architecture diagram.

---

## Data and artifact management

| What | How it is managed |
|---|---|
| Image metadata (`data/images/metadata.csv`, `data/test/metadata.csv`) | Versioned with **DVC**. Git stores only the small `.dvc` pointer files; the `Data` Dagger function restores the CSVs with `dvc checkout`. |
| Raw images | Downloaded at training time from the course's public S3 bucket (`make_dataset.py`). Never committed. Cached between local runs in a Dagger cache volume. |
| Trained model and metrics | Produced by the pipeline, never committed (see `.gitignore`). Locally they are exported to `.dagger-out/`; in CI the model is uploaded as a GitHub Actions artifact named `model`. |
| Experiment tracking | **MLflow** (SQLite backend). Params, metrics and the registered model `cnn_model` (alias `best`, stage `Staging`) are stored in `mlflow-state/`. |

---

## How to run

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) (running)
- [Dagger CLI **v0.21.9**](https://docs.dagger.io/install). The version is pinned in `dagger.json`.

You do **not** need Python, Go or any Python packages on your machine: everything runs inside containers.

Run all commands from the repository root.

### 1. Run the tests

```bash
dagger call --progress=plain test
```

Expected result: `4 passed`.

| Test file | What it checks |
|---|---|
| `test_model.py` | `SimpleCNN` returns one output per image (shape `4×1` for a batch of 4) |
| `test_data.py` | The split is 70/15/15, and no image appears in two sets (no data leakage) |
| `test_transforms.py` | A full-size photo becomes a `3×64×64` tensor |

The tests use fake data, so they need no downloads and finish in seconds once the container is built.

### 2. Train the model and generate the model artifact

```bash
dagger call --progress=plain train export --path=.dagger-out/train
```

The first run takes about 5–10 minutes (it downloads the images and installs PyTorch). Later runs reuse the cache.

This creates:

```
.dagger-out/train/
├── artifacts/
│   ├── model.pkl                  # Self-contained model (cloudpickle), the file the validator checks
│   ├── vial_cnn_model.pth         # PyTorch weights
│   ├── model_results.json         # Accuracy, ROC AUC, confusion matrix on the test split
│   ├── drift_baseline_stats.json  # Baseline statistics used by /drift
│   ├── class_names.json
│   └── image_statistics.json
└── mlflow-state/
    └── mlflow.db                  # MLflow runs and model registry
```

**Why `export --path`?** Dagger functions run in a sandbox and cannot write to your disk. `Train` returns a directory, and `export` is the CLI step that copies it out.

### 3. Look at the results in MLflow

```bash
cd .dagger-out/train/mlflow-state
uvx --python 3.13 mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000 → experiment `vial_image_classification` to see the run's parameters and metrics, and **Models → `cnn_model`** for the registered model. (Use `pip install mlflow` and `mlflow ui ...` instead if you don't have `uv`.)

A local run reached about **82% accuracy and 0.91 ROC AUC** on the test split.

### Dagger functions

| Function | Returns | What it does |
|---|---|---|
| `Base` | Container | `python:3.13-slim` + CPU PyTorch + `py_files/training/requirements.txt` + the training code |
| `Data` | Directory | Restores the DVC-tracked metadata with `dvc checkout` |
| `Train` | Directory | Runs `train.py` on the restored data; returns `artifacts/` and `mlflow-state/` |
| `Test` | String | Installs pytest and runs the test suite |

List them with `dagger functions`.

---

## Continuous integration (GitHub Actions)

`.github/workflows/pipeline.yml` runs on every push to `main`, `develop` and `feature/**`, on pull requests into `main` and `develop`, and manually from the Actions tab ("Run workflow").

| Job | Depends on | What it does |
|---|---|---|
| `test` | none | `dagger call test` |
| `train` | `test` | `dagger call train export --path=output`, then uploads `output/artifacts/model.pkl` as the artifact **`model`** |
| `validate` | `train` | Runs the course's [model validator action](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator) on the `model` artifact |

**Getting the model artifact from CI:** Actions tab → latest *ML pipeline* run → **Artifacts → `model`** at the bottom of the summary page.

---

## Deployment

> in progress

---

## Development workflow

We use **Git Flow**:

- `main`: released code only
- `develop`: integration branch
- `feature/*`, `docs/*`: one branch per task, created from `develop`, merged back through a **pull request** once CI passes
- releases: pull request `develop` → `main`

