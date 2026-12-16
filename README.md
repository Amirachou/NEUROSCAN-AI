# NEUROSCAN AI

**Brain MRI tumor classification, segmentation and explainable AI**

NEUROSCAN AI is a research and portfolio prototype combining:

- Four-class MRI image classification (glioma, meningioma, pituitary, no_tumor) with ResNet18.
- Binary foreground segmentation with a U-Net baseline.
- Grad-CAM visualizations for the classifier.
- A Streamlit interface for image upload, model inference and test-set metrics.
- A FastAPI inference service.
- Reproducible training, evaluation and dataset-audit scripts.

> **Research-use notice:** This project is an educational/research prototype, not a medical device. It must not be used to diagnose, screen, triage, or guide treatment. Model outputs are not clinical probabilities or medical advice.

## Dataset

The project was trained and evaluated using [BRISC 2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025/). Dataset access, license and citation conditions must be checked on the dataset's official page before use.

Expected layout:

```
data/raw/brisc2025/
  classification_task/
    train/{glioma,meningioma,pituitary,no_tumor}/
    test/{glioma,meningioma,pituitary,no_tumor}/
  segmentation_task/
    train/{images,masks}/
    test/{images,masks}/
```

The dataset audit for the supplied BRISC 2025 archive reported:

| Split | Classification images | Segmentation image-mask pairs |
|---|---:|---:|
| Train | 5,000 | 3,933 |
| Test | 1,000 | 860 |

Classification train/test counts: glioma 1,147/254; meningioma 1,329/306; pituitary 1,457/300; no_tumor 1,067/140. The segmentation subset contains 860 test image-mask pairs. See `reports/brisc2025_dataset_audit.json` for the dataset audit.

## Training and evaluation results

The supplied Kaggle training run completed 15 epochs for each model. The following metrics were read from the generated evaluation reports:

| Task | Model | Test samples | Metrics |
|---|---|---:|---|
| Classification | ResNet18 | 1,000 | Accuracy 98.30%; macro-F1 98.35%; balanced accuracy 98.51% |
| Segmentation | U-Net | 860 | Dice 79.03%; IoU 71.23% |

Classification per-class F1:

| Class | F1-score |
|---|---:|
| Glioma | 98.61% |
| Meningioma | 97.53% |
| Pituitary | 98.68% |
| No tumor | 98.59% |

These results describe the supplied BRISC 2025 test partitions only. They do not establish generalization to external hospitals, scanners, populations, or clinical workflows. Confirm patient-level independence and possible subject leakage before making scientific claims. Do not interpret these metrics as clinical performance.

## Quick start

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Install the trained checkpoints and reports

The trained model files are intentionally not committed to Git. Download `NEUROSCAN_AI_results.zip` from the Kaggle notebook output and place it in the repository root. Extract it while preserving the folders:

```bash
python -m zipfile -e NEUROSCAN_AI_results.zip .
```

After extraction, these paths should exist:

```
artifacts/classifier/best.pt
artifacts/segmentation/unet.pt
reports/classifier/metrics.json
reports/segmentation/metrics.json
```

### Launch the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The app provides:

1. ResNet18 classification scores for the four dataset classes.
2. Grad-CAM visualization for the classifier.
3. U-Net binary segmentation mask and adjustable overlay.
4. A dashboard showing the saved test-set metrics.

The interface expects the checkpoint and report paths shown above. Optional model-path environment variables are `NEUROSCAN_CLASSIFIER_MODEL` and `NEUROSCAN_SEGMENTATION_MODEL`.

### Run the FastAPI service

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs. The current API exposes classifier inference; the Streamlit app is the interface that combines classification, Grad-CAM and segmentation.

## Reproduce training

Audit the dataset:

```bash
python scripts/audit_dataset.py --data-root data/raw/brisc2025
```

Train the classifier:

```bash
python -m src.training.train_classifier --data-root data/raw/brisc2025/classification_task/train --output-dir artifacts/classifier --epochs 15
```

Evaluate classification:

```bash
python -m src.training.evaluate_classifier --data-root data/raw/brisc2025/classification_task/test --checkpoint artifacts/classifier/best.pt --output-dir reports/classifier
```

Train segmentation:

```bash
python -m src.training.train_segmentation --image-dir data/raw/brisc2025/segmentation_task/train/images --mask-dir data/raw/brisc2025/segmentation_task/train/masks --output artifacts/segmentation/unet.pt --epochs 15
```

Evaluate segmentation:

```bash
python -m src.training.evaluate_segmentation --image-dir data/raw/brisc2025/segmentation_task/test/images --mask-dir data/raw/brisc2025/segmentation_task/test/masks --checkpoint artifacts/segmentation/unet.pt --output reports/segmentation/metrics.json
```

For GPU training, use the Kaggle notebook at `notebooks/BRISC2025_Training_Kaggle.ipynb`, attach BRISC 2025 via **Add Input**, select a GPU accelerator, and enable internet only if needed for package or pretrained-weight downloads.

## Repository map

- `app/`: Streamlit application
- `src/data/`: dataset loading and preprocessing
- `src/models/`: ResNet18 classifier, U-Net and Grad-CAM
- `src/training/`: training and evaluation entry points
- `src/api/`: FastAPI service
- `scripts/`: dataset audit and download utilities
- `notebooks/`: Kaggle training notebook
- `tests/`: automated tests
- `configs/`: default configuration
- `reports/`: generated evaluation outputs

## Scientific and data safeguards

- Keep the official test split untouched until final evaluation.
- Never report metrics unless they come from a completed evaluation run.
- Record seeds, package versions, split definitions and checkpoint hashes.
- Verify whether patient identifiers and patient-independent splits are available. If not, do not claim patient-level independence.
- Grad-CAM is a visualization aid, not proof that a model reasons correctly.
- Do not commit the dataset, patient data, Kaggle credentials or trained model weights to Git.

## Development

```bash
pytest -q
ruff check .
```

## License

No license has been selected yet. Until one is added, all rights are reserved by default. Check dataset licensing separately; a code license does not grant rights to redistribute the dataset.
