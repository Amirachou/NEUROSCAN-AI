# NEUROSCAN AI
**Brain MRI tumor classification, segmentation and explainable AI**

NEUROSCAN AI is a research and portfolio project for medical-image AI. It combines:
- Four-class MRI classification (glioma, meningioma, pituitary, no_tumor)
- Tumor-region segmentation with a U-Net baseline
- Grad-CAM visual explanations for the classifier
- A FastAPI inference service
- Reproducible training, evaluation and data-audit scripts

> **Research-use notice:** This project is an educational/research prototype, not a medical device. It must not be used to diagnose, screen, triage, or guide treatment. Model outputs are not clinical probabilities or medical advice.

## Dataset

The initial target dataset is [BRISC 2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025/). Download it yourself and extract it under `data/raw/brisc2025/`. Do not commit the dataset, patient data, or trained weights to Git.

Expected layout (the audit script reports deviations):
```
data/raw/brisc2025/
  classification_task/
    train/{glioma,meningioma,pituitary,no_tumor}/
    test/{glioma,meningioma,pituitary,no_tumor}/
  segmentation_task/
    train/{images,masks}/
    test/{images,masks}/
```

Dataset access, license and citation conditions must be checked on the dataset's official page before use. The dataset's published description should be cited in any academic work.

## Quick start

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/audit_dataset.py --data-root data/raw/brisc2025
```

Train a baseline classifier:
```bash
python -m src.training.train_classifier --data-root data/raw/brisc2025/classification_task/train --output-dir artifacts/classifier --epochs 10
```

Evaluate a saved checkpoint:
```bash
python -m src.training.evaluate_classifier --data-root data/raw/brisc2025/classification_task/test --checkpoint artifacts/classifier/best.pt --output-dir reports/classifier
```

Train segmentation (requires paired image/mask folders):
```bash
python -m src.training.train_segmentation --image-dir data/raw/brisc2025/segmentation_task/train/images --mask-dir data/raw/brisc2025/segmentation_task/train/masks --output artifacts/segmentation/unet.pt
```

Run the API:
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000/docs.

## Repository map

- `src/data/`: dataset loading and preprocessing
- `src/models/`: classifier, U-Net and Grad-CAM
- `src/training/`: train/evaluate entry points
- `src/api/`: FastAPI service
- `scripts/`: dataset audit and utility scripts
- `tests/`: automated tests
- `configs/`: reproducible default configuration
- `reports/`: generated evaluation outputs (not committed)

## Scientific and evaluation safeguards

- Keep the official test split untouched until final evaluation.
- Never report metrics until they have been produced by a real run.
- Record random seeds, package versions, split definitions and checkpoint hashes.
- BRISC documentation indicates image-level dataset organization; verify whether patient identifiers and patient-independent splits are available. If not, patient-level independence cannot be claimed and potential subject leakage must be discussed.
- Report classification metrics (macro F1, balanced accuracy, per-class precision/recall, confusion matrix) and segmentation metrics (Dice, IoU) separately.
- Grad-CAM is a visualization aid, not proof that a model reasons correctly.

## Development

```bash
pytest -q
ruff check .
```

## License

No license has been selected yet. Until one is added, all rights are reserved by default. Check dataset licensing separately; a code license does not grant rights to redistribute the dataset.

## Download the dataset

The dataset is hosted on Kaggle and requires Kaggle authentication. Configure Kaggle locally, then run:

```bash
python scripts/download_dataset.py
python scripts/audit_dataset.py --data-root data/raw/brisc2025
```

Never commit Kaggle API credentials, MRI files or trained model weights.

## Launch the interactive demo

```bash
streamlit run app/streamlit_app.py
```

The Streamlit interface loads `artifacts/classifier/best.pt` and provides class scores plus Grad-CAM. These outputs are research visualizations, not medical conclusions.

Segmentation evaluation:

```bash
python -m src.training.evaluate_segmentation --image-dir data/raw/brisc2025/segmentation_task/test/images --mask-dir data/raw/brisc2025/segmentation_task/test/masks --checkpoint artifacts/segmentation/unet.pt
```


## BRISC 2025 dataset verification

The supplied archive was checked against its manifest: 15,586 manifest records, zero missing files, zero file-size mismatches and zero SHA-256 mismatches.

| Split | Classification | Segmentation image-mask pairs |
|---|---:|---:|
| Train | 5,000 | 3,933 |
| Test | 1,000 | 860 |

Actual classification counts (train/test): glioma 1,147/254; meningioma 1,329/306; pituitary 1,457/300; no_tumor 1,067/140. The segmentation subset contains only the three tumor classes, not no_tumor. All segmentation image filenames had matching masks. Masks are binarized at intensity 128 to remove faint antialiased edge pixels.

See `reports/brisc2025_dataset_audit.json` for the audit. **Training has not yet been run**, so no accuracy, F1, Dice or IoU claims are made.

## Kaggle GPU training notebook

Open `notebooks/BRISC2025_Training_Kaggle.ipynb`, attach BRISC 2025 via Kaggle **Add Input**, select a GPU accelerator, and run all cells. It trains the classifier and U-Net, evaluates only after training on the official test partitions, and packages checkpoints and metrics into `NEUROSCAN_AI_results.zip`. Internet must be enabled if ImageNet pretrained weights are desired.
