"""Download BRISC 2025 from Kaggle using local Kaggle authentication."""
import argparse
import shutil
from pathlib import Path

DATASET = "briscdataset/brisc2025"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/brisc2025")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    if destination.exists() and any(destination.iterdir()) and not args.force:
        raise SystemExit(f"{destination} is not empty. Use --force to replace it.")
    try:
        import kagglehub
    except ImportError as exc:
        raise SystemExit("Install requirements first: pip install -r requirements.txt") from exc
    print(f"Downloading Kaggle dataset {DATASET} ...")
    source = Path(kagglehub.dataset_download(DATASET))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)
    print(f"Dataset copied to: {destination}")
    print("Next: python scripts/audit_dataset.py --data-root data/raw/brisc2025")


if __name__ == "__main__":
    main()
