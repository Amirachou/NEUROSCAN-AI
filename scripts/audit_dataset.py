"""Check BRISC-like dataset folders, class counts and segmentation pairing."""
import argparse, json
from pathlib import Path
EXT={".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
CLASSES=("glioma","meningioma","pituitary","no_tumor")


def imgs(path):
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in EXT) if path.is_dir() else []


def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-root",required=True); a=p.parse_args()
    root=Path(a.data_root)
    if not root.is_dir(): raise SystemExit(f"Data root does not exist: {root}")
    report={"root":str(root.resolve()),"classification":{},"segmentation":{},"warnings":[]}
    for split in ("train","test"):
        base=root/"classification_task"/split
        report["classification"][split]={c:len(imgs(base/c)) if (base/c).is_dir() else None for c in CLASSES}
        if any(v is None for v in report["classification"][split].values()):
            report["warnings"].append(f"Missing class folder(s) in classification/{split}")
        seg=root/"segmentation_task"/split
        im,ma=imgs(seg/"images"),imgs(seg/"masks")
        si,sm={x.stem for x in im},{x.stem for x in ma}
        report["segmentation"][split]={"images":len(im),"masks":len(ma),
            "paired":len(si&sm),"images_without_masks":len(si-sm),"masks_without_images":len(sm-si)}
    out=Path("reports/dataset_audit.json"); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__": main()
