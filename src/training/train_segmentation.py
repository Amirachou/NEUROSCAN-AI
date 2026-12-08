"""Train U-Net on paired binary image masks."""
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from src.data.datasets import PairedSegmentationDataset
from src.models.unet import UNet


def dice_loss(logits, targets, smooth=1.0):
    probs=torch.sigmoid(logits)
    inter=(probs*targets).sum((1,2,3))
    denom=probs.sum((1,2,3))+targets.sum((1,2,3))
    return 1-((2*inter+smooth)/(denom+smooth)).mean()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image-dir",required=True); p.add_argument("--mask-dir",required=True)
    p.add_argument("--output",default="artifacts/segmentation/unet.pt")
    p.add_argument("--epochs",type=int,default=10); p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--size",type=int,default=256); p.add_argument("--lr",type=float,default=1e-3)
    a=p.parse_args()
    ds=PairedSegmentationDataset(a.image_dir,a.mask_dir,a.size)
    if len(ds)<2: raise ValueError("Need at least two paired samples for train/validation split")
    nv=max(1,int(.15*len(ds))); tr,va=random_split(ds,[len(ds)-nv,nv],generator=torch.Generator().manual_seed(42))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True); vl=DataLoader(va,batch_size=a.batch_size)
    model=UNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); bce=nn.BCEWithLogitsLoss()
    best=float("inf")
    for epoch in range(a.epochs):
        model.train()
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            z=model(x); loss=bce(z,y)+dice_loss(z,y); loss.backward(); opt.step()
        model.eval(); total=n=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(device),y.to(device); z=model(x)
                loss=bce(z,y)+dice_loss(z,y); total+=loss.item()*len(x); n+=len(x)
        score=total/max(n,1); print(f"epoch={epoch+1} val_loss={score:.4f}")
        if score<best:
            best=score; path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True)
            torch.save({"model_state_dict":model.state_dict(),"image_size":a.size},path)


if __name__=="__main__": main()
