"""Train U-Net on paired BRISC masks with deterministic train/validation split."""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Subset
from src.data.datasets import PairedSegmentationDataset
from src.models.unet import UNet

def dice_loss(logits,targets,smooth=1.):
    probs=torch.sigmoid(logits); dims=(1,2,3)
    inter=(probs*targets).sum(dims); den=probs.sum(dims)+targets.sum(dims)
    return 1-((2*inter+smooth)/(den+smooth)).mean()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--image-dir",required=True); p.add_argument("--mask-dir",required=True)
    p.add_argument("--output",default="artifacts/segmentation/unet.pt")
    p.add_argument("--epochs",type=int,default=15); p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--size",type=int,default=256); p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--workers",type=int,default=2); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--val-fraction",type=float,default=.15); a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=PairedSegmentationDataset(a.image_dir,a.mask_dir,a.size)
    if len(ds)<2: raise ValueError("Need at least two paired samples")
    order=torch.randperm(len(ds),generator=torch.Generator().manual_seed(a.seed)).tolist()
    nv=max(1,int(a.val_fraction*len(ds))); va,tr=order[:nv],order[nv:]
    pin=device.type=="cuda"
    tl=DataLoader(Subset(ds,tr),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=pin)
    vl=DataLoader(Subset(ds,va),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=pin)
    model=UNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    bce=nn.BCEWithLogitsLoss(); scaler=torch.amp.GradScaler("cuda",enabled=pin)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); best=float("inf"); hist=[]
    for ep in range(a.epochs):
        model.train(); ts=tn=0
        for x,y in tl:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=pin): z=model(x); loss=bce(z,y)+dice_loss(z,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ts+=loss.item()*len(x); tn+=len(x)
        model.eval(); vs=vn=0
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(device),y.to(device)
                with torch.autocast(device_type=device.type,enabled=pin): z=model(x); loss=bce(z,y)+dice_loss(z,y)
                vs+=loss.item()*len(x); vn+=len(x)
        row={"epoch":ep+1,"train_loss":ts/max(tn,1),"val_loss":vs/max(vn,1)}; hist.append(row); print(json.dumps(row))
        if row["val_loss"]<best:
            best=row["val_loss"]; torch.save({"model_state_dict":model.state_dict(),"image_size":a.size,"seed":a.seed,"validation_loss":best,"epoch":ep+1},out)
    out.with_name("history.json").write_text(json.dumps(hist,indent=2))
    print(f"Best validation loss: {best:.4f}; checkpoint: {out}")
if __name__=="__main__": main()
