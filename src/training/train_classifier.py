"""ResNet18 training with stratified validation split; official test is never used here."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from tqdm import tqdm
from src.data.datasets import BrainMRIFolderDataset
from src.models.classifier import build_classifier

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",required=True); p.add_argument("--output-dir",default="artifacts/classifier")
    p.add_argument("--epochs",type=int,default=15); p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--image-size",type=int,default=224); p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--workers",type=int,default=2); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--val-fraction",type=float,default=.15); p.add_argument("--pretrained",action="store_true")
    a=p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); pin=device.type=="cuda"
    norm=transforms.Normalize((.485,.456,.406),(.229,.224,.225))
    train_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(8),transforms.ToTensor(),norm])
    eval_tf=transforms.Compose([transforms.Resize((a.image_size,a.image_size)),transforms.ToTensor(),norm])
    train_all=BrainMRIFolderDataset(a.data_root,train_tf); eval_all=BrainMRIFolderDataset(a.data_root,eval_tf)
    labels=np.asarray([y for _,y in train_all.samples]); idx=np.arange(len(labels))
    tr,va=train_test_split(idx,test_size=a.val_fraction,random_state=a.seed,stratify=labels)
    tl=DataLoader(Subset(train_all,tr.tolist()),batch_size=a.batch_size,shuffle=True,num_workers=a.workers,pin_memory=pin,persistent_workers=a.workers>0)
    vl=DataLoader(Subset(eval_all,va.tolist()),batch_size=a.batch_size,shuffle=False,num_workers=a.workers,pin_memory=pin,persistent_workers=a.workers>0)
    model=build_classifier(len(train_all.classes),pretrained=a.pretrained).to(device)
    counts=np.bincount(labels,minlength=len(train_all.classes)); w=len(labels)/(len(counts)*np.maximum(counts,1))
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=2)
    scaler=torch.amp.GradScaler("cuda",enabled=pin)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); best=-1.; history=[]
    for ep in range(a.epochs):
        model.train(); loss_sum=correct=seen=0
        for x,y in tqdm(tl,desc=f"Train {ep+1}/{a.epochs}"):
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=pin): z=model(x); loss=loss_fn(z,y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_sum+=loss.item()*len(y); correct+=(z.argmax(1)==y).sum().item(); seen+=len(y)
        model.eval(); val_loss=0.; yt=[]; yp=[]
        with torch.no_grad():
            for x,y in vl:
                x,y=x.to(device),y.to(device)
                with torch.autocast(device_type=device.type,enabled=pin): z=model(x); loss=loss_fn(z,y)
                val_loss+=loss.item()*len(y); yt.extend(y.cpu().tolist()); yp.extend(z.argmax(1).cpu().tolist())
        f1=float(f1_score(yt,yp,average="macro")); row={"epoch":ep+1,"train_loss":loss_sum/max(seen,1),"train_accuracy":correct/max(seen,1),"val_loss":val_loss/max(len(va),1),"val_macro_f1":f1}
        history.append(row); print(json.dumps(row)); sched.step(f1)
        if f1>best:
            best=f1; torch.save({"model_state_dict":model.state_dict(),"classes":train_all.classes,"image_size":a.image_size,"seed":a.seed,"validation_macro_f1":best,"epoch":ep+1},out/"best.pt")
    (out/"history.json").write_text(json.dumps(history,indent=2)); (out/"training_config.json").write_text(json.dumps(vars(a),indent=2))
    print(f"Best validation macro-F1: {best:.4f}; checkpoint: {out/'best.pt'}")
if __name__=="__main__": main()
