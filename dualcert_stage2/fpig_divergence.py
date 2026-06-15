#!/usr/bin/env python3
"""
fpig_divergence.py -- answers Reviewer point 2 with data.

Measures how much FPIG (midpoint-evaluated input x gradient) actually DIFFERS from
plain Gradient x Input on the real models. With a zero baseline the two coincide
exactly only if the gradient is identical at x and at the midpoint x/2; they diverge
where the model is nonlinear along that path. We quantify:
  - mean cosine similarity and Spearman rank rho between FPIG and Grad x Input
  - fraction of samples whose top-k feature SET differs
This lets the paper state honestly whether FPIG is a meaningful variant or a rebrand.

Run from the stage2 folder (edit CONFIG to match), inside your venv:
    python3 fpig_divergence.py
Outputs -> artifacts/fpig_divergence.{csv,json}
"""
import sys, json, csv
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("/home/Tawa/ExplainGuardAI/explainguard_clean")
PRETRAINED   = PROJECT_ROOT / "models" / "pretrained"
DATASETS = [
    (PROJECT_ROOT/"data/raw/cicddos2019_dataset.csv","transformer_cicddos2019_dataset_best.pt"),
    (PROJECT_ROOT/"data/raw/CIC-IoT2023-dataset.csv","transformer_cic_iot2023_dataset_best.pt"),
    (PROJECT_ROOT/"data/raw/workinghours_merged.csv","transformer_workinghours_merged_best.pt"),
]
N=200; TOPK=10; OUT=Path("artifacts"); OUT.mkdir(exist_ok=True)

def load_samples(csv_path,n):
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    df=pd.read_csv(csv_path,nrows=200_000)
    for j in ["Unnamed: 0","Unnamed:0","index"]:
        if j in df.columns: df=df.drop(columns=[j])
    lc=next((c for c in ["Label","label","Class","class"] if c in df.columns),df.columns[-1])
    feat=df.drop(columns=[lc]).select_dtypes(include=["number"]).replace([np.inf,-np.inf],np.nan).fillna(0.0)
    X=StandardScaler().fit_transform(feat.to_numpy(np.float32)).astype(np.float32)
    idx=np.random.RandomState(42).choice(len(X),size=min(n,len(X)),replace=False)
    return X[idx]

def grad(model,x,c,torch):
    x=x.clone().detach().requires_grad_(True)
    out=model(x); model.zero_grad(set_to_none=True); out[0,c].backward()
    return x.grad.detach()[0]

def main():
    import torch
    from scipy.stats import spearmanr
    sys.path.insert(0,str(PROJECT_ROOT))
    from src.core.models import TabularTransformer
    dev="cuda" if torch.cuda.is_available() else "cpu"
    rows=[]
    for csv_path,ckpt in DATASETS:
        if not Path(csv_path).exists() or not (PRETRAINED/ckpt).exists():
            print(f"  [skip] {csv_path}"); continue
        name=Path(csv_path).stem; X=load_samples(csv_path,N)
        sd=torch.load(PRETRAINED/ckpt,map_location=dev,weights_only=False)
        sd=sd.get("state_dict",sd) if isinstance(sd,dict) else sd
        in_w=sd.get("embedding.weight",sd.get("input_proj.weight")); idim=in_w.shape[1]
        cls=[k for k in sd if k.startswith("classifier") and k.endswith("weight")]
        ncl=sd[sorted(cls)[-1]].shape[0]
        if X.shape[1]<idim: X=np.pad(X,((0,0),(0,idim-X.shape[1])))
        elif X.shape[1]>idim: X=X[:,:idim]
        m=TabularTransformer(idim,hidden_dim=256,num_heads=8,num_layers=4,num_classes=ncl).to(dev)
        m.load_state_dict(sd); m.eval()
        cos=[]; rho=[]; topk_diff=0
        for row in X:
            x=torch.tensor(row,device=dev).unsqueeze(0); c=int(m(x).argmax(1))
            g_mid=grad(m,x*0.5,c,torch); g_x=grad(m,x,c,torch)
            fpig=(x[0].detach()*g_mid).abs().cpu().numpy()
            gxi =(x[0].detach()*g_x ).abs().cpu().numpy()
            if fpig.max()>0: fpig=fpig/fpig.max()
            if gxi.max()>0:  gxi =gxi /gxi.max()
            denom=(np.linalg.norm(fpig)*np.linalg.norm(gxi))+1e-12
            cos.append(float(fpig@gxi/denom))
            rho.append(float(spearmanr(fpig,gxi).statistic))
            if set(np.argsort(-fpig)[:TOPK])!=set(np.argsort(-gxi)[:TOPK]): topk_diff+=1
        rows.append({"dataset":name,"n_features":idim,
                     "mean_cosine_FPIG_vs_GxI":round(float(np.nanmean(cos)),4),
                     "mean_spearman_FPIG_vs_GxI":round(float(np.nanmean(rho)),4),
                     "frac_topk_set_differs":round(topk_diff/len(X),4)})
        print("  ",rows[-1])
    with open(OUT/"fpig_divergence.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(rows,open(OUT/"fpig_divergence.json","w"),indent=2)
    print(f"\nWrote {OUT}/fpig_divergence.csv -- send it to decide the FPIG framing.")

if __name__=="__main__": main()
