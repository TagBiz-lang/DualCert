
from __future__ import annotations
import sys, json, csv
from pathlib import Path
import numpy as np
_trap = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

#  CONFIG 
PROJECT_ROOT = Path("/home/Tawa/ExplainGuardAI/explainguard_clean")
PRETRAINED   = PROJECT_ROOT / "models" / "pretrained"
DATASETS = [
    (PROJECT_ROOT / "data/raw/cicddos2019_dataset.csv",
     "transformer_cicddos2019_dataset_best.pt"),
    (PROJECT_ROOT / "data/raw/CIC-IoT2023-dataset.csv",
     "transformer_cic_iot2023_dataset_best.pt"),
    (PROJECT_ROOT / "data/raw/workinghours_merged.csv",
     "transformer_workinghours_merged_best.pt"),
]
N_SAMPLES = 200          # samples per dataset for faithfulness curves
IG_STEPS  = 32           # reference path-integrated IG steps
OUT = Path("artifacts"); OUT.mkdir(exist_ok=True)


# ----------------------------- model + data -------------------------------- #
def build_model(input_dim, num_classes):
    import torch  # noqa
    sys.path.insert(0, str(PROJECT_ROOT))
    from src.core.models import TabularTransformer
    return TabularTransformer(input_dim, hidden_dim=256, num_heads=8,
                              num_layers=4, num_classes=num_classes)


def load_samples(csv_path, n):
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    df = pd.read_csv(csv_path, nrows=200_000)
    for junk in ["Unnamed: 0", "Unnamed:0", "index"]:
        if junk in df.columns:
            df = df.drop(columns=[junk])
    label_col = next((c for c in ["Label", "label", "Class", "class"]
                      if c in df.columns), df.columns[-1])
    LabelEncoder().fit_transform(df[label_col].astype(str))
    feat = df.drop(columns=[label_col]).select_dtypes(include=["number"])
    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = StandardScaler().fit_transform(feat.to_numpy(np.float32)).astype(np.float32)
    idx = np.random.RandomState(42).choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx]


# --------------------------- attribution methods --------------------------- #
def _grad(model, x, c, torch):
    x = x.clone().detach().requires_grad_(True)
    out = model(x); model.zero_grad(set_to_none=True)
    out[0, c].backward()
    return x.grad.detach()[0]


def attr_fpig(model, row, torch):
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    c = int(model(x).argmax(1))
    g = _grad(model, (x * 0.5), c, torch)
    a = (x[0].detach() * g).abs().cpu().numpy()
    return a / (a.max() + 1e-12), c


def attr_gradxinput(model, row, torch):
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    c = int(model(x).argmax(1))
    g = _grad(model, x, c, torch)
    a = (x[0].detach() * g).abs().cpu().numpy()
    return a / (a.max() + 1e-12), c


def attr_deeplift_approx(model, row, torch):
    # reference-based grad*delta (DeepLIFT rescale approx with zero baseline)
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    c = int(model(x).argmax(1))
    g = _grad(model, (x * 0.5), c, torch)
    a = ((x[0].detach() - 0.0) * g).abs().cpu().numpy()
    return a / (a.max() + 1e-12), c


def attr_ig(model, row, torch, steps=IG_STEPS):
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    c = int(model(x).argmax(1))
    grads = []
    for t in np.linspace(1.0 / steps, 1.0, steps):
        g = _grad(model, (x * float(t)), c, torch)
        grads.append(g)
    avg = torch.stack(grads).mean(0)
    a = (x[0].detach() * avg).abs().cpu().numpy()
    return a / (a.max() + 1e-12), c, (x[0].detach() * avg).cpu().numpy()


# --------------------------- faithfulness metrics -------------------------- #
def deletion_insertion(model, row, attr, c, torch, steps=20):
    """Deletion: zero features high->low, watch class prob fall (lower AUC=better).
       Insertion: add features high->low into a zero input (higher AUC=better)."""
    order = np.argsort(-np.abs(attr))
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    base = torch.zeros_like(x)
    def prob(v):
        with torch.no_grad():
            return float(torch.softmax(model(v), 1)[0, c])
    n = len(order); cut = np.linspace(0, n, steps + 1).astype(int)
    del_curve, ins_curve = [prob(x)], [prob(base)]
    xd = x.clone(); xi = base.clone()
    for j in range(steps):
        sel = order[cut[j]:cut[j + 1]]
        xd[0, sel] = 0.0
        xi[0, sel] = x[0, sel]
        del_curve.append(prob(xd)); ins_curve.append(prob(xi))
    return float(_trap(del_curve) / steps), float(_trap(ins_curve) / steps)


def infidelity(model, row, attr, c, torch, n_pert=20, sigma=0.1):
    """Lower is better: E[(attr.dot(perturbation) - (F(x)-F(x-pert)))^2]."""
    x = torch.tensor(row, device=DEV).unsqueeze(0)
    def prob(v):
        with torch.no_grad():
            return float(torch.softmax(model(v), 1)[0, c])
    fx = prob(x); errs = []
    rng = np.random.RandomState(0)
    a = attr / (np.linalg.norm(attr) + 1e-12)
    for _ in range(n_pert):
        d = rng.randn(len(row)).astype(np.float32) * sigma
        approx = float(a @ d)
        actual = fx - prob(x - torch.tensor(d, device=DEV).unsqueeze(0))
        errs.append((approx - actual) ** 2)
    return float(np.mean(errs))


# ------------------------------- main -------------------------------------- #
def main():
    import torch
    global DEV
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"faithfulness_eval (device={DEV})")
    rows = []
    bound_rows = []
    cfa_rows = []
    for csv_path, ckpt in DATASETS:
        if not Path(csv_path).exists() or not (PRETRAINED / ckpt).exists():
            print(f"  [skip] {csv_path}"); continue
        name = Path(csv_path).stem
        X = load_samples(csv_path, N_SAMPLES)
        sd = torch.load(PRETRAINED / ckpt, map_location=DEV, weights_only=False)
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        in_w = sd.get("embedding.weight", sd.get("input_proj.weight"))
        input_dim = in_w.shape[1]
        cls = [k for k in sd if k.startswith("classifier") and k.endswith("weight")]
        num_classes = sd[sorted(cls)[-1]].shape[0]
        if X.shape[1] < input_dim:
            X = np.pad(X, ((0, 0), (0, input_dim - X.shape[1])))
        elif X.shape[1] > input_dim:
            X = X[:, :input_dim]
        model = build_model(input_dim, num_classes).to(DEV); model.load_state_dict(sd); model.eval()
        print(f"  {name}: n={input_dim}, classes={num_classes}")

        methods = {"FPIG": attr_fpig, "GradxInput": attr_gradxinput,
                   "DeepLIFT": attr_deeplift_approx}
        agg = {m: {"del": [], "ins": [], "inf": []} for m in
               list(methods) + ["IG"]}
        fpig_err = []
        cfa_drop = []
        for row in X:
            # baselines + FPIG
            for m, fn in methods.items():
                a, c = fn(model, row, torch)
                d, i = deletion_insertion(model, row, a, c, torch)
                agg[m]["del"].append(d); agg[m]["ins"].append(i)
                agg[m]["inf"].append(infidelity(model, row, a, c, torch))
            # reference IG + bound validation
            a_ig, c_ig, raw_ig = attr_ig(model, row, torch)
            d, i = deletion_insertion(model, row, a_ig, c_ig, torch)
            agg["IG"]["del"].append(d); agg["IG"]["ins"].append(i)
            agg["IG"]["inf"].append(infidelity(model, row, a_ig, c_ig, torch))
            # empirical ||FPIG - IG|| (raw, unnormalized comparison)
            x = torch.tensor(row, device=DEV).unsqueeze(0)
            g_mid = _grad(model, (x * 0.5), c_ig, torch)
            raw_fpig = (x[0].detach() * g_mid).cpu().numpy()
            fpig_err.append(float(np.linalg.norm(raw_fpig - raw_ig)))

        def mean(m, k): return round(float(np.mean(agg[m][k])), 4)
        for m in agg:
            rows.append({"dataset": name, "method": m,
                         "deletion_auc": mean(m, "del"),
                         "insertion_auc": mean(m, "ins"),
                         "infidelity": mean(m, "inf")})
        bound_rows.append({"dataset": name,
                           "mean_emp_err": round(float(np.mean(fpig_err)), 5),
                           "max_emp_err": round(float(np.max(fpig_err)), 5)})
        print(f"    FPIG del/ins/inf = {mean('FPIG','del')}/{mean('FPIG','ins')}/{mean('FPIG','inf')}")
        print(f"    IG   del/ins/inf = {mean('IG','del')}/{mean('IG','ins')}/{mean('IG','inf')}")

    with open(OUT / "faithfulness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump({"faithfulness": rows, "fpig_bound_emp": bound_rows},
              open(OUT / "faithfulness.json", "w"), indent=2)
    print(f"\nWrote {OUT}/faithfulness.csv and .json")


if __name__ == "__main__":
    main()
