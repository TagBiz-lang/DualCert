"""
fpig_cfa_main.py
ExplainGuard FPIG-CFA Research Pipeline
Loads existing trained models, adds stability analysis,
probabilistic bounds, and adversarial evasion detection.
Giwa T.A. | UTSA PhD Research | May 2026
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ROOT         = Path("/home/Tawa/ExplainGuardAI")
SAVE_DIR     = ROOT / "saved_models"
RESEARCH_DIR = ROOT / "fpig_cfa_research"
RESULTS_DIR  = RESEARCH_DIR / "results"
PLOTS_DIR    = RESEARCH_DIR / "plots"
CERT_DIR     = RESEARCH_DIR / "certificates"

for d in [RESULTS_DIR, PLOTS_DIR, CERT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(RESEARCH_DIR / "src"))

DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
TOP_K          = 10
TAU            = 0.7
ALPHA          = 0.05
EPSILON_VALUES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
N_STAB         = 200
N_DET          = 150
N_PROBES       = 8
PROBE_EPS      = 0.05

print(f"Device: {DEVICE}")

# ── STEP 1: Load artifacts ───────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1: Loading models and data")
print("="*60)

with open(SAVE_DIR / "scaler.pkl",       "rb") as f: scaler        = pickle.load(f)
with open(SAVE_DIR / "label_encoder.pkl","rb") as f: label_encoder = pickle.load(f)
with open(SAVE_DIR / "feature_names.json")    as f: feature_names  = json.load(f)

N_FEATURES = len(feature_names)   # 78
N_CLASSES  = len(label_encoder.classes_)
print(f"  Features: {N_FEATURES}  Classes: {N_CLASSES}")

DATA_PATH = ROOT / "cicids2017.csv"
BALANCED  = ROOT / "balanced_subset.csv"
WORKING   = BALANCED if BALANCED.exists() else DATA_PATH

df = pd.read_csv(WORKING, low_memory=False, on_bad_lines="skip")
df.columns = df.columns.str.strip()
label_col  = df.columns[[c.lower() for c in df.columns].index("label")]
labels     = df[label_col].astype(str).str.strip().str.lower()
df         = df.loc[labels != "nan"].copy()
labels     = labels.loc[labels != "nan"]

X_df = (df.drop(columns=[c for c in [label_col,"source_dataset",
                                       "Source_Dataset"] if c in df.columns],
                errors="ignore")
          .select_dtypes(include=[np.number])
          .replace([np.inf,-np.inf], 0).fillna(0).astype(np.float32))

X      = X_df.to_numpy(dtype=np.float32)
y      = label_encoder.transform(labels.to_numpy())

X_tv, X_test, y_tv, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_tv, y_tv, test_size=0.2, random_state=42, stratify=y_tv)

X_train_sc = scaler.transform(X_train).astype(np.float32)
X_val_sc   = scaler.transform(X_val).astype(np.float32)
X_test_sc  = scaler.transform(X_test).astype(np.float32)
print(f"  Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

# ── Model definitions ────────────────────────────────────────────────────────
class TabularTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_heads=4,
                 num_layers=2, num_classes=6, dropout=0.1):
        super().__init__()
        self.input_proj  = nn.Linear(input_dim, hidden_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers)
        self.classifier  = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.input_proj(x).unsqueeze(1)
        x = self.transformer(x).squeeze(1)
        return self.classifier(x)

class CNNLSTMHybrid(nn.Module):
    def __init__(self, input_dim, cnn_channels=128, lstm_hidden=256,
                 lstm_layers=2, num_classes=6, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, cnn_channels, 3, padding=1),
            nn.BatchNorm1d(cnn_channels), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(cnn_channels, lstm_hidden, lstm_layers,
                            batch_first=True,
                            dropout=dropout if lstm_layers>1 else 0.0)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden,256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, num_classes))
        self.conv_layer = self.cnn[0]

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.cnn(x)
        x = x.permute(0,2,1)
        out, _ = self.lstm(x)
        return self.classifier(out[:,-1,:])

transformer_model = TabularTransformer(
    N_FEATURES, 128, 4, 2, N_CLASSES, 0.1).to(DEVICE)
transformer_model.load_state_dict(
    torch.load(SAVE_DIR/"transformer.pt", map_location=DEVICE,
               weights_only=False))
transformer_model.eval()

cnnlstm_model = CNNLSTMHybrid(
    N_FEATURES, 128, 256, 2, N_CLASSES, 0.3).to(DEVICE)
cnnlstm_model.load_state_dict(
    torch.load(SAVE_DIR/"cnnlstm.pt", map_location=DEVICE,
               weights_only=False))
cnnlstm_model.eval()
print("  Models loaded.")

# ── STEP 2: BAAG + CFA explainers ───────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2: BAAG + CFA explainers")
print("="*60)

class BAGExplainer:
    def __init__(self, model, baseline_value=0.0):
        self.model = model
        self.bv    = baseline_value

    def explain(self, x):
        x   = x.detach().to(DEVICE)
        bl  = torch.full_like(x, self.bv).to(DEVICE)
        xm  = ((x+bl)/2.0).requires_grad_(True)
        self.model.zero_grad()
        self.model(xm).max(dim=1).values.sum().backward()
        attr = (x-bl).detach() * xm.grad.detach()
        return attr.squeeze(0).cpu().numpy()

    def explain_batch(self, X):
        return np.stack([self.explain(X[i:i+1]) for i in range(len(X))])

    def approximation_bound(self, x, epsilon=1e-4):
        x   = x.detach().to(DEVICE)
        bl  = torch.full_like(x, self.bv).to(DEVICE)
        xm  = (x+bl)/2.0
        dsq = ((x-bl)**2).sum().item()
        gs  = []
        for _ in range(2):
            xp = (xm + epsilon*torch.randn_like(xm)).requires_grad_(True)
            self.model.zero_grad()
            self.model(xp).max(dim=1).values.sum().backward()
            gs.append(xp.grad.detach().cpu().numpy())
        lip = float(np.abs(gs[0]-gs[1]).max() / epsilon)
        return (lip/8.0) * dsq

class CFAExplainer:
    def __init__(self, model, model_type="transformer", n_features=None):
        self.model      = model
        self.model_type = model_type
        self.n_features = n_features

    def explain(self, x):
        x = x.detach().to(DEVICE)
        with torch.no_grad():
            self.model(x)
        return (self._cfa_transformer(x) if self.model_type == "transformer"
                else self._cfa_cnnlstm(x))

    def _cfa_transformer(self, x):
        W   = self.model.input_proj.weight.detach().cpu()
        xc  = x.detach().cpu().squeeze(0)
        cfa = W.abs().sum(dim=0).numpy() * xc.abs().numpy()
        return cfa / (cfa.max() + 1e-9)

    def _cfa_cnnlstm(self, x):
        W     = self.model.cnn[0].weight.detach().cpu()
        xconv = x.unsqueeze(1).cpu()
        with torch.no_grad():
            co = torch.relu(torch.nn.functional.conv1d(xconv, W, padding=1))
        ma    = co.squeeze(0).max(dim=1).values
        nf    = x.shape[1]
        cfa   = np.zeros(nf)
        Wa    = W.abs().squeeze(1).numpy()
        for k in range(W.shape[0]):
            ks = Wa.shape[1]
            for j in range(nf):
                cfa[j] += ma[k].item() * Wa[k, min(j,ks-1)]
        return cfa / (np.abs(cfa).max() + 1e-9)

    def explain_batch(self, X):
        return np.stack([self.explain(X[i:i+1]) for i in range(len(X))])

baag_trans = BAGExplainer(transformer_model)
cfa_trans  = CFAExplainer(transformer_model, "transformer", N_FEATURES)
print("  Explainers ready.")

# ── STEP 3: Stability Analysis ───────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3: Explanation Stability Analysis")
print("="*60)

from stability import ExplanationStabilityAnalyzer

sa = ExplanationStabilityAnalyzer(baag_trans, cfa_trans, TOP_K, DEVICE)
stab_results = sa.analyze_epsilon_sweep(
    X_val_sc, EPSILON_VALUES, N_STAB, "gaussian")

rows = []
for eps, res in stab_results.items():
    row = {"epsilon": eps}
    for metric, stats in res.items():
        row[f"{metric}_mean"]   = stats["mean"]
        row[f"{metric}_std"]    = stats["std"]
        row[f"{metric}_median"] = stats["median"]
    rows.append(row)
pd.DataFrame(rows).to_csv(RESULTS_DIR/"stability_analysis.csv", index=False)

# Stability plot
eps_v   = EPSILON_VALUES
bo      = [stab_results[e]["baag_overlap"]["mean"]      for e in eps_v]
co      = [stab_results[e]["cfa_overlap"]["mean"]       for e in eps_v]
br      = [stab_results[e]["baag_rho"]["mean"]          for e in eps_v]
cr      = [stab_results[e]["cfa_rho"]["mean"]           for e in eps_v]
ins     = [stab_results[e]["instability_score"]["mean"] for e in eps_v]
bd      = [stab_results[e]["baag_drift"]["mean"]        for e in eps_v]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("FPIG-CFA Explanation Stability Under Perturbation",
             fontsize=13, fontweight="bold")
axes[0].plot(eps_v, bo, "o-", color="#4C72B0", lw=2, label="BAAG")
axes[0].plot(eps_v, co, "s-", color="#DD8452", lw=2, label="CFA")
axes[0].axhline(TAU, color="red", ls="--", lw=1.5, label=f"tau={TAU}")
axes[0].set_xlabel("eps"); axes[0].set_ylabel("Mean Top-K Overlap")
axes[0].set_title(f"Top-{TOP_K} Overlap vs eps")
axes[0].legend(); axes[0].set_ylim(0,1.05); axes[0].grid(True,alpha=0.3)

axes[1].plot(eps_v, br, "o-", color="#4C72B0", lw=2, label="BAAG rho")
axes[1].plot(eps_v, cr, "s-", color="#DD8452", lw=2, label="CFA rho")
axes[1].set_xlabel("eps"); axes[1].set_ylabel("Mean Spearman rho")
axes[1].set_title("Rank Correlation vs eps")
axes[1].legend(); axes[1].set_ylim(-0.1,1.05); axes[1].grid(True,alpha=0.3)

axes[2].plot(eps_v, ins, "^-", color="#C44E52", lw=2, label="Instability")
axes[2].plot(eps_v, bd,  "v--",color="#8172B2", lw=2, label="BAAG L2 Drift")
axes[2].set_xlabel("eps"); axes[2].set_ylabel("Score")
axes[2].set_title("Instability & Drift vs eps")
axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS_DIR/"stability_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"  Stability plot saved.")

# ── STEP 4: Probabilistic Bounds ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 4: Probabilistic Stability Bounds")
print("="*60)

from bounds import StabilityBoundEstimator

be = StabilityBoundEstimator(baag_trans, cfa_trans, TOP_K, TAU, ALPHA)
bounds = be.stability_curve(X_val_sc, EPSILON_VALUES, N_STAB,
                             n_perturbations=5, save_dir=PLOTS_DIR)
be.save_bounds(bounds, RESULTS_DIR/"stability_bounds.json")

print(f"\n  {'eps':>6}  {'p_hat_both':>11}  {'lower_bound':>11}  {'CI':>7}")
for eps in EPSILON_VALUES:
    r = bounds[eps]
    print(f"  {eps:>6.2f}  {r['p_hat_both']:>11.3f}  "
          f"{r['lower_bound_both']:>11.3f}  +-{r['hoeffding_ci']:>5.3f}")

# ── STEP 5: Evasion Detector ─────────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 5: Adversarial Evasion Detector")
print("="*60)

from detector import ExplanationInstabilityDetector

det = ExplanationInstabilityDetector(
    baag_trans, cfa_trans, TOP_K, N_PROBES, PROBE_EPS, device=DEVICE)

det_all = {}
for eps in [0.10, 0.20, 0.30, 0.50]:
    print(f"\n  eps={eps}...")
    X_adv = (X_val_sc[:N_DET] +
             np.random.normal(0, eps, X_val_sc[:N_DET].shape)
             ).astype(np.float32)
    det.find_optimal_threshold(
        X_val_sc[N_DET:N_DET+50], X_adv[:50], n_samples=50)
    res = det.evaluate(X_val_sc[:N_DET], X_adv, N_DET,
                       save_dir=PLOTS_DIR, eps_label=str(eps))
    det_all[eps] = {k: v for k, v in res.items()
                    if k not in ["scores_clean","scores_adv",
                                 "fpr_curve","tpr_curve"]}

pd.DataFrame([{"epsilon":e,**m} for e,m in det_all.items()]
             ).to_csv(RESULTS_DIR/"detection_summary.csv", index=False)

# Detection vs epsilon plot
el  = sorted(det_all)
fig, ax = plt.subplots(figsize=(9,5))
ax.plot(el, [det_all[e]["auc"] for e in el], "o-", color="#e74c3c", lw=2, label="AUC")
ax.plot(el, [det_all[e]["tpr"] for e in el], "s-", color="#2ecc71", lw=2, label="TPR")
ax.plot(el, [det_all[e]["fpr"] for e in el], "^-", color="#3498db", lw=2, label="FPR")
ax.plot(el, [det_all[e]["f1"]  for e in el], "v-", color="#9b59b6", lw=2, label="F1")
ax.set_xlabel("eps"); ax.set_ylabel("Score")
ax.set_title("Evasion Detection Performance vs eps", fontweight="bold")
ax.legend(); ax.set_ylim(0,1.05); ax.grid(True,alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS_DIR/"detection_vs_epsilon.png", dpi=150, bbox_inches="tight")
plt.close()

# -- STEP 6: Fully Signed FPIG-CFA Certificates + Stability Extension
print("\n" + "="*60)
print("  STEP 6: Fully Signed FPIG-CFA Certificates + Stability")
print("="*60)

import hashlib, time
from datetime import datetime, timezone
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.backends import default_backend
from scipy.stats import spearmanr as _spearmanr

# Quantizer
class ExplanationQuantizer:
    def __init__(self, top_k=32, n_buckets=8):
        self.top_k = top_k; self.n_buckets = n_buckets
        self.centers = None; self._calibrated = False
    def calibrate(self, explanations):
        flat = np.abs(explanations).flatten()
        top_vals = np.sort(flat)[::-1][:self.top_k * len(explanations)]
        self.centers = np.linspace(top_vals.min(), top_vals.max(), self.n_buckets)
        self._calibrated = True
    def quantize(self, explanation):
        if not self._calibrated:
            av = np.abs(explanation)
            self.centers = np.linspace(av.min(), av.max(), self.n_buckets)
            self._calibrated = True
        abs_vals = np.abs(explanation)
        top_idx  = np.argsort(abs_vals)[::-1][:self.top_k]
        buckets  = np.digitize(abs_vals[top_idx], self.centers).astype(np.uint8)
        # Include feature indices so swapping which features are top-K
        # always changes the hash — prevents tamper bypass
        indices  = top_idx.astype(np.uint16).tobytes()
        return buckets.tobytes() + indices

q_baag = ExplanationQuantizer(top_k=32, n_buckets=8)
q_cfa  = ExplanationQuantizer(top_k=32, n_buckets=8)
calib  = torch.from_numpy(X_val_sc[:200]).float()
q_baag.calibrate(baag_trans.explain_batch(calib))
q_cfa.calibrate(cfa_trans.explain_batch(calib))

# Load saved ECDSA keys
with open(SAVE_DIR / "explainGuard_signing_key.pem", "rb") as f:
    private_key = serialization.load_pem_private_key(
        f.read(), password=None, backend=default_backend())
public_key = private_key.public_key()
print("  ECDSA keys loaded.")

MODEL_VERSION = "ExplainGuard-FPIG-CFA-v1.1-stability"

def sha256(data):
    return hashlib.sha256(data).digest()

def issue_full_certificate(x, sample_id):
    x   = x.detach().to(DEVICE)
    ts  = datetime.now(timezone.utc).isoformat()
    mv  = MODEL_VERSION
    # Prediction
    with torch.no_grad():
        logits = transformer_model(x)
        probs  = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_class = int(probs.argmax())
    confidence = float(probs[pred_class])
    pred_label = label_encoder.classes_[pred_class]
    # BAAG
    baag_attr   = baag_trans.explain(x)
    error_bound = baag_trans.approximation_bound(x)
    baag_bytes  = q_baag.quantize(baag_attr)
    # CFA
    cfa_attr  = cfa_trans.explain(x)
    cfa_bytes = q_cfa.quantize(cfa_attr)
    # Consistency
    rho, pval = _spearmanr(np.abs(baag_attr), np.abs(cfa_attr))
    rho  = float(rho)  if not np.isnan(rho)  else 0.0
    pval = float(pval) if not np.isnan(pval) else 1.0
    # Hash chain
    x_bytes = x.cpu().numpy().tobytes()
    h0 = sha256(x_bytes)
    h1 = sha256(h0 + baag_bytes)
    h2 = sha256(h1 + cfa_bytes + ts.encode() + mv.encode())
    # Stability extension
    stab       = be.certify_sample(x.cpu(), epsilon=0.1, n_perturbations=10)
    inst_score = det.instability_score(x.cpu())
    # Metadata + signature
    meta = json.dumps({
        "ts": ts, "mv": mv,
        "pred": pred_label,
        "confidence":        round(confidence, 6),
        "consistency_rho":   round(rho, 6),
        "consistency_p":     round(pval, 6),
        "error_bound":       round(error_bound, 8),
        "stability_label":   stab["stability_label"],
        "joint_overlap":     round(stab["joint_overlap"], 6),
        "instability_score": round(inst_score, 6),
    }, sort_keys=True).encode()
    signature = private_key.sign(h2 + meta, ec.ECDSA(hashes.SHA256()))
    return {
        "h0": h0.hex(), "h1": h1.hex(), "h2": h2.hex(),
        "baag": baag_attr.tolist(), "cfa": cfa_attr.tolist(),
        "consistency_rho": rho, "consistency_p": pval,
        "error_bound": error_bound,
        "pred_class": pred_class, "pred_label": pred_label,
        "confidence": confidence,
        "stability_label":   stab["stability_label"],
        "joint_overlap":     stab["joint_overlap"],
        "mean_overlap_baag": stab["mean_overlap_baag"],
        "mean_overlap_cfa":  stab["mean_overlap_cfa"],
        "instability_score": inst_score,
        "detector_flag":     int(inst_score > det.threshold),
        "timestamp": ts, "model_version": mv,
        "sample_id": sample_id,
        "signature": signature.hex(),
    }

def verify_full_certificate(cert, x_original):
    x_bytes    = x_original.detach().cpu().numpy().tobytes()
    mv, ts     = cert["model_version"], cert["timestamp"]
    baag_bytes = q_baag.quantize(np.array(cert["baag"]))
    cfa_bytes  = q_cfa.quantize(np.array(cert["cfa"]))
    h0_exp = sha256(x_bytes)
    h1_exp = sha256(h0_exp + baag_bytes)
    h2_exp = sha256(h1_exp + cfa_bytes + ts.encode() + mv.encode())
    chain_ok = (h0_exp.hex() == cert["h0"] and
                h1_exp.hex() == cert["h1"] and
                h2_exp.hex() == cert["h2"])
    meta = json.dumps({
        "ts": ts, "mv": mv, "pred": cert["pred_label"],
        "confidence":        round(cert["confidence"], 6),
        "consistency_rho":   round(cert["consistency_rho"], 6),
        "consistency_p":     round(cert["consistency_p"], 6),
        "error_bound":       round(cert["error_bound"], 8),
        "stability_label":   cert["stability_label"],
        "joint_overlap":     round(cert["joint_overlap"], 6),
        "instability_score": round(cert["instability_score"], 6),
    }, sort_keys=True).encode()
    try:
        public_key.verify(bytes.fromhex(cert["signature"]),
                          h2_exp + meta, ec.ECDSA(hashes.SHA256()))
        sig_ok = True
    except Exception:
        sig_ok = False
    return {
        "chain_valid": chain_ok, "signature_valid": sig_ok,
        "overall_valid": chain_ok and sig_ok,
        "stability_label":   cert["stability_label"],
        "joint_overlap":     cert["joint_overlap"],
        "instability_score": cert["instability_score"],
        "consistency_rho":   cert["consistency_rho"],
        "error_bound":       cert["error_bound"],
    }

# Issue 500 certificates
N_CERT = 500
X_cert = torch.from_numpy(X_val_sc[:N_CERT]).float()
certificates, latencies = [], []

print(f"  Issuing {N_CERT} fully signed certificates...")
for i in range(N_CERT):
    t0   = time.perf_counter()
    cert = issue_full_certificate(X_cert[i:i+1], sample_id=i)
    latencies.append((time.perf_counter() - t0) * 1000)
    certificates.append(cert)
    if (i+1) % 50 == 0:
        print(f"  [{i+1}/{N_CERT}]  mean_latency={np.mean(latencies):.1f}ms")

# Verify all
print(f"\n  Verifying all {N_CERT} certificates...")
v_results = [verify_full_certificate(c, X_cert[i:i+1])
             for i, c in enumerate(certificates)]

chain_pass   = sum(r["chain_valid"]     for r in v_results)
sig_pass     = sum(r["signature_valid"] for r in v_results)
overall_pass = sum(r["overall_valid"]   for r in v_results)
print(f"  Hash chain valid : {chain_pass}/{N_CERT} ({chain_pass/N_CERT*100:.1f}%)")
print(f"  Signature valid  : {sig_pass}/{N_CERT}   ({sig_pass/N_CERT*100:.1f}%)")
print(f"  Overall valid    : {overall_pass}/{N_CERT} ({overall_pass/N_CERT*100:.1f}%)")

# Tamper test
print(f"\n  Testing tamper detection (N=50)...")
tampered_detected = 0
N_TAMPER = 50
for i in range(N_TAMPER):
    tampered = dict(certificates[i])
    baag_arr = np.array(tampered["baag"])
    # Tamper: swap top-5 and bottom-5 attribution values
    # + negate top-3 — guaranteed to change quantization buckets
    top5    = np.argsort(np.abs(baag_arr))[::-1][:5]
    bot5    = np.argsort(np.abs(baag_arr))[:5]
    vals_top = baag_arr[top5].copy()
    vals_bot = baag_arr[bot5].copy()
    baag_arr[top5] = vals_bot[:len(top5)]
    baag_arr[bot5] = vals_top[:len(bot5)]
    baag_arr[top5[:3]] *= -1  # also negate sign
    tampered["baag"] = baag_arr.tolist()
    vr = verify_full_certificate(tampered, X_cert[i:i+1])
    if not vr["overall_valid"]:
        tampered_detected += 1
print(f"  Tamper detected: {tampered_detected}/{N_TAMPER} ({tampered_detected/N_TAMPER*100:.1f}%)")

# Save
cert_df = pd.DataFrame([{
    "sample_id":         c["sample_id"],
    "pred_label":        c["pred_label"],
    "confidence":        c["confidence"],
    "consistency_rho":   c["consistency_rho"],
    "error_bound":       c["error_bound"],
    "stability_label":   c["stability_label"],
    "joint_overlap":     c["joint_overlap"],
    "instability_score": c["instability_score"],
    "detector_flag":     c["detector_flag"],
    "chain_valid":       v_results[i]["chain_valid"],
    "signature_valid":   v_results[i]["signature_valid"],
    "overall_valid":     v_results[i]["overall_valid"],
    "latency_ms":        latencies[i],
} for i, c in enumerate(certificates)])

cert_df.to_csv(CERT_DIR / "signed_certificates.csv", index=False)
with open(CERT_DIR / "signed_certificates_sample.json", "w") as f:
    json.dump(certificates[:10], f, indent=2)

sp = (cert_df["stability_label"]=="STABLE").mean()
mp = (cert_df["stability_label"]=="MARGINAL").mean()
up = (cert_df["stability_label"]=="UNSTABLE").mean()

print(f"\n  ── Certificate Summary ──────────────────────────")
print(f"  Signed & verified : {overall_pass/N_CERT*100:.1f}%")
print(f"  Tamper detection  : {tampered_detected/N_TAMPER*100:.1f}%")
print(f"  STABLE   : {sp*100:.1f}%")
print(f"  MARGINAL : {mp*100:.1f}%")
print(f"  UNSTABLE : {up*100:.1f}%")
print(f"  Mean latency : {np.mean(latencies):.2f} ms")
print(f"  P99  latency : {np.percentile(latencies,99):.2f} ms")

# Plot
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("FPIG-CFA Fully Signed Certificate Analysis",
             fontsize=13, fontweight="bold")
lc = cert_df["stability_label"].value_counts()
cl = {"STABLE":"#2ecc71","MARGINAL":"#f39c12","UNSTABLE":"#e74c3c"}
axes[0].bar(lc.index, lc.values,
            color=[cl.get(l,"gray") for l in lc.index])
axes[0].set_title("Stability Label Distribution")
axes[0].set_ylabel("Count")

axes[1].hist(cert_df["instability_score"], bins=25,
             color="#8172B2", alpha=0.85, edgecolor="white")
axes[1].axvline(det.threshold, color="red", ls="--", lw=2,
                label="thresh="+str(round(det.threshold,2)))
axes[1].set_xlabel("Instability Score"); axes[1].set_ylabel("Count")
axes[1].set_title("Instability Score Distribution"); axes[1].legend()

sc2 = axes[2].scatter(cert_df["joint_overlap"],
                      cert_df["consistency_rho"],
                      c=cert_df["error_bound"],
                      cmap="YlOrRd", s=20, alpha=0.7)
plt.colorbar(sc2, ax=axes[2], label="BAAG Error Bound")
axes[2].set_xlabel("Joint Top-K Overlap")
axes[2].set_ylabel("BAAG-CFA Consistency rho")
axes[2].set_title("Stability vs Consistency")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "signed_certificate_analysis.png",
            dpi=150, bbox_inches="tight")
plt.close()
print("  Certificate plot saved.")

# Final report
print("\n" + "="*60)
print("  ExplainGuard FPIG-CFA Research Summary")
print("="*60)
best_e = max(det_all, key=lambda e: det_all[e]["auc"])
best_auc = det_all[best_e]["auc"]
best_tpr = det_all[best_e]["tpr"]
best_f1  = det_all[best_e]["f1"]
lb_010   = bounds[0.10]["lower_bound_both"]
lb_050   = bounds[0.50]["lower_bound_both"]
print(f"\n  Goal A (Detection):   AUC={best_auc:.4f} TPR={best_tpr:.4f} F1={best_f1:.4f} at eps={best_e}")
print(f"\n  Goal B (Faithfulness):")
print(f"    Top-{TOP_K} overlap at eps=0.10: BAAG={bo[1]:.3f}  CFA={co[1]:.3f}")
print(f"    Top-{TOP_K} overlap at eps=0.50: BAAG={bo[-1]:.3f}  CFA={co[-1]:.3f}")
print(f"\n  Goal C (Bounds):")
print(f"    At eps=0.10: P(stable) >= {lb_010:.3f} (95% CI)")
print(f"    At eps=0.50: P(stable) >= {lb_050:.3f} (95% CI)")
print(f"\n  Certificates (RQ1):")
print(f"    Signed & verified : {overall_pass/N_CERT*100:.1f}%")
print(f"    Tamper detection  : {tampered_detected/N_TAMPER*100:.1f}%")
print(f"    Mean latency      : {np.mean(latencies):.2f} ms")
print(f"    STABLE={sp*100:.1f}%  MARGINAL={mp*100:.1f}%  UNSTABLE={up*100:.1f}%")
print(f"\n  Output files:")
for ff in sorted(PLOTS_DIR.glob("*.png")):   print(f"    plots/{ff.name}")
for ff in sorted(RESULTS_DIR.glob("*")):     print(f"    results/{ff.name}")
for ff in sorted(CERT_DIR.glob("*")):        print(f"    certificates/{ff.name}")
print("="*60)
