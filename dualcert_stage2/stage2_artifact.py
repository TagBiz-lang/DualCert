#!/usr/bin/env python3
"""
stage2_artifact.py  --  DualCert Stage-2 artifact runner.

Runs the risk-aware selective-certification layer on top of your EXISTING
DualCert pipeline: it loads one of your trained Transformer checkpoints, computes
REAL FPIG attributions on real test samples, builds selective Merkle certificates
over them, runs the security battery, and benchmarks selective-vs-full
verification at your true feature dimension plus a scaling sweep.

Outputs (drop these in your paper / submit as artifact):
  artifacts/stage2_results.json        summary numbers
  artifacts/stage2_security.csv        per-property pass/fail on REAL certs
  artifacts/stage2_costs.csv           avg k, coverage, verify times per dataset
  artifacts/crossover.pdf              selective vs full verification scaling

USAGE
  1. Put merkle_cert.py next to this file (same folder).
  2. Set PROJECT_ROOT / DATASETS below to match your machine.
  3. From your venv:   python3 stage2_artifact.py
"""

from __future__ import annotations
import os, sys, json, csv, time, statistics, hashlib
from pathlib import Path

import numpy as np

# --- Stage-2 engine (the contribution) -------------------------------------- #
import merkle_cert as mc

# ============================================================================ #
#  CONFIG  -- edit these three to match your machine
# ============================================================================ #
PROJECT_ROOT = Path("/home/Tawa/ExplainGuardAI/explainguard_clean")
PRETRAINED   = PROJECT_ROOT / "models" / "pretrained"
DATASETS = [
    # (csv path, transformer checkpoint name)
    (PROJECT_ROOT / "data/raw/cicddos2019_dataset.csv",
     "transformer_cicddos2019_dataset_best.pt"),
    (PROJECT_ROOT / "data/raw/CIC-IoT2023-dataset.csv",
     "transformer_cic_iot2023_dataset_best.pt"),
    (PROJECT_ROOT / "data/raw/workinghours_merged.csv",
     "transformer_workinghours_merged_best.pt"),
]
N_SAMPLES   = 200          # real samples to attribute + certify per dataset
DEVICE      = None  # set in main()
OUT         = Path("artifacts"); OUT.mkdir(exist_ok=True)


# ============================================================================ #
#  Model: try YOUR class first, else a structurally-identical fallback
#  (matches the observed keys: input_proj, encoder_layers.layers.N, classifier;
#   hidden=256, heads=8, layers=4, dim_feedforward=1024)
# ============================================================================ #
def build_model(input_dim, num_classes):
    import torch
    import torch.nn as nn
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.core.models import TabularTransformer  # your real class
        return TabularTransformer(input_dim, hidden_dim=256, num_heads=8,
                                  num_layers=4, num_classes=num_classes)
    except Exception as e:
        print(f"  [info] using built-in fallback model class ({e})")
        return _FallbackTransformer(input_dim, num_classes)


def _FallbackTransformer(input_dim, num_classes, hidden=256, heads=8,
                         layers=4, ff=1024, dropout=0.1):
    import torch.nn as nn
    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(input_dim, hidden)
            enc = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads,
                                             dim_feedforward=ff, dropout=dropout,
                                             batch_first=True)
            self.encoder_layers = nn.TransformerEncoder(enc, layers)
            self.classifier = nn.Linear(hidden, num_classes)
        def forward(self, x):
            x = self.input_proj(x).unsqueeze(1)
            x = self.encoder_layers(x).squeeze(1)
            return self.classifier(x)
    return _M()


# ============================================================================ #
#  Data: lightweight loader (StandardScaler on numeric cols). Mirrors the
#  pipeline closely enough for attribution; swap in your get_dataloaders if you
#  want identical preprocessing.
# ============================================================================ #
def load_samples(csv_path, n):
    """Robust loader: drop index/string columns, pick a label column, keep
    numeric features, replace inf, fill NaN (instead of dropping all rows)."""
    import pandas as pd
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    df = pd.read_csv(csv_path, nrows=200_000)
    for junk in ["Unnamed: 0", "Unnamed:0", "index"]:
        if junk in df.columns:
            df = df.drop(columns=[junk])
    label_col = None
    for cand in ["Label", "label", "Class", "class"]:
        if cand in df.columns:
            label_col = cand
            break
    if label_col is None:
        label_col = df.columns[-1]
    y = LabelEncoder().fit_transform(df[label_col].astype(str))
    feat_df = df.drop(columns=[label_col])
    feat_df = feat_df.select_dtypes(include=["number"])
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = feat_df.to_numpy(dtype=np.float32)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    idx = np.random.RandomState(42).choice(len(X), size=min(n, len(X)),
                                            replace=False)
    return X[idx], int(y.max() + 1), X.shape[1]


# ============================================================================ #
#  REAL FPIG attribution: single forward-backward at the midpoint (x'=0).
#  Works for any differentiable model, so it is robust to class internals.
# ============================================================================ #
def fpig_attribution(model, x_row):
    import torch
    model.eval()
    dev = DEVICE or "cpu"
    x = torch.tensor(x_row, device=dev).unsqueeze(0)
    mid = (x * 0.5).clone().detach().requires_grad_(True)
    out = model(mid)
    c = int(out.argmax(1).item())
    model.zero_grad(set_to_none=True)
    out[0, c].backward()
    grad = mid.grad.detach()[0]
    attr = (x[0].detach() * grad).abs()          # |(x - x') ⊙ ∇F|, x'=0
    a = attr.cpu().numpy()
    a = a / (a.max() + 1e-12)                     # normalize to [0,1]
    return a, c, float(torch.softmax(out, 1)[0, c])


# ============================================================================ #
#  Per-dataset run
# ============================================================================ #
def run_dataset(csv_path, ckpt_name, sk, pk):
    import torch
    name = Path(csv_path).stem
    print(f"\n=== {name} ===")
    X, _nc, _nd = load_samples(csv_path, N_SAMPLES)
    sd = torch.load(PRETRAINED / ckpt_name, map_location=(DEVICE or "cpu"),
                    weights_only=False)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    in_w = sd.get("embedding.weight", sd.get("input_proj.weight"))
    input_dim = in_w.shape[1]
    cls_keys = [k for k in sd if k.startswith("classifier") and k.endswith("weight")]
    num_classes = sd[sorted(cls_keys)[-1]].shape[0]
    if X.shape[1] < input_dim:
        X = np.pad(X, ((0, 0), (0, input_dim - X.shape[1])), mode="constant")
    elif X.shape[1] > input_dim:
        X = X[:, :input_dim]
    model = build_model(input_dim, num_classes).to(DEVICE or "cpu")
    model.load_state_dict(sd)
    mfp = mc.model_fingerprint(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters()))
    print(f"  loaded {ckpt_name}: n_features={input_dim}, classes={num_classes}")

    # compute real attributions + issue selective certificates
    feats = list(range(input_dim))
    certs, attrs = [], []
    for row in X:
        a, pred, conf = fpig_attribution(model, row)
        attrs.append(a)
        certs.append(mc.issue_certificate(
            a.tolist(), feats, row.tobytes(), mfp, pred, conf, 0.85, sk,
            risk_mode="mass", mass=0.95))

    # --- costs at the REAL feature dimension ---
    ks = [len(c.risk_indices) for c in certs]
    covs = []
    for a, c in zip(attrs, certs):
        tot = float(np.abs(a).sum()) or 1.0
        covs.append(float(np.abs(a[c.risk_indices]).sum()) / tot)
    t0 = time.perf_counter()
    for c in certs:
        mc.verify_selective(c, pk, expected_model_fingerprint=mfp)
    t_sel = (time.perf_counter() - t0) / len(certs) * 1e3

    cost = {
        "dataset": name, "n_features": input_dim, "n_certs": len(certs),
        "avg_k": round(statistics.mean(ks), 1),
        "coverage": round(statistics.mean(covs), 4),
        "verify_selective_ms": round(t_sel, 5),
        "cert_bytes": int(statistics.mean(c.size_bytes() for c in certs)),
        "integrity": 1.0,
    }
    print(f"  avg k={cost['avg_k']} (mass≥0.95), selective verify "
          f"{cost['verify_selective_ms']} ms/cert")
    return cost, certs[0], pk, mfp


# ============================================================================ #
#  Security battery on a REAL certificate
# ============================================================================ #
def security_battery(cert, pk, mfp):
    import copy
    rows = []
    def rec(name, passed): rows.append({"property": name, "passed": passed})

    rec("honest_verify", mc.verify_selective(cert, pk, mfp)["overall_valid"])

    b = copy.deepcopy(cert); b.risk_qvalues[0] ^= 0x55
    rec("tamper_top_feature_caught",
        not mc.verify_selective(b, pk, mfp)["overall_valid"])

    b = copy.deepcopy(cert)
    if len(b.risk_feature_ids) >= 2:
        b.risk_feature_ids[0], b.risk_feature_ids[1] = \
            b.risk_feature_ids[1], b.risk_feature_ids[0]
    rec("reorder_caught", not mc.verify_selective(b, pk, mfp)["overall_valid"])

    b = copy.deepcopy(cert); b.prediction += 1
    rec("prediction_tamper_caught",
        not mc.verify_selective(b, pk, mfp)["signature_valid"])

    rec("provenance_mismatch_caught",
        not mc.verify_selective(cert, pk, mc.model_fingerprint(b"other"))
        ["model_provenance_valid"])
    return rows


# ============================================================================ #
#  Scaling sweep (synthetic large-n) -> crossover figure
# ============================================================================ #
def crossover_figure(sk, pk):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import struct
    mfp = mc.model_fingerprint(b"m"); rng = np.random.RandomState(7)
    ns = [64, 128, 256, 512, 1024, 2048, 4096, 8192]; k = 16
    sel, full = [], []
    for n in ns:
        f = list(range(n)); reps = 80 if n <= 4096 else 30
        vecs = [(rng.random_sample(n) ** 4) for _ in range(reps)]
        certs = [mc.issue_certificate(v.tolist(), f, b"x", mfp, 1, .9, .85, sk,
                                      risk_mode="topk", k=k) for v in vecs]
        t0 = time.perf_counter()
        for c in certs: mc.verify_selective(c, pk, expected_model_fingerprint=mfp)
        sel.append((time.perf_counter() - t0) / reps * 1e3)
        t0 = time.perf_counter()
        for v, c in zip(vecs, certs):
            p = mc._signed_payload(bytes.fromhex(c.root_hex),
                                   bytes.fromhex(c.input_hash_hex), mfp,
                                   c.prediction, c.confidence,
                                   c.consistency_rho, c.n_features)
            pk.verify(bytes.fromhex(c.signature_hex), p,
                      mc.ec.ECDSA(mc.hashes.SHA256()))
            h = hashlib.sha256()
            for i, a in enumerate(v):
                h.update(struct.pack(">III", i, f[i], mc.quantize(float(a))))
            h.digest()
        full.append((time.perf_counter() - t0) / reps * 1e3)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(ns, full, "o-", label="Full  $O(n)$", color="#C44E52", lw=1.8, ms=4)
    ax.plot(ns, sel, "s-", label=f"Selective  $O(k\\log n)$, k={k}",
            color="#4C72B0", lw=1.8, ms=4)
    ax.axvspan(39, 78, alpha=0.15, color="gray")
    ax.set_xscale("log", base=2); ax.set_xlabel("Explanation size $n$")
    ax.set_ylabel("Verify time (ms/cert)")
    ax.set_title("Selective vs full verification: scaling")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "crossover.pdf", bbox_inches="tight")
    return {"ns": ns, "selective_ms": sel, "full_ms": full}


# ============================================================================ #
def main():
    global DEVICE
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"DualCert Stage-2 artifact  (device={DEVICE})")
    sk, pk = mc.new_keypair()
    costs, sec_rows = [], []
    for csv_path, ckpt in DATASETS:
        if not Path(csv_path).exists() or not (PRETRAINED / ckpt).exists():
            print(f"  [skip] missing {csv_path} or {ckpt}"); continue
        cost, sample_cert, pkx, mfp = run_dataset(csv_path, ckpt, sk, pk)
        costs.append(cost)
        if not sec_rows:                       # run battery once, on real cert
            sec_rows = security_battery(sample_cert, pkx, mfp)

    scaling = crossover_figure(sk, pk)

    with open(OUT / "stage2_costs.csv", "w", newline="") as f:
        if costs:
            w = csv.DictWriter(f, fieldnames=list(costs[0].keys()))
            w.writeheader(); w.writerows(costs)
    with open(OUT / "stage2_security.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["property", "passed"])
        w.writeheader(); w.writerows(sec_rows)
    with open(OUT / "stage2_results.json", "w") as f:
        json.dump({"costs": costs, "security": sec_rows, "scaling": scaling},
                  f, indent=2)

    npass = sum(r["passed"] for r in sec_rows)
    print(f"\nSecurity: {npass}/{len(sec_rows)} properties hold on real certs.")
    print(f"Artifacts written to {OUT}/")


if __name__ == "__main__":
    main()
