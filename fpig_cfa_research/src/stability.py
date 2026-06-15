"""
src/stability.py
Explanation Stability Analyzer for ExplainGuard FPIG-CFA
Giwa T.A. | UTSA PhD Research | May 2026
"""
import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau
from typing import Tuple, List, Dict


class ExplanationStabilityAnalyzer:
    def __init__(self, baag_explainer, cfa_explainer,
                 top_k=10, device="cpu"):
        self.baag  = baag_explainer
        self.cfa   = cfa_explainer
        self.top_k = top_k
        self.device= device

    def top_k_overlap(self, a1, a2):
        k    = min(self.top_k, len(a1))
        top1 = set(np.argsort(np.abs(a1))[::-1][:k])
        top2 = set(np.argsort(np.abs(a2))[::-1][:k])
        return len(top1 & top2) / k

    def rank_shift(self, a1, a2):
        rho, p = spearmanr(np.abs(a1), np.abs(a2))
        return (float(rho) if not np.isnan(rho) else 0.0,
                float(p)   if not np.isnan(p)   else 1.0)

    def kendall_tau(self, a1, a2):
        tau, _ = kendalltau(np.abs(a1), np.abs(a2))
        return float(tau) if not np.isnan(tau) else 0.0

    def l2_drift(self, a1, a2):
        return float(np.linalg.norm(a1 - a2))

    def analyze_sample(self, x_clean, x_adv):
        baag_clean = self.baag.explain(x_clean)
        baag_adv   = self.baag.explain(x_adv)
        cfa_clean  = self.cfa.explain(x_clean)
        cfa_adv    = self.cfa.explain(x_adv)

        baag_rho, baag_p = self.rank_shift(baag_clean, baag_adv)
        cfa_rho,  cfa_p  = self.rank_shift(cfa_clean,  cfa_adv)
        baag_overlap     = self.top_k_overlap(baag_clean, baag_adv)
        cfa_overlap      = self.top_k_overlap(cfa_clean,  cfa_adv)

        instability = (
            (1 - baag_overlap) * 0.35 +
            (1 - cfa_overlap)  * 0.35 +
            (1 - max(baag_rho, 0)) * 0.15 +
            (1 - max(cfa_rho,  0)) * 0.15
        )
        return {
            "baag_rho":         baag_rho,
            "baag_p":           baag_p,
            "baag_overlap":     baag_overlap,
            "baag_tau":         self.kendall_tau(baag_clean, baag_adv),
            "baag_drift":       self.l2_drift(baag_clean, baag_adv),
            "baag_rank_change": 1.0 - baag_overlap,
            "cfa_rho":          cfa_rho,
            "cfa_p":            cfa_p,
            "cfa_overlap":      cfa_overlap,
            "cfa_tau":          self.kendall_tau(cfa_clean, cfa_adv),
            "cfa_drift":        self.l2_drift(cfa_clean, cfa_adv),
            "cfa_rank_change":  1.0 - cfa_overlap,
            "instability_score": instability,
        }

    def analyze_epsilon_sweep(self, X_clean, epsilon_values,
                               n_samples=200, noise_type="gaussian"):
        n = min(n_samples, len(X_clean))
        results = {}
        for eps in epsilon_values:
            print(f"  Analyzing stability at eps={eps}...")
            profiles = []
            for i in range(n):
                x_c = torch.from_numpy(X_clean[i:i+1].astype(np.float32))
                noise = (np.random.normal(0, eps, X_clean[i].shape)
                         if noise_type == "gaussian"
                         else np.random.uniform(-eps, eps, X_clean[i].shape))
                x_a = torch.from_numpy(
                    (X_clean[i] + noise).astype(np.float32).reshape(1, -1))
                profiles.append(self.analyze_sample(x_c, x_a))

            metric_keys = list(profiles[0].keys())
            results[eps] = {
                k: {
                    "mean":   float(np.mean([p[k] for p in profiles])),
                    "std":    float(np.std([p[k]  for p in profiles])),
                    "median": float(np.median([p[k] for p in profiles])),
                }
                for k in metric_keys
            }
            r = results[eps]
            print(f"    mean_instability={r['instability_score']['mean']:.4f} "
                  f"baag_overlap={r['baag_overlap']['mean']:.4f} "
                  f"cfa_overlap={r['cfa_overlap']['mean']:.4f}")
        return results
