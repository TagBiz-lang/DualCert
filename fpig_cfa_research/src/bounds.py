"""
src/bounds.py
Bounded Probabilistic Stability Guarantees for ExplainGuard FPIG-CFA
P(top-K overlap >= tau | ||delta|| <= eps) >= p_hat - CI
Giwa T.A. | UTSA PhD Research | May 2026
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
from pathlib import Path
from typing import List, Dict, Optional


class StabilityBoundEstimator:
    def __init__(self, baag_explainer, cfa_explainer,
                 top_k=10, tau=0.7, alpha=0.05):
        self.baag  = baag_explainer
        self.cfa   = cfa_explainer
        self.top_k = top_k
        self.tau   = tau
        self.alpha = alpha

    def _overlap(self, a1, a2):
        k    = min(self.top_k, len(a1))
        top1 = set(np.argsort(np.abs(a1))[::-1][:k])
        top2 = set(np.argsort(np.abs(a2))[::-1][:k])
        return len(top1 & top2) / k

    def _ci(self, n):
        return float(np.sqrt(np.log(2 / self.alpha) / (2 * n)))

    def estimate_bound(self, X_clean, epsilon, n_samples=300,
                       n_perturbations=5, noise_type="gaussian"):
        n = min(n_samples, len(X_clean))
        stable_baag = stable_cfa = stable_both = 0

        for i in range(n):
            x_c      = torch.from_numpy(X_clean[i:i+1].astype(np.float32))
            baag_base= self.baag.explain(x_c)
            cfa_base = self.cfa.explain(x_c)
            ob, oc   = [], []

            for _ in range(n_perturbations):
                noise = (np.random.normal(0, epsilon, X_clean[i].shape)
                         if noise_type == "gaussian"
                         else np.random.uniform(-epsilon, epsilon,
                                                X_clean[i].shape))
                x_a = torch.from_numpy(
                    (X_clean[i]+noise).astype(np.float32).reshape(1,-1))
                ob.append(self._overlap(baag_base, self.baag.explain(x_a)))
                oc.append(self._overlap(cfa_base,  self.cfa.explain(x_a)))

            mb, mc = np.mean(ob), np.mean(oc)
            if mb >= self.tau: stable_baag += 1
            if mc >= self.tau: stable_cfa  += 1
            if mb >= self.tau and mc >= self.tau: stable_both += 1

        pb, pc, pj = stable_baag/n, stable_cfa/n, stable_both/n
        ci = self._ci(n)
        return {
            "epsilon": epsilon, "n_samples": n,
            "tau": self.tau, "alpha": self.alpha,
            "p_hat_baag": pb, "lower_bound_baag": max(0.0, pb-ci),
            "p_hat_cfa":  pc, "lower_bound_cfa":  max(0.0, pc-ci),
            "p_hat_both": pj, "lower_bound_both":  max(0.0, pj-ci),
            "hoeffding_ci": ci, "noise_type": noise_type,
        }

    def stability_curve(self, X_clean, epsilon_values, n_samples=200,
                        n_perturbations=5, noise_type="gaussian",
                        save_dir=None):
        print(f"Computing stability bounds across {len(epsilon_values)} epsilons...")
        results = {}
        for eps in epsilon_values:
            print(f"  eps={eps}...", end=" ", flush=True)
            r = self.estimate_bound(X_clean, eps, n_samples,
                                    n_perturbations, noise_type)
            results[eps] = r
            print(f"p_hat_both={r['p_hat_both']:.3f} "
                  f"[lower={r['lower_bound_both']:.3f}]")
        if save_dir:
            self._plot(results, epsilon_values, Path(save_dir))
        return results

    def _plot(self, results, epsilon_values, save_dir):
        eps  = np.array(epsilon_values)
        pb   = np.array([results[e]["p_hat_baag"]       for e in epsilon_values])
        pc   = np.array([results[e]["p_hat_cfa"]        for e in epsilon_values])
        pj   = np.array([results[e]["p_hat_both"]       for e in epsilon_values])
        lb_b = np.array([results[e]["lower_bound_baag"] for e in epsilon_values])
        lb_c = np.array([results[e]["lower_bound_cfa"]  for e in epsilon_values])
        lb_j = np.array([results[e]["lower_bound_both"] for e in epsilon_values])

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"FPIG-CFA Probabilistic Stability Bounds\n"
            f"top-K={self.top_k}  tau={self.tau}  alpha={self.alpha}",
            fontsize=12, fontweight="bold")

        ax = axes[0]
        ax.plot(eps, pb, "o-", color="#4C72B0", lw=2, label="BAAG")
        ax.fill_between(eps, lb_b, pb, alpha=0.15, color="#4C72B0")
        ax.plot(eps, pc, "s-", color="#DD8452", lw=2, label="CFA")
        ax.fill_between(eps, lb_c, pc, alpha=0.15, color="#DD8452")
        ax.plot(eps, pj, "^-", color="#55A868", lw=2, label="Both")
        ax.fill_between(eps, lb_j, pj, alpha=0.15, color="#55A868")
        ax.axhline(self.tau, color="red", ls="--", lw=1.5, label=f"tau={self.tau}")
        ax.set_xlabel("Perturbation Budget (eps)"); ax.set_ylabel("P(stable)")
        ax.set_title("Stability Probability vs eps")
        ax.legend(); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.plot(eps, lb_b, "o--", color="#4C72B0", lw=2, label="BAAG lower bound")
        ax.plot(eps, lb_c, "s--", color="#DD8452", lw=2, label="CFA lower bound")
        ax.plot(eps, lb_j, "^--", color="#55A868", lw=2, label="Joint lower bound")
        ax.axhline(self.tau, color="red", ls="--", lw=1.5, label=f"tau={self.tau}")
        ax.set_xlabel("Perturbation Budget (eps)")
        ax.set_ylabel("Certified Lower Bound")
        ax.set_title("Certified Stability Guarantee vs eps")
        ax.legend(); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out = save_dir / "stability_bounds.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Stability curve saved -> {out}")

    def certify_sample(self, x_clean, epsilon, n_perturbations=20):
        baag_base = self.baag.explain(x_clean)
        cfa_base  = self.cfa.explain(x_clean)
        x_np      = x_clean.detach().cpu().numpy().squeeze(0)
        ob, oc    = [], []

        for _ in range(n_perturbations):
            noise = np.random.normal(0, epsilon, x_np.shape)
            x_a   = torch.from_numpy(
                (x_np+noise).astype(np.float32).reshape(1,-1))
            ob.append(self._overlap(baag_base, self.baag.explain(x_a)))
            oc.append(self._overlap(cfa_base,  self.cfa.explain(x_a)))

        mb, mc = float(np.mean(ob)), float(np.mean(oc))
        joint  = (mb + mc) / 2
        label  = ("STABLE"   if joint >= self.tau else
                  "MARGINAL" if joint >= self.tau * 0.7 else
                  "UNSTABLE")
        return {
            "stability_label":   label,
            "mean_overlap_baag": mb,
            "mean_overlap_cfa":  mc,
            "joint_overlap":     joint,
            "tau": self.tau, "epsilon": epsilon,
            "n_perturbations": n_perturbations,
        }

    def save_bounds(self, results, path):
        clean = {str(e): {k: float(v) if isinstance(v, float) else v
                           for k, v in r.items()}
                 for e, r in results.items()}
        with open(path, "w") as f:
            json.dump(clean, f, indent=2)
        print(f"  Bounds saved -> {path}")
