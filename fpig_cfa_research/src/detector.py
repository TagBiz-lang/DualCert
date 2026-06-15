"""
src/detector.py
Adversarial Evasion Detector via Explanation Instability
Giwa T.A. | UTSA PhD Research | May 2026
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, f1_score,
                             precision_recall_curve, average_precision_score)
from scipy.stats import spearmanr
from pathlib import Path
from typing import Dict, Tuple, Optional


class ExplanationInstabilityDetector:
    def __init__(self, baag_explainer, cfa_explainer,
                 top_k=10, n_probes=10, probe_eps=0.05,
                 threshold=0.35, device="cpu"):
        self.baag      = baag_explainer
        self.cfa       = cfa_explainer
        self.top_k     = top_k
        self.n_probes  = n_probes
        self.probe_eps = probe_eps
        self.threshold = threshold
        self.device    = device

    def _overlap(self, a1, a2):
        k    = min(self.top_k, len(a1))
        top1 = set(np.argsort(np.abs(a1))[::-1][:k])
        top2 = set(np.argsort(np.abs(a2))[::-1][:k])
        return len(top1 & top2) / k

    def _spearman(self, a1, a2):
        rho, _ = spearmanr(np.abs(a1), np.abs(a2))
        return float(rho) if not np.isnan(rho) else 0.0

    def instability_score(self, x):
        x_np      = x.detach().cpu().numpy().squeeze(0)
        baag_base = self.baag.explain(x)
        cfa_base  = self.cfa.explain(x)
        ob, oc, rb, rc = [], [], [], []
        for _ in range(self.n_probes):
            noise   = np.random.normal(0, self.probe_eps, x_np.shape)
            x_probe = torch.from_numpy(
                (x_np + noise).astype(np.float32).reshape(1, -1))
            bp = self.baag.explain(x_probe)
            cp = self.cfa.explain(x_probe)
            ob.append(self._overlap(baag_base, bp))
            oc.append(self._overlap(cfa_base,  cp))
            rb.append(self._spearman(baag_base, bp))
            rc.append(self._spearman(cfa_base,  cp))
        mean_ov  = (np.mean(ob) + np.mean(oc)) / 2
        mean_rho = (np.mean(rb) + np.mean(rc)) / 2
        return float(1 - (0.6 * mean_ov + 0.4 * max(mean_rho, 0)))

    def predict(self, x):
        score = self.instability_score(x)
        return int(score > self.threshold), score

    def find_optimal_threshold(self, X_clean, X_adv, n_samples=100):
        n  = min(n_samples, len(X_clean), len(X_adv))
        sc = [self.instability_score(
                  torch.from_numpy(X_clean[i:i+1].astype(np.float32)))
              for i in range(n)]
        sa = [self.instability_score(
                  torch.from_numpy(X_adv[i:i+1].astype(np.float32)))
              for i in range(n)]
        y_true   = np.array([0]*n + [1]*n)
        y_scores = np.array(sc + sa)
        prec, rec, thresh = precision_recall_curve(y_true, y_scores)
        f1s  = 2 * prec * rec / (prec + rec + 1e-9)
        best = thresh[np.argmax(f1s[:-1])]
        self.threshold = float(best)
        print(f"  Optimal threshold: {self.threshold:.4f} "
              f"(F1={np.max(f1s):.4f})")
        return self.threshold

    def evaluate(self, X_clean, X_adv, n_samples=200,
                 save_dir=None, eps_label=""):
        n = min(n_samples, len(X_clean), len(X_adv))
        print(f"  Evaluating on {n} clean + {n} adv samples...")
        sc, sa = [], []
        for i in range(n):
            sc.append(self.instability_score(
                torch.from_numpy(X_clean[i:i+1].astype(np.float32))))
            sa.append(self.instability_score(
                torch.from_numpy(X_adv[i:i+1].astype(np.float32))))
            if (i + 1) % 50 == 0:
                print(f"    [{i+1}/{n}] "
                      f"mean_clean={np.mean(sc):.4f}  "
                      f"mean_adv={np.mean(sa):.4f}")

        y_true   = np.array([0]*n + [1]*n)
        y_scores = np.array(sc + sa)
        y_pred   = (y_scores > self.threshold).astype(int)

        auc = roc_auc_score(y_true, y_scores)
        f1  = f1_score(y_true, y_pred, zero_division=0)
        ap  = average_precision_score(y_true, y_scores)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_scores)
        tpr = float(np.mean([s > self.threshold for s in sa]))
        fpr = float(np.mean([s > self.threshold for s in sc]))

        print(f"    AUC={auc:.4f}  F1={f1:.4f}  "
              f"TPR={tpr:.4f}  FPR={fpr:.4f}")

        if save_dir:
            save_dir = Path(save_dir)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            fig.suptitle(
                "FPIG-CFA Adversarial Detection  eps=" + str(eps_label),
                fontsize=13, fontweight="bold")

            axes[0].plot(fpr_arr, tpr_arr, color="#e74c3c", lw=2,
                         label="ROC (AUC=" + str(round(auc,3)) + ")")
            axes[0].plot([0,1],[0,1],"k--",lw=1,alpha=0.5)
            axes[0].scatter([fpr],[tpr],color="navy",s=100,zorder=5,
                            label="thresh=" + str(round(self.threshold,2)))
            axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
            axes[0].set_title("ROC Curve")
            axes[0].legend(fontsize=9); axes[0].grid(True, alpha=0.3)

            axes[1].hist(sc, bins=30, alpha=0.7, color="#2ecc71",
                         label="Clean", density=True)
            axes[1].hist(sa, bins=30, alpha=0.7, color="#e74c3c",
                         label="Adversarial", density=True)
            axes[1].axvline(self.threshold, color="navy", lw=2, ls="--",
                            label="thresh=" + str(round(self.threshold,2)))
            axes[1].set_xlabel("Instability Score")
            axes[1].set_ylabel("Density")
            axes[1].set_title("Score Distribution")
            axes[1].legend(fontsize=9); axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            out = save_dir / ("detector_roc_eps" + str(eps_label) + ".png")
            plt.savefig(out, dpi=150, bbox_inches="tight")
            plt.close()
            print("    ROC saved -> " + str(out))

        return {
            "auc": auc, "f1": f1, "average_precision": ap,
            "tpr": tpr, "fpr": fpr, "threshold": self.threshold,
            "mean_score_clean": float(np.mean(sc)),
            "mean_score_adv":   float(np.mean(sa)),
            "fpr_curve": fpr_arr.tolist(),
            "tpr_curve": tpr_arr.tolist(),
        }
