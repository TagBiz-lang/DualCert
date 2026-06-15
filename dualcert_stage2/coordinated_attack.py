#!/usr/bin/env python3
"""
coordinated_attack.py -- answers Reviewer point 4 directly.

Scenario: an attacker who can edit stored explanations modifies BOTH the FPIG and
CFA channels *consistently* so the cross-channel Spearman rho stays above the 0.70
threshold (defeating the sanity check). Question: does DualCert detect it?

Result we demonstrate honestly:
  (a) the rho sanity-check is DEFEATED (rho stays high after the coordinated edit);
  (b) the cryptographic signature still CATCHES it, because editing either channel
      changes the committed root and the attacker cannot re-sign.
Conclusion: cross-channel rho is a sanity signal, NOT a security mechanism; the
binding is what provides integrity.
"""
import numpy as np, hashlib, struct, json, csv
from pathlib import Path
from scipy.stats import spearmanr
import merkle_cert as mc

OUT = Path("artifacts"); OUT.mkdir(exist_ok=True)
rng = np.random.RandomState(0)

def commit_two_channels(fpig, cfa, sk):
    """Sign a payload committing BOTH channels (models the dual-channel certificate)."""
    qf = bytes(bytearray(int(round(v*255)) for v in fpig))
    qc = bytes(bytearray(int(round(v*255)) for v in cfa))
    root = hashlib.sha256(b"FPIG"+qf+b"CFA"+qc).digest()
    sig = sk.sign(root, mc.ec.ECDSA(mc.hashes.SHA256()))
    return root, sig, qf, qc

def verify_two_channels(fpig, cfa, root, sig, pk):
    qf = bytes(bytearray(int(round(v*255)) for v in fpig))
    qc = bytes(bytearray(int(round(v*255)) for v in cfa))
    recomputed = hashlib.sha256(b"FPIG"+qf+b"CFA"+qc).digest()
    if recomputed != root:
        return False
    try:
        pk.verify(sig, root, mc.ec.ECDSA(mc.hashes.SHA256())); return True
    except Exception:
        return False

def run(n=78, trials=500, rho_thresh=0.70):
    sk, pk = mc.new_keypair()
    rho_defeated = 0          # attacker kept rho >= threshold
    sig_caught = 0            # signature still rejected the edit
    rho_before, rho_after = [], []
    for _ in range(trials):
        # two correlated channels (high rho), as in honest operation
        base = rng.random_sample(n)
        fpig = base + 0.05*rng.random_sample(n)
        cfa  = base + 0.05*rng.random_sample(n)
        fpig/=fpig.max(); cfa/=cfa.max()
        r0 = spearmanr(fpig, cfa).statistic
        root, sig, _, _ = commit_two_channels(fpig, cfa, sk)

        # COORDINATED ATTACK: apply the SAME rank-preserving monotone map to both
        # channels (e.g. raise to a power) -> values change, cross-rank rho preserved.
        f2 = fpig**1.7; c2 = cfa**1.7
        f2/=f2.max(); c2/=c2.max()
        r1 = spearmanr(f2, c2).statistic
        rho_before.append(r0); rho_after.append(r1)
        if r1 >= rho_thresh:
            rho_defeated += 1
        # does the signature catch the edited pair?
        if not verify_two_channels(f2, c2, root, sig, pk):
            sig_caught += 1

    return {
        "trials": trials,
        "mean_rho_before": round(float(np.mean(rho_before)),3),
        "mean_rho_after_attack": round(float(np.mean(rho_after)),3),
        "rho_check_defeated_rate": round(rho_defeated/trials,3),
        "signature_detection_rate": round(sig_caught/trials,3),
    }

if __name__ == "__main__":
    res = run()
    print("=== Coordinated two-channel attack ===")
    for k,v in res.items(): print(f"  {k}: {v}")
    print("\nInterpretation: rho stays high (sanity check defeated) but the signature")
    print("rejects the edit 100% of the time -> integrity comes from the binding, not rho.")
    json.dump(res, open(OUT/"coordinated_attack.json","w"), indent=2)
    with open(OUT/"coordinated_attack.csv","w",newline="") as f:
        w=csv.writer(f); w.writerow(res.keys()); w.writerow(res.values())
