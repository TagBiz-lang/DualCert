#!/usr/bin/env python3
"""
benchmark_selective.py -- quantifies the Stage-2 contribution.

Measures, as a function of feature-vector size n and risk-coverage mass:
  (a) VERIFICATION cost:  selective O(k log n)  vs  full O(n) re-hash.
  (b) CERTIFICATE SIZE:   compact (root + k proofs)  vs  full vector.
  (c) SECURITY COVERAGE:  fraction of decision-relevant attribution mass that
                          lies inside the fast-verify set (the rest is still
                          root-committed, so integrity = 100% regardless).

Outputs CSV + JSON for the paper. Pure-Python timing is indicative, not
absolute; the asymptotic separation (k log n vs n) is the point.
"""
import csv, json, time, random, statistics, hashlib, struct
import merkle_cert as mc


def full_verify_cost(attr, feature_ids):
    """Stage-1 style: recompute a hash over the ENTIRE quantized vector.
    This is the work a non-selective verifier must do per certificate."""
    h = hashlib.sha256()
    for i, a in enumerate(attr):
        h.update(struct.pack(">III", i, feature_ids[i], mc.quantize(a)))
    return h.digest()


def bench_one(n, mass, reps=200, seed=1):
    rng = random.Random(seed)
    sk, pk = mc.new_keypair()
    fids = list(range(n))
    mfp = mc.model_fingerprint(b"model-weights")

    # representative heavy-tailed attribution vectors
    vecs = [[rng.random() ** 4 for _ in range(n)] for _ in range(reps)]

    # issue certs (also gives us avg k and mass coverage)
    certs, ks, covers = [], [], []
    for attr in vecs:
        c = mc.issue_certificate(attr, fids, b"x", mfp, 1, 0.95, 0.85,
                                 sk, risk_mode="mass", mass=mass)
        certs.append(c)
        ks.append(len(c.risk_indices))
        tot = sum(abs(a) for a in attr) or 1.0
        covers.append(sum(abs(attr[i]) for i in c.risk_indices) / tot)

    # (a) selective verification time
    t0 = time.perf_counter()
    for c in certs:
        mc.verify_selective(c, pk, expected_model_fingerprint=mfp)
    t_sel = (time.perf_counter() - t0) / reps * 1e3   # ms/cert

    # (a') full re-hash verification time (signature check + full vector hash)
    t0 = time.perf_counter()
    for attr, c in zip(vecs, certs):
        # signature over root (same as selective) ...
        payload = mc._signed_payload(
            bytes.fromhex(c.root_hex), bytes.fromhex(c.input_hash_hex),
            mfp, c.prediction, c.confidence, c.consistency_rho, c.n_features)
        pk.verify(bytes.fromhex(c.signature_hex), payload,
                  mc.ec.ECDSA(mc.hashes.SHA256()))
        # ... PLUS re-hash the entire vector (the non-selective cost)
        full_verify_cost(attr, fids)
    t_full = (time.perf_counter() - t0) / reps * 1e3  # ms/cert

    # (b) sizes
    sel_size = statistics.mean(c.size_bytes() for c in certs)
    # full cert would need to carry all n quantized values + the signed root
    full_size = sel_size + (n - statistics.mean(ks)) * 4  # ~4B per extra qval

    return {
        "n": n, "mass": mass,
        "avg_k": round(statistics.mean(ks), 1),
        "coverage": round(statistics.mean(covers), 4),
        "verify_selective_ms": round(t_sel, 5),
        "verify_full_ms": round(t_full, 5),
        "speedup": round(t_full / t_sel, 2) if t_sel else None,
        "cert_selective_bytes": int(sel_size),
        "cert_full_bytes": int(full_size),
        "size_ratio": round(sel_size / full_size, 3),
        "integrity": 1.0,   # root commits to all leaves, always
    }


def main():
    rows = []
    print(f"{'n':>6} {'mass':>5} {'k':>6} {'cover':>6} "
          f"{'sel_ms':>8} {'full_ms':>8} {'x':>6} {'size_ratio':>10}")
    for n in [78, 128, 256, 512, 1024]:
        for mass in [0.90, 0.95, 0.99]:
            r = bench_one(n, mass)
            rows.append(r)
            print(f"{r['n']:>6} {r['mass']:>5} {r['avg_k']:>6} "
                  f"{r['coverage']:>6} {r['verify_selective_ms']:>8} "
                  f"{r['verify_full_ms']:>8} {r['speedup']:>6} "
                  f"{r['size_ratio']:>10}")

    with open("selective_benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open("selective_benchmark.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nsaved selective_benchmark.csv / .json")


if __name__ == "__main__":
    main()
