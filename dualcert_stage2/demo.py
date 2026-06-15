#!/usr/bin/env python3
"""demo.py -- end-to-end walkthrough of Stage-2 selective certification."""
import random
import merkle_cert as mc

rng = random.Random(42)
n = 78                                   # IDS tabular feature count
attr = [rng.random() ** 4 for _ in range(n)]
fids = list(range(n))

sk, pk = mc.new_keypair()
model_fp = mc.model_fingerprint(b"transformer_256_8_4_weights_blob")

# Issue: commit to ALL 78 features, fast-verify the top-16 decision-relevant ones
cert = mc.issue_certificate(attr, fids, input_bytes=b"flow_record_0x1f",
                            model_fingerprint=model_fp, prediction=4,
                            confidence=0.972, rho=0.861, private_key=sk,
                            risk_mode="topk", k=16)
print(f"Issued certificate: commits to {cert.n_features} features, "
      f"fast-verifies {len(cert.risk_indices)} risk features, "
      f"compact size {cert.size_bytes()} bytes")

# Honest verification (auditor holds only the public key + the compact cert)
r = mc.verify_selective(cert, pk, expected_model_fingerprint=model_fp)
print("Honest verify:", r)

# Attack 1: tamper a certified (high-risk) feature
import copy
a1 = copy.deepcopy(cert); a1.risk_qvalues[0] ^= 0x55
print("Tamper top feature ->", mc.verify_selective(a1, pk, model_fp)["overall_valid"], "(expect False)")

# Attack 2: present a different model (provenance)
print("Wrong model        ->",
      mc.verify_selective(cert, pk, mc.model_fingerprint(b"other"))["model_provenance_valid"],
      "(expect False)")

print("\nThe full 78-vector was never transmitted to the verifier; only the "
      "signed root + 16 inclusion proofs were needed.")
