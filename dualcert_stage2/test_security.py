#!/usr/bin/env python3
"""
test_security.py -- correctness + security tests for merkle_cert.

Proves the scheme's claims:
  T1  honest certificate verifies (signature + all risk proofs).
  T2  tampering a HIGH-importance (certified) feature is caught.
  T3  tampering a LOW-importance (tail, uncertified) feature is STILL caught
       via the signed root  -> full integrity is preserved, not dropped.
  T4  REORDER attack (swap an important feature into another slot) is caught
       by position-bound leaves.
  T5  forged / wrong-key signature is rejected.
  T6  prediction tampering is caught (metadata is bound into the signature).
  T7  model-provenance mismatch is caught.
"""
import random, copy
import merkle_cert as mc


def _random_attr(n, seed):
    rng = random.Random(seed)
    # heavy-tailed: a few large, many small -> realistic attribution profile
    return [rng.random() ** 4 for _ in range(n)]


def build(n=128, seed=0):
    sk, pk = mc.new_keypair()
    attr = _random_attr(n, seed)
    fids = list(range(n))
    inp = bytes(f"input-{seed}".encode())
    mfp = mc.model_fingerprint(b"transformer-256-8-4-weights")
    cert = mc.issue_certificate(attr, fids, inp, mfp, prediction=3,
                                confidence=0.97, rho=0.85, private_key=sk,
                                risk_mode="mass", mass=0.95)
    return sk, pk, attr, fids, inp, mfp, cert


def test_T1_honest():
    sk, pk, *_ , mfp, cert = build()
    r = mc.verify_selective(cert, pk, expected_model_fingerprint=mfp)
    assert r["overall_valid"], r
    return "T1 honest-verify"


def test_T2_tamper_important():
    sk, pk, attr, fids, inp, mfp, cert = build()
    # flip the quantized value of the highest-risk feature in the cert
    bad = copy.deepcopy(cert)
    bad.risk_qvalues[0] ^= 0x5A            # corrupt a certified leaf value
    r = mc.verify_selective(bad, pk, expected_model_fingerprint=mfp)
    assert not r["risk_features_valid"], r
    assert not r["overall_valid"], r
    return "T2 tamper-important-caught"


def test_T3_tamper_tail():
    """Tamper a LOW-importance feature not in the risk set: must still break
    the signed root. We simulate by rebuilding the tree with one tail leaf
    changed and checking the root no longer matches the signed one."""
    sk, pk, attr, fids, inp, mfp, cert = build()
    risk = set(cert.risk_indices)
    tail = next(i for i in range(len(attr)) if i not in risk)
    qv = [mc.quantize(a) for a in attr]
    qv[tail] ^= 0x3C                       # corrupt an UNcertified tail feature
    leaves = [mc.leaf_hash(i, fids[i], qv[i]) for i in range(len(attr))]
    new_root = mc.MerkleTree(leaves).root.hex()
    assert new_root != cert.root_hex, "tail tamper must change the root"
    # and since the signature is over the original root, signature check fails
    # if an attacker tries to present the new root:
    forged = copy.deepcopy(cert); forged.root_hex = new_root
    r = mc.verify_selective(forged, pk, expected_model_fingerprint=mfp)
    assert not r["signature_valid"], r
    return "T3 tamper-tail-still-caught (full integrity preserved)"


def test_T4_reorder():
    sk, pk, attr, fids, inp, mfp, cert = build()
    # Attacker swaps the value/id of the top risk feature with another slot,
    # trying to demote an important feature. Position-bound leaves should fail.
    bad = copy.deepcopy(cert)
    if len(bad.risk_indices) >= 2:
        bad.risk_feature_ids[0], bad.risk_feature_ids[1] = \
            bad.risk_feature_ids[1], bad.risk_feature_ids[0]
    r = mc.verify_selective(bad, pk, expected_model_fingerprint=mfp)
    assert not r["risk_features_valid"], r
    return "T4 reorder-caught"


def test_T5_wrong_key():
    sk, pk, *_ , mfp, cert = build()
    _, pk2 = mc.new_keypair()              # different verifier key
    r = mc.verify_selective(cert, pk2, expected_model_fingerprint=mfp)
    assert not r["signature_valid"], r
    return "T5 wrong-key-rejected"


def test_T6_tamper_prediction():
    sk, pk, *_ , mfp, cert = build()
    bad = copy.deepcopy(cert); bad.prediction = 7    # was 3
    r = mc.verify_selective(bad, pk, expected_model_fingerprint=mfp)
    assert not r["signature_valid"], r
    return "T6 prediction-tamper-caught"


def test_T7_provenance():
    sk, pk, *_ , mfp, cert = build()
    other = mc.model_fingerprint(b"some-other-model")
    r = mc.verify_selective(cert, pk, expected_model_fingerprint=other)
    assert not r["model_provenance_valid"], r
    return "T7 provenance-mismatch-caught"


if __name__ == "__main__":
    tests = [test_T1_honest, test_T2_tamper_important, test_T3_tamper_tail,
             test_T4_reorder, test_T5_wrong_key, test_T6_tamper_prediction,
             test_T7_provenance]
    passed = 0
    for t in tests:
        try:
            msg = t(); passed += 1
            print(f"  PASS  {msg}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} security tests passed.")
