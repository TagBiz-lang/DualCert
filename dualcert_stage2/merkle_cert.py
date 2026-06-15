#!/usr/bin/env python3
"""
merkle_cert.py  --  Risk-Aware Selective Certification for DualCert (Stage 2).

This extends the Stage-1 "certify-everything" scheme (SHA-256 hash chain + ECDSA)
with a Merkle-tree commitment that supports SELECTIVE VERIFICATION:

  * The certificate commits to the ENTIRE attribution vector (every feature),
    so integrity is never silently dropped -- any change to any leaf, including
    the low-importance tail, changes the signed root and is detected.

  * A verifier can check only the DECISION-RELEVANT features (top-k by risk) in
    O(k log n) time using compact Merkle inclusion proofs, WITHOUT possessing or
    re-hashing the full n-feature vector. This is where the overhead drops, at
    audit/verification scale and in transmitted-certificate size.

  * Each leaf binds the feature's POSITION (rank/index) and id, so promote/demote
    (reordering) attacks are detected -- moving an important feature changes its
    leaf and breaks its proof.

  * The signed payload also binds input hash, prediction, and a MODEL FINGERPRINT
    (hash of model weights), anchoring explanation -> input -> prediction -> model.
    This is the implementable first step toward full provenance (see README).

Security primitives are standard and unmodified (SHA-256, ECDSA/P-256). The
contribution is the construction and the risk-aware selective-verification
protocol layered on top, NOT any home-grown cipher.
"""

from __future__ import annotations
import hashlib
import json
import struct
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Optional

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.utils import (
    encode_dss_signature, decode_dss_signature,
)
from cryptography.exceptions import InvalidSignature


# ----------------------------------------------------------------------------- #
#  Low-level hashing helpers
# ----------------------------------------------------------------------------- #
def _sha256(*parts: bytes) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


# Domain-separation tags prevent a leaf hash from ever colliding with an
# internal-node hash (a classic Merkle second-preimage defense).
_LEAF_TAG = b"\x00"
_NODE_TAG = b"\x01"


def quantize(value: float, buckets: int = 256) -> int:
    """Quantize a normalized attribution in [0,1] to an integer bucket.
    Matches the spirit of the Stage-1 top-k quantizer but over the full vector."""
    v = 0.0 if value < 0 else (1.0 if value > 1 else value)
    return int(round(v * (buckets - 1)))


def leaf_hash(index: int, feature_id: int, q_value: int) -> bytes:
    """Position-bound leaf: H(0x00 || index || feature_id || quantized_value).

    Binding `index` (the feature's rank/slot) means a reordering attack that
    moves a feature to a different position yields a different leaf and fails
    verification, even though the raw value is unchanged.
    """
    payload = struct.pack(">III", index, feature_id, q_value)
    return _sha256(_LEAF_TAG, payload)


def node_hash(left: bytes, right: bytes) -> bytes:
    return _sha256(_NODE_TAG, left, right)


# ----------------------------------------------------------------------------- #
#  Merkle tree (full binary, duplicate-last padding)
# ----------------------------------------------------------------------------- #
class MerkleTree:
    """A Merkle tree over a list of leaf hashes.

    levels[0] = leaves, levels[-1] = [root]. Odd levels are padded by
    duplicating the last node (Bitcoin-style); padding is deterministic so the
    verifier reconstructs the same tree.
    """

    def __init__(self, leaves: List[bytes]):
        if not leaves:
            raise ValueError("MerkleTree needs >= 1 leaf")
        self.n = len(leaves)
        self.levels: List[List[bytes]] = [list(leaves)]
        while len(self.levels[-1]) > 1:
            cur = self.levels[-1]
            if len(cur) % 2 == 1:
                cur = cur + [cur[-1]]            # pad by duplication
            nxt = [node_hash(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
            self.levels.append(nxt)
        self.root: bytes = self.levels[-1][0]

    def proof(self, index: int) -> List[Tuple[str, bytes]]:
        """Inclusion proof for leaf `index`: list of (side, sibling_hash),
        bottom-up. `side` is 'L' or 'R' giving the sibling's position."""
        if not (0 <= index < self.n):
            raise IndexError(index)
        path: List[Tuple[str, bytes]] = []
        idx = index
        for level in self.levels[:-1]:
            lvl = level
            if len(lvl) % 2 == 1:
                lvl = lvl + [lvl[-1]]
            if idx % 2 == 0:                     # we are left child; sibling right
                path.append(("R", lvl[idx + 1]))
            else:                                # we are right child; sibling left
                path.append(("L", lvl[idx - 1]))
            idx //= 2
        return path


def verify_proof(leaf: bytes, index: int, proof: List[Tuple[str, bytes]],
                 root: bytes) -> bool:
    """Recompute the root from a leaf + its inclusion proof. O(log n) hashes."""
    h = leaf
    idx = index
    for side, sib in proof:
        if side == "R":
            h = node_hash(h, sib)
        elif side == "L":
            h = node_hash(sib, h)
        else:
            return False
        idx //= 2
    return h == root


# ----------------------------------------------------------------------------- #
#  Risk-aware feature selection
# ----------------------------------------------------------------------------- #
def select_risk_features(attr: List[float], mode: str = "mass",
                         k: int = 16, mass: float = 0.95) -> List[int]:
    """Return indices of the DECISION-RELEVANT features to verify selectively.

    mode='mass'  : smallest prefix of magnitude-ranked features whose cumulative
                   |attribution| reaches `mass` of the total (adaptive k).
    mode='topk'  : fixed top-k by |attribution|.

    Rationale: the explanation's decision content concentrates in its
    high-magnitude features; tampering that changes an analyst's/automated
    triage decision must touch one of these. The low-magnitude tail is still
    committed by the root (full integrity), just not in the fast-verify set.
    """
    order = sorted(range(len(attr)), key=lambda i: abs(attr[i]), reverse=True)
    if mode == "topk":
        return sorted(order[:k])
    total = sum(abs(a) for a in attr) or 1.0
    acc, chosen = 0.0, []
    for i in order:
        chosen.append(i)
        acc += abs(attr[i])
        if acc / total >= mass:
            break
    return sorted(chosen)


# ----------------------------------------------------------------------------- #
#  Selective certificate
# ----------------------------------------------------------------------------- #
@dataclass
class SelectiveCertificate:
    """A compact, signed certificate enabling selective verification.

    Holds the signed Merkle root (commitment to ALL features) plus, for each
    risk-selected feature, its quantized value + inclusion proof. The full
    attribution vector need NOT be transmitted or stored to verify the
    decision-relevant subset.
    """
    n_features: int
    risk_indices: List[int]
    risk_feature_ids: List[int]
    risk_qvalues: List[int]
    risk_proofs: List[List[Tuple[str, str]]]      # hex-encoded sibling hashes
    root_hex: str
    input_hash_hex: str
    model_fingerprint_hex: str
    prediction: int
    confidence: float
    consistency_rho: float
    signature_hex: str
    curve: str = "secp256r1"

    def size_bytes(self) -> int:
        """Approximate on-the-wire size of the compact certificate."""
        return len(json.dumps(asdict(self)).encode())


def _signed_payload(root: bytes, input_hash: bytes, model_fp: bytes,
                    prediction: int, confidence: float, rho: float,
                    n_features: int) -> bytes:
    """Canonical bytes that the ECDSA signature covers."""
    return _sha256(
        root, input_hash, model_fp,
        struct.pack(">i", prediction),
        struct.pack(">d", round(confidence, 6)),
        struct.pack(">d", round(rho, 6)),
        struct.pack(">I", n_features),
    )


def issue_certificate(attr: List[float], feature_ids: List[int],
                      input_bytes: bytes, model_fingerprint: bytes,
                      prediction: int, confidence: float, rho: float,
                      private_key: ec.EllipticCurvePrivateKey,
                      risk_mode: str = "mass", k: int = 16,
                      mass: float = 0.95) -> SelectiveCertificate:
    """Build + sign a selective certificate over the FULL attribution vector."""
    n = len(attr)
    qv = [quantize(a) for a in attr]
    leaves = [leaf_hash(i, feature_ids[i], qv[i]) for i in range(n)]
    tree = MerkleTree(leaves)

    risk_idx = select_risk_features(attr, mode=risk_mode, k=k, mass=mass)
    proofs = []
    for i in risk_idx:
        proofs.append([(side, sib.hex()) for side, sib in tree.proof(i)])

    input_hash = _sha256(input_bytes)
    payload = _signed_payload(tree.root, input_hash, model_fingerprint,
                              prediction, confidence, rho, n)
    sig = private_key.sign(payload, ec.ECDSA(hashes.SHA256()))

    return SelectiveCertificate(
        n_features=n,
        risk_indices=risk_idx,
        risk_feature_ids=[feature_ids[i] for i in risk_idx],
        risk_qvalues=[qv[i] for i in risk_idx],
        risk_proofs=proofs,
        root_hex=tree.root.hex(),
        input_hash_hex=input_hash.hex(),
        model_fingerprint_hex=model_fingerprint.hex(),
        prediction=prediction,
        confidence=confidence,
        consistency_rho=rho,
        signature_hex=sig.hex(),
    )


def verify_selective(cert: SelectiveCertificate,
                     public_key: ec.EllipticCurvePublicKey,
                     expected_model_fingerprint: Optional[bytes] = None
                     ) -> Dict[str, bool]:
    """Selectively verify a certificate. Returns a dict of independent checks.

    Cost is O(k log n): one signature check on the root + one O(log n) Merkle
    proof per risk feature. The full n-vector is never needed.
    """
    results: Dict[str, bool] = {}
    root = bytes.fromhex(cert.root_hex)

    # 1) Signature over the committed root + bound metadata.
    payload = _signed_payload(
        root, bytes.fromhex(cert.input_hash_hex),
        bytes.fromhex(cert.model_fingerprint_hex),
        cert.prediction, cert.confidence, cert.consistency_rho, cert.n_features)
    try:
        public_key.verify(bytes.fromhex(cert.signature_hex), payload,
                          ec.ECDSA(hashes.SHA256()))
        results["signature_valid"] = True
    except InvalidSignature:
        results["signature_valid"] = False

    # 2) Each risk feature is included at its committed position.
    ok = True
    for j, idx in enumerate(cert.risk_indices):
        leaf = leaf_hash(idx, cert.risk_feature_ids[j], cert.risk_qvalues[j])
        proof = [(side, bytes.fromhex(h)) for side, h in cert.risk_proofs[j]]
        if not verify_proof(leaf, idx, proof, root):
            ok = False
            break
    results["risk_features_valid"] = ok

    # 3) Optional provenance: does this certificate bind the model we expect?
    if expected_model_fingerprint is not None:
        results["model_provenance_valid"] = (
            bytes.fromhex(cert.model_fingerprint_hex) == expected_model_fingerprint)

    results["overall_valid"] = all(
        v for kk, v in results.items() if kk != "overall_valid")
    return results


# ----------------------------------------------------------------------------- #
#  Key + model-fingerprint helpers
# ----------------------------------------------------------------------------- #
def new_keypair() -> Tuple[ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey]:
    sk = ec.generate_private_key(ec.SECP256R1())
    return sk, sk.public_key()


def model_fingerprint(weight_bytes: bytes) -> bytes:
    """SHA-256 over serialized model weights -> binds explanation to model id."""
    return _sha256(weight_bytes)


# ----------------------------------------------------------------------------- #
#  Batch certification: amortize the ECDSA signature over B certificates
# ----------------------------------------------------------------------------- #
@dataclass
class BatchProof:
    """Membership of one sample's per-sample root inside a signed batch root."""
    sample_root_hex: str
    batch_index: int
    batch_proof: List[Tuple[str, str]]
    batch_root_hex: str
    batch_signature_hex: str


def issue_batch(sample_roots: List[bytes],
                private_key: ec.EllipticCurvePrivateKey
                ) -> Tuple[bytes, bytes, List[List[Tuple[str, bytes]]]]:
    """Build a Merkle tree over B per-sample roots and sign ONLY the batch root.
    Returns (batch_root, signature, per-sample inclusion proofs).
    One ECDSA signature now covers all B certificates."""
    tree = MerkleTree(sample_roots)
    payload = _sha256(b"BATCH", tree.root, struct.pack(">I", len(sample_roots)))
    sig = private_key.sign(payload, ec.ECDSA(hashes.SHA256()))
    proofs = [tree.proof(i) for i in range(len(sample_roots))]
    return tree.root, sig, proofs


def verify_batch_member(sample_root: bytes, index: int,
                        proof: List[Tuple[str, bytes]], batch_root: bytes,
                        batch_size: int, signature: bytes,
                        public_key: ec.EllipticCurvePublicKey) -> bool:
    """Verify one sample belongs to the signed batch (sig checked once per batch
    in practice; here per call for completeness)."""
    payload = _sha256(b"BATCH", batch_root, struct.pack(">I", batch_size))
    try:
        public_key.verify(signature, payload, ec.ECDSA(hashes.SHA256()))
    except InvalidSignature:
        return False
    return verify_proof(sample_root, index, proof, batch_root)
