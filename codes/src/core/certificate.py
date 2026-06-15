"""Core certificate and cryptographic components"""

import hashlib
import ecdsa
import numpy as np
import torch
from datetime import datetime
import uuid


class Certificate:
    """Holds explanation certificate and digital signature"""

    def __init__(
        self,
        input_tensor,
        feature_importances,
        hash_chain,
        predicted_class=None,
        confidence=None,
        private_key=None,
        signature=None,
        timestamp=None,
        model_version_hash=None,
    ):
        self.input_tensor = input_tensor
        self.feature_importances = feature_importances
        self.hash_chain = hash_chain
        self.predicted_class = predicted_class
        self.confidence = confidence
        self.signature = signature
        self.private_key = private_key
        self.timestamp = timestamp or datetime.utcnow().isoformat()
        self.model_version_hash = model_version_hash or self._generate_default_version_hash()
        self.certificate_id = str(uuid.uuid4())

        # Normalize tensors
        if isinstance(self.input_tensor, torch.Tensor):
            self.input_tensor = self.input_tensor.detach().cpu()

        if isinstance(self.feature_importances, torch.Tensor):
            self.feature_importances = self.feature_importances.detach().cpu().numpy()

        if isinstance(self.feature_importances, np.ndarray):
            self.feature_importances = self.feature_importances.reshape(-1)

        if private_key and signature is None:
            self.sign()

    def _generate_default_version_hash(self):
        """Generate a default version hash using current timestamp"""
        return hashlib.sha256(datetime.utcnow().isoformat().encode()).hexdigest()[:16]

    def _serialize_data(self):
        """Serialize certificate contents for signing"""
        chain_bytes = b''.join([h for h in self.hash_chain])
        importance_bytes = self.feature_importances.tobytes()
        input_bytes = self.input_tensor.numpy().tobytes()

        data = chain_bytes + importance_bytes + input_bytes

        if self.predicted_class is not None:
            data += str(self.predicted_class).encode()

        if self.confidence is not None:
            data += str(self.confidence).encode()

        # Include metadata in serialization
        data += self.timestamp.encode()
        data += self.model_version_hash.encode()
        data += self.certificate_id.encode()

        return data

    def sign(self):
        """Digitally sign the certificate"""
        data = self._serialize_data()
        sk = ecdsa.SigningKey.from_string(self.private_key, curve=ecdsa.NIST256p)
        self.signature = sk.sign(data)

    def verify(self, public_key):
        """Verify certificate signature"""
        if self.signature is None:
            return False

        data = self._serialize_data()
        try:
            public_key.verify(self.signature, data)
            return True
        except ecdsa.BadSignatureError:
            return False

    def verify_hash_chain(self, x_tensor, quantized_acts):
        """Verify hash chain consistency independently"""
        prev_hash = hashlib.sha256(x_tensor.cpu().numpy().tobytes()).digest()
        computed_chain = [prev_hash]

        for q in quantized_acts:
            if isinstance(q, torch.Tensor):
                q_bytes = q.cpu().numpy().tobytes()
            else:
                q_bytes = q.tobytes()

            data = prev_hash + q_bytes
            prev_hash = hashlib.sha256(data).digest()
            computed_chain.append(prev_hash)

        # Verify chain matches
        if len(computed_chain) != len(self.hash_chain):
            return False

        return all(a == b for a, b in zip(self.hash_chain, computed_chain))

    def tamper(self, feature_indices=None, perturbation_magnitude=0.1):
        """
        Create a tampered copy for testing tampering detection.
        
        Args:
            feature_indices: Indices of features to tamper with (None = all)
            perturbation_magnitude: Magnitude of perturbation to apply
            
        Returns:
            Tampered copy of this certificate
        """
        import copy
        tampered = copy.deepcopy(self)
        
        # Modify feature importances
        if feature_indices is None:
            feature_indices = list(range(len(tampered.feature_importances)))
        
        for idx in feature_indices:
            if idx < len(tampered.feature_importances):
                tampered.feature_importances[idx] *= (1.0 + perturbation_magnitude)
        
        # Invalidate signature since data changed
        tampered.signature = None
        
        return tampered

    def to_dict(self):
        """Convert certificate to dictionary for JSON serialization"""
        return {
            "certificate_id": self.certificate_id,
            "timestamp": self.timestamp,
            "model_version_hash": self.model_version_hash,
            "input_tensor": self.input_tensor.numpy().tolist() if hasattr(self.input_tensor, "numpy") else list(self.input_tensor),
            "feature_importances": self.feature_importances.tolist() if isinstance(self.feature_importances, np.ndarray) else list(self.feature_importances),
            "hash_chain": [h.hex() if isinstance(h, bytes) else h for h in self.hash_chain],
            "predicted_class": int(self.predicted_class) if self.predicted_class is not None else None,
            "confidence": float(self.confidence) if self.confidence is not None else None,
            "signature": self.signature.hex() if self.signature is not None and isinstance(self.signature, bytes) else None,
            "private_key": self.private_key.hex() if self.private_key is not None and isinstance(self.private_key, bytes) else None,
        }

    @staticmethod
    def from_dict(data):
        """Reconstruct certificate from dictionary"""
        cert = Certificate(
            input_tensor=torch.tensor(data["input_tensor"], dtype=torch.float32),
            feature_importances=np.array(data["feature_importances"], dtype=np.float32),
            hash_chain=[bytes.fromhex(h) if isinstance(h, str) else h for h in data["hash_chain"]],
            predicted_class=data.get("predicted_class"),
            confidence=data.get("confidence"),
            private_key=bytes.fromhex(data["private_key"]) if data.get("private_key") else None,
            signature=bytes.fromhex(data["signature"]) if data.get("signature") else None,
            timestamp=data.get("timestamp"),
            model_version_hash=data.get("model_version_hash"),
        )
        cert.certificate_id = data.get("certificate_id", cert.certificate_id)
        return cert

    def save(self, filepath):
        """Save certificate to JSON (.json) or Pickle (.pkl/.pickle)."""
        import json
        import pickle

        cert_data = self.to_dict()
        suffix = str(filepath).lower()

        if suffix.endswith(".pkl") or suffix.endswith(".pickle"):
            with open(filepath, "wb") as f:
                pickle.dump(cert_data, f)
        else:
            with open(filepath, "w") as f:
                json.dump(cert_data, f, indent=2)

    @staticmethod
    def load(filepath):
        """Load certificate from JSON (.json) or Pickle (.pkl/.pickle)."""
        import json
        import pickle

        suffix = str(filepath).lower()
        if suffix.endswith(".pkl") or suffix.endswith(".pickle"):
            with open(filepath, "rb") as f:
                data = pickle.load(f)
        else:
            with open(filepath, "r") as f:
                data = json.load(f)
        return Certificate.from_dict(data)
