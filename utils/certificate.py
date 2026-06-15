import hashlib
import ecdsa
import numpy as np
import torch


class Certificate:
    """
    Holds explanation certificate and digital signature
    """

    def __init__(
        self,
        input_tensor,
        feature_importances,
        hash_chain,
        predicted_class=None,
        confidence=None,
        private_key=None
    ):

        # --- Core fields (already used by pipeline) ---
        self.input_tensor = input_tensor
        self.feature_importances = feature_importances
        self.hash_chain = hash_chain

        # --- New optional prediction metadata ---
        self.predicted_class = predicted_class
        self.confidence = confidence

        # --- Signature ---
        self.signature = None
        self.private_key = private_key

        # Normalize tensors for stable serialization
        if isinstance(self.input_tensor, torch.Tensor):
            self.input_tensor = self.input_tensor.detach().cpu()

        if isinstance(self.feature_importances, torch.Tensor):
            self.feature_importances = self.feature_importances.detach().cpu().numpy()

        # Sign automatically if key provided
        if private_key:
            self.sign()

    def _serialize_data(self):
        """
        Serialize certificate contents for signing/verifying
        """

        # Hash chain
        chain_bytes = b''.join([h for h in self.hash_chain])

        # Feature importance bytes
        importance_bytes = self.feature_importances.tobytes()

        # Input tensor bytes
        input_bytes = self.input_tensor.numpy().tobytes()

        data = chain_bytes + importance_bytes + input_bytes

        # Include prediction metadata if available
        if self.predicted_class is not None:
            data += str(self.predicted_class).encode()

        if self.confidence is not None:
            data += str(self.confidence).encode()

        return data

    def sign(self):
        """
        Digitally sign the certificate
        """

        data = self._serialize_data()

        sk = ecdsa.SigningKey.from_string(
            self.private_key,
            curve=ecdsa.NIST256p
        )

        self.signature = sk.sign(data)

    def verify(self, public_key):
        """
        Verify certificate signature
        """

        if self.signature is None:
            return False

        data = self._serialize_data()

        vk = ecdsa.VerifyingKey.from_string(
            public_key,
            curve=ecdsa.NIST256p
        )

        return vk.verify(self.signature, data)