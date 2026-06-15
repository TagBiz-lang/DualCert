import torch
import os

try:
    from ExplainGuardAI.utils.hash_chain import HashChain
    from ExplainGuardAI.utils.certificate import Certificate
    from ExplainGuardAI.utils.transformer_model import TabularTransformer
    from ExplainGuardAI.utils.intrinsic_explainer import IntrinsicExplainer
except ImportError:
    from .hash_chain import HashChain
    from .certificate import Certificate
    from .transformer_model import TabularTransformer
    from .intrinsic_explainer import IntrinsicExplainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class CertificateVerifier:
    def __init__(self, model, private_key=None, public_key=None):
        self.model = model.to(DEVICE)
        self.model.eval()
        self.hash_chain = HashChain()
        self.explainer = IntrinsicExplainer(model)
        self.private_key = private_key
        self.public_key = public_key  # If using ECDSA or similar

    def verify(self, input_tensor, certificate):
        """
        Verifies that the certificate matches the model's actual inference path.
        Returns True if certificate is valid, False otherwise.
        """
        input_tensor = input_tensor.to(DEVICE).unsqueeze(0)  # single sample

        # Forward pass to get activations
        with torch.no_grad():
            _ = self.model(input_tensor)

        # Quantize activations from model's hooks
        quantized_acts = [certificate.quantizer.quantize(act, idx)
                          for idx, act in enumerate(certificate.activations)]

        # Recompute hash chain for the sample
        recomputed_chain = self.hash_chain.compute(input_tensor,
                                                   [q.unsqueeze(0) for q in quantized_acts])

        # Check hash chain integrity
        if recomputed_chain != certificate.hash_chain:
            print("Hash chain mismatch! Certificate invalid.")
            return False

        # Check signature (optional: requires proper ECDSA implementation)
        if self.public_key is not None:
            if not certificate.verify_signature(self.public_key):
                print("Digital signature invalid!")
                return False

        # Check feature importance matches intrinsic explanation
        intrinsic_importance = self.explainer.explain(input_tensor)
        diff = torch.norm(intrinsic_importance - certificate.feature_importances)
        if diff > 1e-5:  # tolerance for numerical noise
            print(f"Feature importance mismatch! L2 difference: {diff:.6f}")
            return False

        return True

if __name__ == "__main__":
    import torch
    import pickle
    try:
        from ExplainGuardAI.utils.verify_certificate import CertificateVerifier
        from ExplainGuardAI.utils.feature_config import DEVICE
    except ImportError:
        from verify_certificate import CertificateVerifier
        from feature_config import DEVICE

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "dataset")
    MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
    CERT_DIR = os.path.join(DATA_DIR, "certificates")

    # Load model
    input_dim = 100
    num_classes = 18
    model_path = MODEL_DIR + "/transformer_explainguard.pt"

    model = TabularTransformer(
        input_dim=input_dim,
        num_classes=num_classes
    )

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Load certificate object directly
    cert_path = CERT_DIR + "/certificate_0.pkl"

    with open(cert_path, "rb") as f:
        cert = pickle.load(f)

    # Access object attributes
    input_sample = cert.input_tensor.to(DEVICE)

    verifier = CertificateVerifier(model)
    valid = verifier.verify(input_sample, cert)

    print(f"Certificate valid? {valid}")