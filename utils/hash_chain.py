import hashlib
import torch

class HashChain:
    """
    Computes a chain of hashes from input + quantized activations
    """
    def __init__(self):
        self.chain = []

    def compute(self, x_tensor, quantized_acts):
        """
        x_tensor: input flow tensor (1D)
        quantized_acts: list of tensors or np.arrays per layer
        """
        # Start chain with input tensor hash
        prev_hash = hashlib.sha256(x_tensor.cpu().numpy().tobytes()).digest()
        self.chain = [prev_hash]

        for q in quantized_acts:
            # Safely handle both torch.Tensor and np.ndarray
            if isinstance(q, torch.Tensor):
                q_bytes = q.cpu().numpy().tobytes()
            else:
                q_bytes = q.tobytes()

            data = prev_hash + q_bytes
            prev_hash = hashlib.sha256(data).digest()
            self.chain.append(prev_hash)

        return self.chain

    def verify(self, x_tensor, quantized_acts):
        computed_chain = self.compute(x_tensor, quantized_acts)
        return all(a == b for a, b in zip(self.chain, computed_chain))