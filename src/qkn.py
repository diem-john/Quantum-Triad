import torch
import pennylane as qml
from pennylane import numpy as pnp
import numpy as np


from src.stgnn import TemporalAttention, QuantumSpatiotemporalGNN


from src.qkn_interface import QKNBackend
from src.quantum_inputs import prepare_angle_vector


class QuantumKernelNetwork(QKNBackend):
    """
    Acts as a Quantum Feature Extractor.
    Dynamically swaps topologies and depth based on Optuna's Bayesian suggestions.
    """

    def __init__(self, n_qubits=3, layers=2, entangling_type="StronglyEntangling", seed=42):
        if n_qubits < 1 or layers < 1:
            raise ValueError("n_qubits and layers must be >= 1.")
        if entangling_type not in {"StronglyEntangling", "BasicEntangler"}:
            raise ValueError("Unsupported entangling_type.")
        self.n_qubits = n_qubits
        self.layers = layers
        self.entangling_type = entangling_type

        # C++ Lightning simulator for massive speedup during Bayesian evaluation
        self.dev = qml.device("lightning.qubit", wires=self.n_qubits)

        rng = np.random.RandomState(seed)

        if self.entangling_type == "StronglyEntangling":
            self.weights = pnp.array(rng.standard_normal((self.layers, self.n_qubits, 3)), requires_grad=False)
        else:
            self.weights = pnp.array(rng.standard_normal((self.layers, self.n_qubits)), requires_grad=False)

        @qml.qnode(self.dev, interface="autograd")
        def quantum_feature_map(inputs, weights):
            padded_inputs = prepare_angle_vector(inputs, self.n_qubits)

            qml.AngleEmbedding(padded_inputs, wires=range(self.n_qubits))

            if self.entangling_type == "StronglyEntangling":
                qml.StronglyEntanglingLayers(weights, wires=range(self.n_qubits))
            else:
                qml.BasicEntanglerLayers(weights, wires=range(self.n_qubits))

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.qnode = quantum_feature_map

    def extract_quantum_features(self, inputs):
        """Return a numerical Pauli-Z expectation feature vector."""
        inputs = prepare_angle_vector(inputs, self.n_qubits)
        return np.asarray(self.qnode(inputs, self.weights), dtype=np.float64)

    def draw_circuit(self, sample_features=None):
        inputs = np.zeros(self.n_qubits) if sample_features is None else sample_features
        return qml.draw(self.qnode)(prepare_angle_vector(inputs, self.n_qubits), self.weights)

    def extract_temporal_quantum_features(self, X_seq, progress_callback=None):
        """
        Extract quantum features, optionally reporting fractional progress via
        progress_callback(completed_fraction). The callback does not affect outputs.
        """
        if len(X_seq.shape) == 4:
            n_samples, n_nodes, n_steps, n_features = X_seq.shape
            extracted = np.zeros((n_samples, n_nodes, self.n_qubits, n_steps))
            total = n_samples * n_nodes * n_steps
            completed = 0
            for i in range(n_samples):
                for n in range(n_nodes):
                    for t in range(n_steps):
                        exp_vals = self.extract_quantum_features(X_seq[i, n, t, :])
                        extracted[i, n, :, t] = exp_vals
                        completed += 1
                        if progress_callback is not None and (completed == total or completed % max(1, total // 100) == 0):
                            progress_callback(completed / total)
            return torch.tensor(extracted, dtype=torch.float32)

        elif len(X_seq.shape) == 3:
            n_samples, n_steps, n_features = X_seq.shape
            extracted = np.zeros((n_samples, self.n_qubits, n_steps))
            total = n_samples * n_steps
            completed = 0
            for i in range(n_samples):
                for t in range(n_steps):
                    exp_vals = self.extract_quantum_features(X_seq[i, t, :])
                    extracted[i, :, t] = exp_vals
                    completed += 1
                    if progress_callback is not None and (completed == total or completed % max(1, total // 100) == 0):
                        progress_callback(completed / total)
            return torch.tensor(extracted, dtype=torch.float32)
        raise ValueError("Expected a 3D or 4D input tensor for quantum feature extraction.")