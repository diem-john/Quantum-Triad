"""Backend-independent validation of angle-encoded input vectors."""
import numpy as np


def prepare_angle_vector(inputs, n_qubits: int) -> np.ndarray:
    """Zero-pad short vectors, never silently drop selected input features."""
    if not isinstance(n_qubits, (int, np.integer)) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer.")
    vector = np.asarray(inputs, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Expected a nonempty one-dimensional feature vector.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Quantum inputs must be finite.")
    if vector.size > n_qubits:
        raise ValueError(
            f"{vector.size} features exceed {n_qubits} qubits. Select a documented "
            "feature subset or use an explicit encoding; truncation is prohibited."
        )
    result = np.zeros(n_qubits, dtype=np.float64)
    result[:vector.size] = vector
    return result
