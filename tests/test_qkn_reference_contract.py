import numpy as np
import pytest
from src.qkn_backend import create_qkn


def test_reference_backend_single_vector_draw_and_progress():
    backend = create_qkn("pennylane", n_qubits=2, layers=1)
    vector = backend.extract_quantum_features([0.3, -0.7])
    assert vector.shape == (2,) and np.isfinite(vector).all()
    assert isinstance(backend.draw_circuit([0.3, -0.7]), str)
    progress = []
    result = backend.extract_temporal_quantum_features(
        np.array([[[[0.3, -0.7]]]]), progress_callback=progress.append)
    assert tuple(result.shape) == (1, 1, 2, 1)
    assert progress[-1] == 1.0


def test_reference_backend_rejects_feature_truncation():
    backend = create_qkn("pennylane", n_qubits=2, layers=1)
    with pytest.raises(ValueError, match="truncation"):
        backend.extract_quantum_features([0.3, -0.7, 0.2])
