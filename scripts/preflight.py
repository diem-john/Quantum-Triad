"""Isolated workstation probes; no training, package installation or data mutation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import uuid

CORE = ("numpy", "pandas", "scipy", "sklearn", "networkx", "pytest")
REFERENCE = ("pennylane", "pennylane_lightning", "torch", "torch_geometric",
             "optuna", "streamlit", "plotly", "matplotlib", "geopandas", "shapely")


def package_versions():
    names = ("numpy", "pandas", "scipy", "scikit-learn", "networkx", "pytest",
             "pennylane", "pennylane-lightning", "torch", "torch-geometric",
             "optuna", "streamlit", "plotly", "matplotlib", "geopandas",
             "shapely", "cudaq", "cuda-quantum-cu12", "nvidia-cusparse-cu12",
             "nvidia-nvjitlink-cu12", "nvidia-cuda-runtime-cu12",
             "cudensitymat-cu12", "custatevec-cu12", "cutensornet-cu12")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def probe(name, require_gpu=False):
    if name == "core":
        for module in CORE:
            importlib.import_module(module)
        import numpy as np
        from src.validation_audit import binary_metrics
        result = binary_metrics([0, 1, 1], [0, 1, 0])
        assert result["TP"] == 1 and result["FN"] == 1
        return {"imports": list(CORE), "metric_smoke": True}
    if name == "reference":
        for module in REFERENCE:
            importlib.import_module(module)
        import numpy as np
        import torch
        from src.qkn_backend import create_qkn
        from src.qkn_kernel import QuantumFidelityKernel
        model = create_qkn("pennylane", n_qubits=2, layers=1)
        result = model.extract_quantum_features([0.3, -0.7])
        assert result.shape == (2,) and np.isfinite(result).all()
        kernel = QuantumFidelityKernel(n_qubits=2)
        gram = kernel.matrix([[0.3, -0.7], [0.5, 0.1]])
        assert np.allclose(gram, gram.T) and np.allclose(np.diag(gram), 1)
        assert np.linalg.eigvalsh(gram).min() >= -1e-7
        return {"imports": list(REFERENCE), "expectation": result.tolist(),
                "fidelity_gram": gram.tolist(), "torch_version": torch.__version__}
    if name == "torch_gpu":
        import torch
        if not torch.cuda.is_available() or not torch.cuda.device_count():
            raise RuntimeError("PyTorch cannot access a visible CUDA GPU.")
        tensor = torch.arange(4, device="cuda:0", dtype=torch.float32)
        assert (tensor * tensor).sum().item() == 14.0
        props = torch.cuda.get_device_properties(0)
        return {"device_count": torch.cuda.device_count(), "device": props.name,
                "visible_device_index": 0, "memory_bytes": props.total_memory,
                "torch_cuda": torch.version.cuda}
    if name == "cudaq":
        import numpy as np
        import cudaq
        from src.qkn_backend import create_qkn
        target = "nvidia" if require_gpu else "qpp-cpu"
        if not cudaq.has_target(target):
            raise RuntimeError(f"CUDA-Q target {target} unavailable.")
        if require_gpu and cudaq.num_available_gpus() < 1:
            raise RuntimeError("CUDA-Q detects no visible GPU.")
        inputs = [0.37, -1.12, 2.21]
        cpu = create_qkn("pennylane", n_qubits=3, layers=2)
        gpu = create_qkn("cudaq", n_qubits=3, layers=2, target=target)
        expected = cpu.extract_quantum_features(inputs)
        actual = gpu.extract_quantum_features(inputs)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        progress = []
        temporal = gpu.extract_temporal_quantum_features(
            np.asarray(inputs).reshape(1, 1, 1, 3), progress_callback=progress.append
        )
        assert tuple(temporal.shape) == (1, 1, 3, 1) and progress[-1] == 1
        return {"target_requested": target, "visible_gpus": cudaq.num_available_gpus(),
                "expectation": actual.tolist(), "reference": expected.tolist(),
                "max_absolute_error": float(np.max(np.abs(expected - actual))),
                "temporal_shape": list(temporal.shape)}
    raise ValueError(f"Unknown probe: {name}")


def run_probe(name, require_gpu, timeout):
    command = [sys.executable, "-m", "scripts.preflight", "--probe", name]
    if require_gpu:
        command.append("--require-gpu")
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        result = {"name": name, "passed": proc.returncode == 0, "returncode": proc.returncode}
        marker = "BARBEQ_PROBE_JSON="
        lines = [line for line in proc.stdout.splitlines() if line.startswith(marker)]
        if lines:
            result["details"] = json.loads(lines[-1][len(marker):])
        else:
            result["passed"] = False
        if not result["passed"]:
            result["stdout_tail"] = proc.stdout[-4000:]
            result["stderr_tail"] = proc.stderr[-8000:]
        return result
    except subprocess.TimeoutExpired:
        return {"name": name, "passed": False, "error": f"Timed out after {timeout} seconds"}


def capture(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def profile_probes(profile, require_gpu=False):
    """Require the GPU of the selected workload, not an unrelated runtime."""
    probes = ["core"]
    if profile != "core":
        probes.append("reference")
    if profile == "reference" and require_gpu:
        probes.append("torch_gpu")
    if profile == "cudaq":
        # The CUDA-Q probe itself requires an NVIDIA target if requested.
        # CPU-only Torch is deliberately used in this separate environment.
        probes.append("cudaq")
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["core", "reference", "cudaq"], default="reference")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Require the profile's GPU: PyTorch for reference; NVIDIA CUDA-Q target for cudaq.")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--probe", choices=["core", "reference", "torch_gpu", "cudaq"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        try:
            details = probe(args.probe, args.require_gpu)
            print("BARBEQ_PROBE_JSON=" + json.dumps(details))
            return 0
        except Exception:
            traceback.print_exc()
            return 1
    if args.require_gpu and args.profile == "core":
        parser.error("--require-gpu needs reference or cudaq profile")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    probes = profile_probes(args.profile, args.require_gpu)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile, "require_gpu": args.require_gpu,
        "python": sys.version, "platform": platform.platform(),
        "conda_environment": os.getenv("CONDA_DEFAULT_ENV"),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "git_sha": capture(["git", "rev-parse", "HEAD"]),
        "gpu_inventory": capture(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv"]),
        "package_versions": package_versions(),
        "checks": [],
    }
    for name in probes:
        result = run_probe(name, args.require_gpu, args.timeout)
        report["checks"].append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}", flush=True)
    report["passed"] = all(result["passed"] for result in report["checks"])
    output = args.output or Path("artifacts/preflight") / (
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Report: {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
