"""Run in barbeq_cudaq on explicit CPU or NVIDIA target."""
import os
import json
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("cudaq")
from src.phase5b_screen import initial_grid
from src.phase5b_parity import parity_candidate

def test_new_circuit_backend_reupload_and_scaled_zz():
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/phase5b.screen.json").read_text())
    grid=initial_grid(cfg); x=np.random.default_rng(21).uniform(-np.pi,np.pi,size=(6,4))
    ids=["aq_half_rx_d2_reupload","aq_full_ry_d2_reupload","aq_half_ry_d0",
         "bq_full_zz0_random_l8","bq_half_zz0.5_random_l8"]
    for name in ids:
        c=next(c for c in grid if c["id"]==name)
        report=parity_candidate(c,x,42,1e-5,"cudaq",os.getenv("BARBEQ_PHASE5B_CUDAQ_TARGET","qpp-cpu"))
        assert report["passed"],report
