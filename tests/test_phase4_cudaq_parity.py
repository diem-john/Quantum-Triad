"""Run separately in barbeq_cudaq, using explicit CPU or GPU target."""
import json,os
from pathlib import Path
import numpy as np
import pytest
pytest.importorskip("cudaq")
from src.phase4_features import IdealMaps,check_parity,select_landmarks


def test_four_qubit_both_branches_cudaq():
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/phase4.quantum.json").read_text());x=np.random.default_rng(21).uniform(-np.pi,np.pi,size=(2,4,4,4));_,l=select_landmarks(x,42)
    maps=IdealMaps(cfg,42,"cudaq",os.getenv("BARBEQ_PHASE4_CUDAQ_TARGET","qpp-cpu"))
    report=check_parity(maps,x,l,cfg,42);assert report["passed"]
