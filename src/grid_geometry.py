"""Deterministic synthetic Chiayi IEEE-33 geometry shared by UI and dataset.

The repository's 32 fixed branches and three documented normally-open ties
are retained verbatim. This is a synthetic geographic mapping, not a survey
of the utility network or an electrical feasibility model.
"""
from __future__ import annotations

import numpy as np

BASE_LAT, BASE_LON = 23.4800, 120.4400
COASTLINE_LON = 120.1500
BUS_IDS = tuple(range(1, 34))
BRANCHES = (
    (1, 2, 0.0922, 0.047, 'Fixed'),
    (2, 3, 0.493, 0.2511, 'Fixed'),
    (3, 4, 0.366, 0.1864, 'Fixed'),
    (4, 5, 0.3811, 0.1941, 'Fixed'),
    (5, 6, 0.819, 0.707, 'Fixed'),
    (6, 7, 0.1872, 0.6188, 'Fixed'),
    (7, 8, 0.7114, 0.2351, 'Fixed'),
    (8, 9, 1.03, 0.74, 'Fixed'),
    (9, 10, 1.044, 0.74, 'Fixed'),
    (10, 11, 0.1966, 0.065, 'Fixed'),
    (11, 12, 0.3744, 0.1238, 'Fixed'),
    (12, 13, 1.468, 1.155, 'Fixed'),
    (13, 14, 0.5416, 0.7129, 'Fixed'),
    (14, 15, 0.591, 0.526, 'Fixed'),
    (15, 16, 0.7463, 0.545, 'Fixed'),
    (16, 17, 1.289, 1.721, 'Fixed'),
    (17, 18, 0.732, 0.574, 'Fixed'),
    (2, 19, 0.164, 0.1565, 'Fixed'),
    (19, 20, 1.5042, 1.3554, 'Fixed'),
    (20, 21, 0.4095, 0.4784, 'Fixed'),
    (21, 22, 0.7089, 0.9373, 'Fixed'),
    (3, 23, 0.4512, 0.3083, 'Fixed'),
    (23, 24, 0.898, 0.7091, 'Fixed'),
    (24, 25, 0.896, 0.7011, 'Fixed'),
    (6, 26, 0.203, 0.1034, 'Fixed'),
    (26, 27, 0.2842, 0.1447, 'Fixed'),
    (27, 28, 1.059, 0.9337, 'Fixed'),
    (28, 29, 0.8042, 0.7006, 'Fixed'),
    (29, 30, 0.5075, 0.2585, 'Fixed'),
    (30, 31, 0.9744, 0.963, 'Fixed'),
    (31, 32, 0.3105, 0.3619, 'Fixed'),
    (32, 33, 0.341, 0.5302, 'Fixed'),
    (21, 8, 2.0, 2.0, 'Switchable'),
    (12, 22, 2.0, 2.0, 'Switchable'),
    (25, 29, 0.5, 0.5, 'Switchable'),
)
ANCHORS = {1: (BASE_LON, BASE_LAT), 18: (120.15, 23.45),
           22: (120.18, 23.38), 25: (120.20, 23.55), 33: (120.25, 23.40)}
ARMS = (tuple(range(1, 19)), (2, 19, 20, 21, 22),
        (3, 23, 24, 25), (6, 26, 27, 28, 29, 30, 31, 32, 33))


def bus_geometry():
    """Return WGS84 (longitude, latitude) coordinates and static exposure."""
    coords = dict(ANCHORS)
    for arm in ARMS:
        start, end = np.asarray(coords[arm[0]]), np.asarray(coords[arm[-1]])
        for i, bus in enumerate(arm):
            if bus not in coords:
                point = start + (end - start) * i / (len(arm) - 1)
                coords[bus] = tuple(map(float, point))
    exposure = {bus: float(np.clip(1 - (coords[bus][0] - COASTLINE_LON)
                                   / (BASE_LON - COASTLINE_LON), 0, 1))
                for bus in BUS_IDS}
    return {bus: coords[bus] for bus in BUS_IDS}, exposure


def fixed_edge_index():
    """Zero-indexed bidirectional active radial edges in canonical bus order."""
    fixed = [(u - 1, v - 1) for u, v, _, _, kind in BRANCHES if kind == "Fixed"]
    return np.asarray(fixed + [(v, u) for u, v in fixed], dtype=np.int64).T


def validate_geometry():
    coords, exposure = bus_geometry()
    if set(coords) != set(BUS_IDS) or len(set(coords.values())) != 33:
        raise ValueError("Expected exactly 33 distinct bus coordinates.")
    adjacency = {bus: set() for bus in BUS_IDS}
    seen = set()
    for u, v, r, x, kind in BRANCHES:
        pair = tuple(sorted((u, v)))
        if u not in adjacency or v not in adjacency or u == v or pair in seen:
            raise ValueError("Invalid/duplicate branch.")
        if not np.isfinite([r, x]).all() or r <= 0 or x <= 0:
            raise ValueError("Invalid branch impedance.")
        seen.add(pair)
        if kind == "Fixed":
            adjacency[u].add(v)
            adjacency[v].add(u)
        elif kind != "Switchable":
            raise ValueError("Unknown branch type.")
    visited, pending = set(), [1]
    while pending:
        bus = pending.pop()
        if bus not in visited:
            visited.add(bus)
            pending.extend(adjacency[bus] - visited)
    if visited != set(BUS_IDS) or sum(map(len, adjacency.values())) != 64:
        raise ValueError("Fixed network must be a connected 32-edge tree.")
    for bus, (lon, lat) in coords.items():
        if not (118 <= lon <= 123 and 21 <= lat <= 26 and 0 <= exposure[bus] <= 1):
            raise ValueError("Coordinates/exposure outside configured region.")
    return {"bus_count": 33, "fixed_branch_count": 32,
            "normally_open_documented_ties": len(BRANCHES) - 32,
            "radial_connected": True, "crs": "EPSG:4326"}
