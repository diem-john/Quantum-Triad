import numpy as np


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km, scalar or broadcast array."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def rankine_vortex(v_max, r, r_max=30, x=0.5):
    """Local wind speed under the existing Rankine decay model."""
    r = np.asarray(r, dtype=float)
    if r_max <= 0 or x <= 0 or np.any(r < 0):
        raise ValueError("Rankine radius/exponent must be positive and distance nonnegative.")
    # Avoid evaluating inverse distance at r=0, where the inner branch is zero.
    return np.asarray(v_max) * np.where(r <= r_max, r / r_max,
                                        (r_max / np.maximum(r, r_max))**x)


def vulnerability_curve(local_wind):
    """Historical synthetic fragility score for local wind speed in m/s."""
    wind = np.asarray(local_wind)
    return np.where(wind < 15, 0.02,
                    np.where(wind < 30, 0.02 + 0.04 * (wind - 15),
                             np.minimum(0.95, 0.62 + 0.03 * (wind - 30))))
