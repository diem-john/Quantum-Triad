"""Train-only standardization followed by effective row-wise branch weighting."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def fuse_weighted_features(a_train, a_test, b_train, b_test, b_weight):
    """Return weighted concatenations for the matched SVC experiment.

    Unlike multiplying before standardization, this preserves the intended
    relative scale. Divide each branch by sqrt(width) to avoid a wide landmark
    bank dominating the squared Euclidean distance merely through dimensionality.
    Endpoint weights suppress one branch. This is distinct from graph latent
    projection and complementary summation.
    """
    weight = float(b_weight)
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("b_weight must be in [0, 1].")
    a_train, a_test, b_train, b_test = [
        np.asarray(x, dtype=float) for x in (a_train, a_test, b_train, b_test)
    ]
    for tr, te in ((a_train, a_test), (b_train, b_test)):
        if tr.ndim != 2 or te.ndim != 2 or not min(tr.shape) or not min(te.shape):
            raise ValueError("Expected nonempty two-dimensional feature arrays.")
        if tr.shape[1] != te.shape[1] or not np.isfinite(tr).all() or not np.isfinite(te).all():
            raise ValueError("Branch features must have aligned widths and finite values.")
    if len(a_train) != len(b_train) or len(a_test) != len(b_test):
        raise ValueError("Branch rows must align.")
    a_scaler, b_scaler = StandardScaler(), StandardScaler()
    at = a_scaler.fit_transform(a_train)
    ae = a_scaler.transform(a_test)
    bt = b_scaler.fit_transform(b_train)
    be = b_scaler.transform(b_test)
    # sqrt weights makes the coefficients govern squared-distance contributions.
    a_factor = np.sqrt((1 - weight) / a_train.shape[1])
    b_factor = np.sqrt(weight / b_train.shape[1])
    return (
        np.concatenate((a_factor * at, b_factor * bt), axis=1),
        np.concatenate((a_factor * ae, b_factor * be), axis=1),
    )
