import numpy as np

def conformal_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not len(scores) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected nonempty finite scores in [0,1].")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1).")
    rank = int(np.ceil((len(scores)+1)*(1-alpha)))
    return 1.0 if rank > len(scores) else float(np.partition(scores,rank-1)[rank-1])


def binary_nonconformity(failure_probs, labels):
    p = np.asarray(failure_probs, dtype=float).reshape(-1)
    y = np.asarray(labels).reshape(-1)
    if p.shape != y.shape or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all():
        raise ValueError("Expected aligned binary labels and probabilities.")
    return np.where(y == 1, 1-p, p)



class QuantumConformalPredictor:
    """Split Conformal Prediction wrapper for the Quantum Kernel Network (Engine Agnostic)."""

    def __init__(self, qkn_model=None, alpha=0.1):
        # qkn_model can be None if probabilities are calculated externally
        self.qkn = qkn_model
        self.alpha = alpha  # 1 - alpha = target coverage (e.g., 90%)
        self.q_hat = None

    def calibrate(self, X_cal=None, y_cal=None, X_train=None, cal_probs=None):
        """
        Calculates the non-conformity scores and the quantile (q_hat).
        Accepts raw probabilities (cal_probs) to support diverse ML backend engines (PyTorch, SVM, etc.).
        """
        # --- ROUTING LOGIC ---
        if cal_probs is None:
            if self.qkn is None or not hasattr(self.qkn, 'svm'):
                raise AttributeError("No cal_probs provided and underlying engine lacks an SVM predict_proba method.")
            if X_cal is None or X_train is None:
                raise ValueError("X_cal and X_train must be provided if cal_probs is None.")

            # Fallback to classical QSVM engine calculation
            K_cal = self.qkn.compute_kernel_matrix(X_cal, X_train)
            cal_probs = self.qkn.svm.predict_proba(K_cal)

        probs = np.asarray(cal_probs, dtype=float)
        labels = np.asarray(y_cal).reshape(-1)
        if probs.shape != (len(labels), 2) or not np.allclose(probs.sum(axis=1), 1) or np.any((probs < 0) | (probs > 1)):
            raise ValueError("Expected normalized binary probability rows.")
        self.q_hat = conformal_quantile(binary_nonconformity(probs[:,1], labels), self.alpha)
        return self.q_hat

    def predict_sets(self, X_test=None, X_train=None, classes=[0, 1], test_probs=None):
        """
        Outputs a prediction set for each test instance based on the calibrated q_hat threshold.
        """
        if self.q_hat is None:
            raise ValueError("Model is not calibrated. Please call calibrate() first.")

        # --- ROUTING LOGIC ---
        if test_probs is None:
            if self.qkn is None or not hasattr(self.qkn, 'svm'):
                raise AttributeError("No test_probs provided and underlying engine lacks an SVM predict_proba method.")
            if X_test is None or X_train is None:
                raise ValueError("X_test and X_train must be provided if test_probs is None.")

            # Fallback to classical QSVM engine calculation
            K_test = self.qkn.compute_kernel_matrix(X_test, X_train)
            test_probs = self.qkn.svm.predict_proba(K_test)

        prediction_sets = []
        for probs in test_probs:
            # A class is included in the prediction set if its predicted probability is >= (1 - q_hat)
            valid_classes = [c for c, p in zip(classes, probs) if 1.0 - p <= self.q_hat]
            prediction_sets.append(valid_classes)

        return prediction_sets