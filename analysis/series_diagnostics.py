
import numpy as np


def analyze_series(series):
    values = np.asarray(series, dtype=float).flatten()

    if values.size == 0:
        raise ValueError("The series cannot be empty.")

    valid = np.isfinite(values)
    clean = values[valid]

    if clean.size == 0:
        raise ValueError("The series contains no finite values.")

    autocorrelation = np.nan

    if clean.size > 1 and np.std(clean) > 0:
        autocorrelation = np.corrcoef(clean[:-1], clean[1:])[0, 1]

    return {
        "observations": len(values),
        "valid_observations": len(clean),
        "missing_values": int(np.isnan(values).sum()),
        "infinite_values": int(np.isinf(values).sum()),
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "minimum": float(np.min(clean)),
        "maximum": float(np.max(clean)),
        "autocorrelation_lag1": float(autocorrelation)
    }
