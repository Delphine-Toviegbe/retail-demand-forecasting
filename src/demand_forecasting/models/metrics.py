import numpy as np


def rmsle(actual, predicted) -> float:
    """Root mean squared logarithmic error, the competition metric."""
    error = np.log1p(np.asarray(predicted)) - np.log1p(np.asarray(actual))
    return float(np.sqrt(np.mean(error**2)))


def wape(actual, predicted) -> float:
    """Weighted absolute percentage error: total error over total volume."""
    actual = np.asarray(actual)
    return float(np.abs(actual - np.asarray(predicted)).sum() / actual.sum())
