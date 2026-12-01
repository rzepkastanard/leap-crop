import numpy as np


def confusion_matrix(truth: np.ndarray, prediction: np.ndarray, classes: int) -> np.ndarray:
    y = np.asarray(truth)
    p = np.asarray(prediction)
    if y.ndim != 1 or y.shape != p.shape or y.size == 0 or classes < 2:
        raise ValueError('Expected equal nonempty one-dimensional labels')
    if not np.issubdtype(y.dtype, np.integer) or not np.issubdtype(p.dtype, np.integer):
        raise ValueError('Labels must be integers')
    if np.any(y < 1) or np.any(y > classes) or np.any(p < 1) or np.any(p > classes):
        raise ValueError('Labels must lie in 1..K')
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (y - 1, p - 1), 1)
    return matrix


def ordinal_metrics(truth: np.ndarray, prediction: np.ndarray, classes: int) -> dict[str, float]:
    matrix = confusion_matrix(truth, prediction, classes)
    y = np.asarray(truth)
    p = np.asarray(prediction)
    indices = np.arange(classes)
    weights = (indices[:, None] - indices[None, :]) ** 2 / (classes - 1) ** 2
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / matrix.sum()
    expected_disagreement = float((weights * expected).sum())
    qwk = float('nan') if expected_disagreement == 0 else 1 - float((weights * matrix).sum()) / expected_disagreement
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * np.diag(matrix), denom, out=np.zeros(classes, dtype=float), where=denom != 0)
    return {'exact_accuracy': float(np.mean(y == p)), 'off_by_one_accuracy': float(np.mean(np.abs(y - p) <= 1)),
            'ordinal_mae': float(np.mean(np.abs(y - p))), 'quadratic_weighted_kappa': qwk,
            'macro_f1_all_classes': float(f1.mean())}


def interval_metrics(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    y, lo, hi = np.asarray(truth), np.asarray(lower), np.asarray(upper)
    if y.ndim != 1 or y.size == 0 or y.shape != lo.shape or y.shape != hi.shape or np.any(lo > hi):
        raise ValueError('Expected equal nonempty arrays and ordered bounds')
    return {'coverage': float(np.mean((lo <= y) & (y <= hi))), 'mean_size': float(np.mean(hi - lo + 1))}
