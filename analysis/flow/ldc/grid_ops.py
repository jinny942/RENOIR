"""Shared staggered-grid and fixed-boundary LDC operator calculations.

The Laplacian is spacing-scaled in the interior and zero on the boundary;
the resolvent matrix fixes boundary values with identity rows. These are not
the periodic phase operators used by the boiling predictor.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized

def center_v(v: np.ndarray) -> np.ndarray:
    return 0.5 * (v[:, :, :-1] + v[:, :, 1:])

def center_w(w: np.ndarray) -> np.ndarray:
    return 0.5 * (w[:, :-1, :] + w[:, 1:, :])

def gradients(field: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    dfdx = np.gradient(field, spacing, axis=1, edge_order=2)
    dfdy = np.gradient(field, spacing, axis=0, edge_order=2)
    return dfdx, dfdy

def discrete_laplacian(field: np.ndarray, spacing: float) -> np.ndarray:
    lap = np.zeros_like(field)
    lap[1:-1, 1:-1] = (
        field[1:-1, :-2]
        + field[1:-1, 2:]
        + field[:-2, 1:-1]
        + field[2:, 1:-1]
        - 4.0 * field[1:-1, 1:-1]
    ) / (spacing ** 2)
    return lap

def build_full_operator_solver(alpha: float, n: int, spacing: float):
    matrix = lil_matrix((n * n, n * n), dtype=np.float64)
    beta = alpha / (spacing ** 2)

    def flat_idx(i: int, j: int) -> int:
        return i * n + j

    for i in range(n):
        for j in range(n):
            row = flat_idx(i, j)
            if i == 0 or i == n - 1 or j == 0 or j == n - 1:
                matrix[row, row] = 1.0
            else:
                matrix[row, row] = 1.0 + 4.0 * beta
                matrix[row, flat_idx(i, j - 1)] = -beta
                matrix[row, flat_idx(i, j + 1)] = -beta
                matrix[row, flat_idx(i - 1, j)] = -beta
                matrix[row, flat_idx(i + 1, j)] = -beta
    return factorized(matrix.tocsc())

def exact_resolvent_inverse(rhs: np.ndarray, solve) -> np.ndarray:
    return solve(rhs.reshape(-1)).reshape(rhs.shape)
