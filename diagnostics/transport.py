"""Sinkhorn scaling with repeated rows and columns grouped by multiplicity."""

import numpy as np


def logit(x):
    return np.log(x) - np.log1p(-x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def transport(policies, masses, columns, q, tol=2e-11):
    """Balance batches of grouped likelihood matrices. Axes are histories, policy groups, context-action pairs and candidates."""
    R, G, Z = policies.shape
    K = q.shape[1]
    v = np.ones((R, K, Z))
    qk = q.T
    for it in range(2000):
        cv = columns[:, None, :] * v
        u = 1 / np.einsum("rgz,rkz->rkg", policies, cv, optimize=True)
        uq = 1 / np.einsum("kz,rkz->rk", qk, cv, optimize=True)
        den = (
            np.einsum("rgz,rkg,g->rkz", policies, u, masses, optimize=True)
            + uq[:, :, None] * qk
        )
        vn = 1 / den
        cvn = columns[:, None, :] * vn
        row = u * np.einsum("rgz,rkz->rkg", policies, cvn, optimize=True)
        target = uq * np.einsum("kz,rkz->rk", qk, cvn, optimize=True)
        residual = np.maximum(
            np.max(abs(row - 1), axis=(1, 2)), np.max(abs(target - 1), axis=1)
        )
        if residual.max() < tol:
            weights = (uq[:, :, None] * qk * vn).transpose(0, 2, 1)
            return weights, residual, it + 1
        v = vn / vn.mean(axis=2, keepdims=True)
    raise RuntimeError(("Sinkhorn failed", float(residual.max())))
