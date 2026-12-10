"""Bootstrap-to-sampling variance ratio for a fixed population of contexts."""

import math
import time
import numpy as np
import pandas as pd
from . import transport as solver


def simulate(grid, reps, design, seed):
    early, bp, qp = design[:, 0], design[:, 1], design[:, 2:]
    H = len(bp)
    K = qp.shape[1]
    Z = 2 * H
    q = np.stack([qp, 1 - qp], axis=1).reshape(Z, K)
    loss = np.tile([1.0, 0.0], H)
    ell = qp.mean(axis=0)
    starts = {0} | {100 * 2**j for j in range(30)}
    chunks = []
    start_time = time.monotonic()
    max_centering = 0.0
    for begin in range(0, reps, 100):
        R = min(100, reps - begin)
        rngs = [
            np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(r, 0)))
            for r in range(begin, begin + R)
        ]
        test_rngs = [
            np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(r, 1)))
            for r in range(begin, begin + R)
        ]
        policies, counts, masses, records = [], [], [], []
        total_loss = np.zeros(R)
        for t in grid:
            past = t - 100
            if past in starts:
                avg = total_loss / past if past else np.full(R, 0.5)
                eta = min(0.8, 4 / math.sqrt(past + 1)) * (0.25 + 0.75 * avg)
                p0 = solver.sigmoid(
                    solver.logit(bp)[None, :]
                    + eta[:, None] * (solver.logit(early) - solver.logit(bp))[None, :]
                )
                pi = np.stack([p0, 1 - p0], axis=2).reshape(R, Z)
                policies.append(pi)
                counts.append(np.zeros((R, Z), dtype=np.int64))
                masses.append(0)
            piece = np.stack(
                [rng.multinomial(100, pp / H) for rng, pp in zip(rngs, pi)]
            )
            counts[-1] += piece
            masses[-1] += 100
            total_loss += piece[:, ::2].sum(1)
            real = np.sum(counts, axis=0)
            assert np.all(real.sum(1) == t)
            assert np.array_equal(total_loss, real[:, ::2].sum(1))
            test = np.array([2 * rng.integers(H) for rng in test_rngs])
            columns = real.copy()
            columns[np.arange(R), test] += 1
            pp, mm = np.stack(policies, axis=1), np.array(masses)
            weights, residual, iterations = solver.transport(pp, mm, columns, q)
            assert np.max(abs(np.einsum("rz,rzj->rj", columns, weights) - 1)) < 1e-9
            tw = weights[np.arange(R), test]
            estimate = np.einsum("rz,rzj,z->rj", real, weights, loss) + tw
            phi = weights * (loss[None, :, None] - estimate[:, None, :])
            tp = tw * (1 - estimate)
            cov = (
                np.einsum("rz,rzj,rzk->rjk", real, phi, phi, optimize=True)
                + tp[:, :, None] * tp[:, None, :]
            )
            centering = float(np.max(abs(np.einsum("rz,rzj->rj", real, phi) + tp)))
            max_centering = max(max_centering, centering)
            assert centering < 1e-9
            records.append(
                dict(
                    error=estimate - ell,
                    bootstrap_covariance=cov,
                    solver_residual=residual,
                    unique_contexts=np.count_nonzero(
                        real.reshape(R, H, 2).sum(2), axis=1
                    ),
                )
            )
        chunks.append(
            {key: np.stack([rr[key] for rr in records], axis=1) for key in records[0]}
        )
        print(
            begin + R,
            "/",
            reps,
            "histories;",
            len(grid),
            "checkpoints;",
            round(time.monotonic() - start_time, 1),
            "seconds",
            flush=True,
        )
    saved = {key: np.concatenate([cc[key] for cc in chunks]) for key in chunks[0]}
    saved.update(
        t=np.array(grid),
        ell=ell,
        candidate_lambdas=np.array([0, 6, 12]),
        context_source_ids=np.arange(H),
    )
    return saved


def summarize(z):
    rows = []
    detail = []
    for ci, t in enumerate(z["t"]):
        e = z["error"][:, ci]
        v = np.diagonal(z["bootstrap_covariance"][:, ci], axis1=1, axis2=2)
        R = len(e)
        mu = e.mean(0)
        var = e.var(0, ddof=1)
        vb = v.mean(0)
        ratios = vb / var
        influence = ratios * ((v - vb) / vb - ((e - mu) ** 2 - var) / var)
        ratio = float(ratios.mean())
        s = float(influence.mean(1).std(ddof=1) / np.sqrt(R))
        row = dict(
            t=int(t),
            mean_variance_ratio=ratio,
            mcse=s,
            ci_low=ratio - 1.96 * s,
            ci_high=ratio + 1.96 * s,
            min_candidate_ratio=float(ratios.min()),
            max_candidate_ratio=float(ratios.max()),
            mean_bootstrap_variance=float(vb.mean()),
            mean_sampling_variance=float(var.mean()),
            ratio_of_mean_variances=float(vb.mean() / var.mean()),
            mean_abs_bias_over_sd=float(np.mean(abs(mu) / np.sqrt(var))),
            repetitions=R,
        )
        rows.append(row)
        for j, lam in enumerate(z["candidate_lambdas"]):
            sj = float(influence[:, j].std(ddof=1) / np.sqrt(R))
            detail.append(
                dict(
                    t=int(t),
                    lambda_value=int(lam),
                    variance_ratio=float(ratios[j]),
                    ci_low=float(ratios[j] - 1.96 * sj),
                    ci_high=float(ratios[j] + 1.96 * sj),
                    mean_bootstrap_variance=float(vb[j]),
                    sampling_variance=float(var[j]),
                    bias_over_sd=float(mu[j] / np.sqrt(var[j])),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(detail)
