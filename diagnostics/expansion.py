"""First-order expansion, predictable covariance and score diagnostics."""

import time
import numpy as np
from . import transport as solver


def diagnose(cc, pp, mm, q, b, ell, ghost, w, residual):
    R, G, Z = cc.shape
    t = int(mm.sum())
    n = t + 1
    H = Z // 2
    loss = np.tile([1.0, 0.0], H)
    joint = pp / H
    g = q / b[:, None] * (loss[:, None] - ell)
    d = np.einsum("rgz,zj->rgj", joint, g)
    psi = g[None, None, :, :] - d[:, :, None, :]
    assert np.max(abs(np.einsum("rgz,rgzj->rgj", joint, psi))) < 2e-12
    real = cc.sum(1)
    tw = w[np.arange(R), ghost]
    estimate = np.einsum("rz,rzj,z->rj", real, w, loss) + tw
    phi = w * (loss[None, :, None] - estimate[:, None, :])
    tg = tw * (1 - estimate)
    first = np.einsum("rgz,rgzj->rj", cc, psi) / n
    covariance = (
        np.einsum("rz,rzj,rzk->rjk", real, phi, phi) + tg[:, :, None] * tg[:, None, :]
    )
    score = (
        np.einsum("rgz,rgzj->rj", cc, (n * phi[:, None, :, :] - psi) ** 2)
        + (n * tg) ** 2
    ) / n
    bracket = np.einsum("g,rgz,rgzj,rgzk->rjk", mm, joint, psi, psi, optimize=True) / n
    assert np.max(abs(np.einsum("rz,rzj->rj", real, phi) + tg)) < 1e-9
    distance = np.sum(
        (joint - b[None, None, :] / H) ** 2 / (b[None, None, :] / H), axis=2
    )
    return dict(
        estimate=estimate,
        error=estimate - ell,
        first=first,
        remainder=estimate - ell - first,
        bootstrap_covariance=covariance,
        score_mse=score,
        bracket=bracket,
        test_weight=tw,
        probability_stabilization=distance @ mm / t,
        solver_residual=residual,
    )


def simulate(grid, reps, design, seed):
    early, bp = design[:, 0], design[:, 1]
    qp = design[:, 2:]
    b = np.column_stack([bp, 1 - bp]).ravel()
    q = np.stack([qp, 1 - qp], axis=1).reshape(-1, qp.shape[1])
    ell = qp.mean(axis=0)
    H = len(bp)
    Z = 2 * H
    loss = np.tile([1.0, 0.0], H)
    g = q / b[:, None] * (loss[:, None] - ell)
    V = np.einsum("z,zj,zk->jk", b / H, g, g)
    starts = time.monotonic()
    chunks = []
    for begin in range(0, reps, 100):
        ids = list(range(begin, min(begin + 100, reps)))
        R = len(ids)
        primary = [
            np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, r, 0)))
            for r in ids
        ]
        bridge = [
            np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, r, 1)))
            for r in ids
        ]
        policies = []
        counts = []
        masses = []
        total_loss = np.zeros(R)
        past = 0
        end = 100
        snaps = []
        while past < max(grid):
            size = end - past
            avg = total_loss / past if past else np.full(R, 0.5)
            eta = min(0.8, 4 / np.sqrt(past + 1)) * (0.25 + 0.75 * avg)
            p0 = solver.sigmoid(
                solver.logit(bp)[None, :]
                + eta[:, None] * (solver.logit(early) - solver.logit(bp))[None, :]
            )
            pi = np.stack([p0, 1 - p0], axis=2).reshape(R, Z)
            full = np.stack(
                [rng.multinomial(size, p / H) for rng, p in zip(primary, pi)]
            )
            remain = full.copy()
            remaining = size
            current = past
            policies.append(pi)
            counts.append(np.zeros_like(full))
            masses.append(0)
            for t in [x for x in grid if past < x <= end]:
                step = t - current
                piece = (
                    remain.copy()
                    if step == remaining
                    else np.stack(
                        [
                            rng.multivariate_hypergeometric(c, step)
                            for rng, c in zip(bridge, remain)
                        ]
                    )
                )
                remain -= piece
                remaining -= step
                counts[-1] += piece
                masses[-1] += step
                current = t
                assert np.array_equal(counts[-1] + remain, full)
                ghost = np.array(
                    [
                        2
                        * np.random.default_rng(
                            np.random.SeedSequence(seed, spawn_key=(1, r, 2, t))
                        ).integers(H)
                        for r in ids
                    ]
                )
                pp = np.stack(policies, axis=1)
                cc = np.stack(counts, axis=1)
                mm = np.array(masses)
                columns = cc.sum(1)
                columns[np.arange(R), ghost] += 1
                w, res, it = solver.transport(pp, mm, columns, q)
                d = diagnose(cc, pp, mm, q, b, ell, ghost, w, res)
                snaps.append(d)
            counts[-1] = full
            masses[-1] = size
            total_loss += full[:, ::2].sum(1)
            past = end
            end *= 2
        chunks.append({k: np.stack([s[k] for s in snaps], axis=1) for k in snaps[0]})
        print(
            f"{begin + R}/{reps} histories, {len(grid)} checkpoints, {time.monotonic() - starts:.1f} s",
            flush=True,
        )
    saved = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    saved.update(
        n_real=np.array(grid), ell=ell, Vlimit=V, candidate_lambdas=np.array([0, 6, 12])
    )
    return saved
