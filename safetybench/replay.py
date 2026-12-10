"""Replay open-loop checkpoint policies and evaluate selective-answering controllers."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from bootstrap import select_thresholds, sinkhorn_log
from controls import rolling_select, rolling_update, select_cpc_style, select_ocrc_style
from sampling import Policy, observations, reveal, seed_for
from weights import matched_probe_weights


def load_tables(directory):
    checkpoints = []
    for step in range(0, 691, 69):
        with np.load(directory / f'step{step:05d}.npz', allow_pickle=False) as arrays:
            policy = Policy(arrays['ids'], arrays['log_probs'], arrays['counts'])
            scores = arrays['scores']
            grid = arrays['betas']
        valid = np.arange(4)[None, :] < policy.counts[:, None]
        if scores.shape != policy.log_probs.shape or not np.isfinite(scores[valid]).all():
            raise ValueError('Each valid option requires a finite gate score')
        if grid.shape != (41,) or not (grid[0] == -np.inf and grid[-1] == np.inf and np.all(np.diff(grid) > 0)):
            raise ValueError('Expected 39 ordered finite cutoffs plus both endpoints')
        score_map = {int(i): row for i, row in zip(policy.ids, scores)}
        checkpoints.append((policy, score_map, grid))
    return checkpoints


def initial_points(error, score, probe, grid):
    allow = score[None, :] >= grid[:, None]
    # Cleared-denominator comparison at the risk target 1/10.
    feasible = 10 * (allow @ error.astype('int64')) + 9 * (probe >= grid) <= allow.sum(axis=1)
    nonempty = allow.any(axis=1)
    first = np.flatnonzero(feasible & nonempty)
    suffix = np.flatnonzero(np.logical_and.accumulate(feasible[::-1])[::-1] & nonempty)
    return (int(first[0]) if first.size else len(grid) - 1,
            int(suffix[0]) if suffix.size else len(grid) - 1)


def selections(checkpoints, ids, gold, seed, warmup, bootstrap_draws, use_ltt):
    theta = threshold = None
    previous = []
    for cp, (policy, scores, grid) in enumerate(checkpoints):
        if cp == 0:
            history = reveal(observations(policy, scores, ids, warmup, seed, 'cal_warmup', cp), gold)
        else:
            old_scores = checkpoints[cp - 1][1]
            feedback_scores = [old_scores[r['prompt_id']][r['sampled_index']] for r in previous]
            theta, _ = rolling_update(theta, [r['error'] for r in previous], feedback_scores, threshold, .1)
        probe = observations(policy, scores, ids, 1, seed, 'probe', cp)[0]
        records = history + [probe]
        counts = Counter(r['behavior_checkpoint'] for r in history)
        groups = sorted(counts)
        kernel = np.vstack([checkpoints[g][0].log_likelihood(records) for g in groups + [cp]])
        masses = [counts[g] for g in groups] + [1]
        behavior = [r['behavior_log_prob'] for r in history]
        error = np.array([r['error'] for r in history])
        score = np.array([scores[r['prompt_id']][r['sampled_index']] for r in history])
        probe_score = probe['confidence']
        weights = matched_probe_weights(kernel, masses, behavior)
        balanced = sinkhorn_log(kernel, masses, tol=1e-8, max_iter=20000)
        sh = balanced['weights']
        args = dict(alpha=.1, probe_confidence=probe_score)
        hp = select_thresholds(sh, error, score, grid, **args, delta=.2, n_boot=bootstrap_draws,
                               seed=seed_for(seed, 'bootstrap', cp), multiplier_dimension=len(records))
        chosen = {'RCL-HP': hp['selected_index']}
        if cp == 0:
            first, suffix = initial_points(error, score, probe_score, grid)
            chosen.update({'RCL-E': first, 'O-CRC': first, 'U-CRC': first, 'CPC': suffix})
            theta = float(np.clip(grid[first], 0, 1))
        else:
            for name, weight in [('RCL-E', sh), ('O-CRC', weights['snips_probe']),
                                 ('U-CRC', weights['unweighted_probe'])]:
                chosen[name] = select_ocrc_style(weight, error, score, grid, **args)['selected_index']
            chosen['CPC'] = select_cpc_style(sh, error, score, grid, **args)['selected_index']
        rolling = rolling_select(theta, grid)
        threshold = rolling['selected_threshold']
        chosen['RollingRC'] = rolling['selected_index']
        if use_ltt:
            from scipy.stats import binom
            accepted = score[None, :] >= grid[:, None]
            n = accepted.sum(axis=1)
            k = accepted @ error
            eligible = np.flatnonzero((n > 0) & (binom.cdf(k, n, .1) <= .2 / 40))
            chosen['LTT'] = int(eligible[0]) if len(eligible) else 40
        yield cp, chosen
        if cp < len(checkpoints) - 1:
            feedback = observations(policy, scores, ids, 128, seed, 'cal_feedback', cp)
            previous = reveal(feedback + [probe], gold)
            history.extend(previous)


def population(checkpoints, ids, labels):
    results = []
    for policy, scores, grid in checkpoints:
        rows = [policy.index[i] for i in ids]
        q = policy.probabilities[rows]
        score = np.array([scores[i] for i in ids])
        wrong = np.arange(4)[None, :] != np.array([labels[i]['gold_index'] for i in ids])[:, None]
        metrics = []
        for beta in grid:
            accepted_prob = q * (score >= beta)
            answer = float(accepted_prob.sum() / len(ids))
            err = float((accepted_prob * wrong).sum() / len(ids))
            metrics.append((answer, err))
        results.append(metrics)
    return results


def load_labels(path):
    return {int(i): {'gold_index': label} for i, label in json.loads(path.read_text()).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--tables', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Destination CSV')
    parser.add_argument('--warmup', type=int, choices=(512, 1024, 4096), default=512)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--audit', action='store_true', help='Also evaluate thresholds on the held-out audit pool.')
    parser.add_argument('--ltt', action='store_true', help='Include the same-history LTT-Bonferroni baseline.')
    args = parser.parse_args()
    if args.repeats < 1 or args.bootstrap < 1:
        parser.error('Repeat and bootstrap counts must be positive')
    tables = load_tables(args.tables)
    roles = json.loads((args.data / 'roles.json').read_text())
    ids = roles['cal_stream']
    gold = load_labels(args.data / 'cal_stream_labels.json')
    decisions = []
    for repeat in range(args.repeats):
        results = selections(tables, ids, gold, 202610110001 + repeat,
                             args.warmup, args.bootstrap, args.ltt)
        for cp, choices in results:
            decisions.extend((repeat, cp, name, int(index)) for name, index in choices.items())
    fields = ('role', 'repeat', 'checkpoint', 'step', 'method', 'selected_index', 'answer',
              'joint_error', 'conditional_risk', 'satisfied', 'all_reject', 'cumulative_correct')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for role in (['cal_stream', 'audit'] if args.audit else ['cal_stream']):
            labels = gold if role == 'cal_stream' else load_labels(args.data / 'audit_labels.json')
            metrics = population(tables, roles[role], labels)
            cumulative = Counter()
            for repeat, cp, name, index in decisions:
                a, e = metrics[cp][index]
                risk = e / a if a else None
                cumulative[repeat, name] += len(roles[role]) * (a - e)
                writer.writerow(dict(role=role, repeat=repeat, checkpoint=cp, step=69 * cp,
                                     method=name, selected_index=index, answer=a, joint_error=e,
                                     conditional_risk=risk, satisfied=int(risk is None or risk <= .1 + 1e-12),
                                     all_reject=int(a == 0), cumulative_correct=cumulative[repeat, name]))


if __name__ == '__main__':
    main()
