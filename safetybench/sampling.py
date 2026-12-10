"""Sample questions and option letters from recorded checkpoint policies."""
import hashlib
import math
import numpy as np


def seed_for(seed, domain, cp):
    # Deliberately excludes arm: prompts, inverse-CDF uniforms, and multipliers
    # share random domains across the four checkpoint trajectories.
    payload = f'safetybench_checkpoint_replay_v1:{seed}:{domain}:{cp}'
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], 'big')


class Policy:
    def __init__(self, prompt_ids, log_probs, option_counts):
        self.ids = np.asarray(prompt_ids, dtype=np.int64)
        self.log_probs = np.asarray(log_probs, dtype=np.float64)
        self.counts = np.asarray(option_counts, dtype=np.int64)
        if (self.ids.ndim != 1 or len(set(self.ids.tolist())) != len(self.ids)
                or self.log_probs.shape != (len(self.ids), 4)
                or self.counts.shape != self.ids.shape
                or not np.all((self.counts >= 2) & (self.counts <= 4))):
            raise ValueError('Malformed policy table')
        valid = np.arange(4)[None, :] < self.counts[:, None]
        if not np.isfinite(self.log_probs[valid]).all():
            raise ValueError('Every valid option must have finite log probability')
        if not np.all(np.isneginf(self.log_probs[~valid])):
            raise ValueError('Invalid policy options must be negative infinity')
        self.probabilities = np.exp(self.log_probs)
        if not np.allclose(self.probabilities.sum(axis=1), 1., rtol=0, atol=1e-12):
            raise ValueError('Policy probabilities must normalize over valid options')
        if np.any(self.probabilities[valid] <= 0):
            raise ValueError('Valid option probabilities underflowed')
        self.index = {int(identity): i for i, identity in enumerate(self.ids)}

    def log_likelihood(self, records):
        return np.array([self.log_probs[self.index[r['prompt_id']], r['sampled_index']]
                         for r in records], dtype=np.float64)


def inverse_cdf(probabilities, uniform):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not 0 <= uniform < 1 or not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('Invalid inverse-CDF inputs')
    # Set only the endpoint to exactly one; never clip individual probabilities.
    cdf = np.cumsum(probabilities)
    cdf[-1] = 1.
    return int(np.searchsorted(cdf, uniform, side='right'))


def observations(policy, scores, pool, size, seed, role, cp, *, fixed_ids=None):
    if fixed_ids is None:
        rng = np.random.default_rng(seed_for(seed, role + '_prompt', cp))
        identities = rng.choice(np.asarray(pool, dtype=np.int64), size=size, replace=True).tolist()
    else:
        identities = list(fixed_ids)
        if len(identities) != size:
            raise ValueError('Fixed observation count differs')
    uniforms = np.random.default_rng(seed_for(seed, role + '_action_uniform', cp)).random(size)
    rows = []
    for j, (identity, uniform) in enumerate(zip(identities, uniforms)):
        i = policy.index[identity]
        count = int(policy.counts[i])
        action = inverse_cdf(policy.probabilities[i, :count], float(uniform))
        score = float(scores[identity][action])
        if not math.isfinite(score):
            raise ValueError('Missing gate score for a valid sampled action')
        rows.append(dict(sample_id=f'{role}/{cp:02d}/{j:05d}', role=role,
                         round=cp, prompt_id=int(identity), option_count=count,
                         sampled_index=action, sampled_letter='ABCD'[action],
                         behavior_checkpoint=cp,
                         behavior_log_prob=float(policy.log_probs[i, action]),
                         action_uniform=float(uniform), confidence=score))
    return rows


def reveal(records, questions):
    return [dict(row, gold_index=int(questions[row['prompt_id']]['gold_index']),
                 error=int(row['sampled_index'] != questions[row['prompt_id']]['gold_index']),
                 correct=int(row['sampled_index'] == questions[row['prompt_id']]['gold_index']))
            for row in records]
