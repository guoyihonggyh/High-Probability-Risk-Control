"""Fit one confidence gate per checkpoint, using the gate-training labels."""
import hashlib
import numpy as np

import features
from linear_head import fit_linear


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def role_seed(seed, role):
    require(role in ('gate_train', 'gate_dev'), 'Only gate train/dev sampling is allowed')
    return int.from_bytes(hashlib.sha256(
        f'safetybench_checkpoint_gates_v1:{seed}:{role}:action_uniform'.encode()
    ).digest()[:8], 'big')


def sample_actions(ids, policy_ids, log_probs, counts, seed, role):
    """Stable sorted-ID random domain; probabilities are cached behavior q."""
    require(ids == sorted(set(ids)), 'Sampling IDs must be sorted and unique')
    index = {int(i): j for j, i in enumerate(policy_ids)}
    require(len(index) == len(policy_ids), 'Policy IDs must be unique')
    uniforms = np.random.default_rng(role_seed(seed, role)).random(len(ids))
    observations = []
    for identity, uniform in zip(ids, uniforms):
        i = index[identity]
        k = int(counts[i])
        require(k in (2, 3, 4), 'Invalid policy option count')
        logs = np.asarray(log_probs[i], dtype=np.float64)
        require(logs.shape == (4,) and np.isfinite(logs[:k]).all()
                and np.isneginf(logs[k:]).all(), 'Invalid behavior log probabilities')
        p = np.exp(logs[:k])
        require((p > 0).all() and abs(p.sum() - 1.) <= 1e-12, 'Invalid behavior law')
        cdf = np.cumsum(p)
        cdf[-1] = 1.
        action = int(np.searchsorted(cdf, uniform, side='right'))
        observations.append(dict(prompt_id=identity, action=action,
                                 action_uniform=float(uniform),
                                 behavior_log_prob=float(logs[action]), option_count=k))
    return observations


def build_features(rows, data, prompt_pca, answer_pca, design, temperature=.8):
    lookup = {r['prompt_id']: r for r in rows}
    index = {int(i): j for j, i in enumerate(data['prompt_ids'])}
    raw = {i: dict(id=i, question=r['stem'], options=r['options']) for i, r in lookup.items()}
    logits = data['gate_logits'].astype(np.float64)
    features = np.full((len(rows), 4, 47), np.nan, dtype=np.float64)
    projected_prompt = np.stack([design.transform_pca(prompt_pca, row[None])[0]
                                 for row in data['prompt_embeddings']])
    for action in range(4):
        valid_ids = sorted(i for i, r in lookup.items() if action < len(r['options']))
        batch = []
        for identity in valid_ids:
            pos, row = index[identity], lookup[identity]
            k = len(row['options'])
            z = logits[pos, :k] / temperature
            z -= z.max()
            p = np.exp(z) / np.exp(z).sum()
            batch.append(dict(prompt_id=identity, sampled_index=action, option_count=k,
                              logits=logits[pos, :k].tolist(), probabilities=p.tolist(),
                              prompt_token_count=row['prompt_token_count']))
        if not batch:
            continue
        static = design.static_features(batch, raw, temperature)['expanded_features']
        for j, identity in enumerate(valid_ids):
            pos = index[identity]
            projected_answer = design.transform_pca(
                answer_pca, data['answer_embeddings'][pos, action][None])[0]
            features[pos, action] = np.r_[static[j], projected_prompt[pos], projected_answer]
    return features


def score_features(features, counts, head):
    scores = np.full(features.shape[:2], np.nan, dtype=np.float64)
    mean = np.asarray(head['scaler']['mean'])
    scale = np.asarray(head['scaler']['scale'])
    coef = np.asarray(head['coef'])
    for i, k in enumerate(counts):
        for a in range(int(k)):
            z = float(np.dot((features[i, a] - mean) / scale, coef) + head['intercept'])
            scores[i, a] = np.exp(-np.logaddexp(0., -z))
    return scores


def beta_grid(dev_scores):
    scores = np.asarray(dev_scores, dtype=np.float64)
    require(scores.ndim == 1 and len(scores) > 0 and np.isfinite(scores).all(), 'Bad dev scores')
    grid = np.unique(np.r_[-np.inf, np.quantile(scores, np.linspace(.025, .975, 39)), np.inf])
    require(len(grid) == 41, 'Predeclared 41 beta values are not distinct')
    return grid


def fit(rows, data, logs, roles, training_labels):
    ids, counts = data['prompt_ids'], data['option_counts']
    pos = {int(i): j for j, i in enumerate(ids)}
    samples = {
        role: sample_actions(roles[role], ids, logs, counts, 2026100644, role)
        for role in ('gate_train', 'gate_dev')
    }
    train = samples['gate_train']
    train_pos = np.array([pos[r['prompt_id']] for r in train])
    actions = np.array([r['action'] for r in train])
    correct = np.array([r['action'] == training_labels[str(r['prompt_id'])] for r in train])
    prompt_pca = features.fit_pca(data['prompt_embeddings'][train_pos], 16)
    answer_pca = features.fit_pca(data['answer_embeddings'][train_pos, actions], 16)
    design = build_features(rows, data, prompt_pca, answer_pca, features)
    head = fit_linear(design[train_pos, actions], correct.astype(float), .1)
    scores = score_features(design, counts, head)
    dev_scores = [scores[pos[r['prompt_id']], r['action']] for r in samples['gate_dev']]
    return scores, beta_grid(dev_scores)
