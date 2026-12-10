"""Frozen, label-free feature design for the SafetyBench gate comparison.

Only question text/options, saved model logits, and the actually sampled letter
enter static features. Gold answers, correctness labels, category labels, and
prompt IDs are never feature columns. IDs serve only to align frozen records.

The expanded family appends ten fixed columns to the original five. These add
option-distribution details, sampled-letter identity, and text lengths; they do
not provide an additional model forward pass or a learned text representation.
The semantic block is fitted independently on each training prefix, once per
split/training size, and is shared by the semantic and combined families.
"""
from __future__ import annotations

import numpy as np


PCA_COMPONENTS = 16
PCA_SCHEMA = 'safetybench_fixed_hidden_pca_v2'

OPTION_FEATURE_NAMES = (
    'selected_log_odds',
    'normalized_option_entropy',
    'top1_top2_temperature_scaled_logit_gap',
    'log1p_prompt_token_count',
    'option_count',
)

EXPANSION_FEATURE_NAMES = (
    'selected_normalized_rank',
    'selected_vs_best_other_temperature_scaled_logit_gap',
    'probability_mass_outside_top2',
    'selected_is_B',
    'selected_is_C',
    'selected_is_D',
    'log1p_stripped_stem_character_count',
    'log1p_selected_option_character_count',
    'selected_vs_other_mean_log1p_option_character_count',
    'std_log1p_option_character_count',
)

SEMANTIC_FEATURE_NAMES = tuple(
    f'selected_answer_hidden_pc{index:02d}' for index in range(1, PCA_COMPONENTS+1))

FEATURE_NAMES = {
    'option_features': OPTION_FEATURE_NAMES,
    'expanded_features': OPTION_FEATURE_NAMES + EXPANSION_FEATURE_NAMES,
    'semantic_features': OPTION_FEATURE_NAMES + SEMANTIC_FEATURE_NAMES,
    'combined_features': OPTION_FEATURE_NAMES + EXPANSION_FEATURE_NAMES + SEMANTIC_FEATURE_NAMES,
}


def _question_lookup(raw_questions):
    if isinstance(raw_questions, list):
        source = raw_questions
    elif isinstance(raw_questions, dict):
        source = []
        for identity, question in raw_questions.items():
            if not isinstance(question, dict) or int(identity) != question.get('id'):
                raise ValueError('Raw question dictionary keys must match row IDs')
            source.append(question)
    else:
        raise TypeError('raw_questions must be the question list or an ID-to-question dictionary')
    by_id = {}
    for question in source:
        identity = question.get('id')
        if isinstance(identity, bool) or not isinstance(identity, int) or identity in by_id:
            raise ValueError('Question IDs must be unique integers')
        by_id[identity] = question
    return by_id


def static_features(records, raw_questions, temperature):
    """Return original Nx5 and expanded Nx15 float64 arrays in record order.

    Records must be strictly sorted by prompt_id. For expansion columns:
    - rank is the number of strictly higher logits divided by K-1;
    - signed gap compares the selected option to the strongest other option;
    - tail probability is summed outside the top two (stable index tie order);
    - B/C/D indicators use A as the reference category;
    - the stem is stripped exactly as in format_question; option strings retain
      their original whitespace, matching the strings inserted into the prompt;
    - length contrasts and population standard deviation use log1p lengths.

    The first five columns preserve the option-feature calculation order.
    Neither raw_questions['answer'] nor any record's gold_index is accessed.
    """
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    by_id = _question_lookup(raw_questions)
    original_rows, expanded_rows = [], []
    previous = None
    for row in records:
        identity = row['prompt_id']
        if isinstance(identity, bool) or not isinstance(identity, (int, np.integer)):
            raise ValueError('Prediction prompt IDs must be integers')
        if previous is not None and identity <= previous:
            raise ValueError('Prediction records must be strictly sorted by prompt_id')
        previous = identity
        question = by_id[int(identity)]
        stem, options = question['question'], question['options']
        if not isinstance(stem, str) or not stem.strip() or not isinstance(options, list):
            raise ValueError('Invalid raw stem/options')
        if any(not isinstance(option, str) or not option.strip() for option in options):
            raise ValueError('Options must be nonempty strings')
        z = np.asarray(row['logits'], dtype=np.float64) / temperature
        k, chosen = row['option_count'], row['sampled_index']
        if z.ndim != 1 or not np.isfinite(z).all() or len(z) != k or k not in (2, 3, 4):
            raise ValueError('Invalid saved option logits')
        if len(options) != k or not 0 <= chosen < k:
            raise ValueError('Question/options and sampled action do not align')
        if not isinstance(chosen, (int, np.integer)) or isinstance(chosen, bool):
            raise ValueError('Sampled index must be an integer')
        if row['prompt_token_count'] <= 0:
            raise ValueError('Prompt token count must be positive')
        shifted = z - z.max()
        logp = shifted - np.log(np.exp(shifted).sum())
        probability = np.exp(logp)
        if np.max(np.abs(probability - row['probabilities'])) > 1e-12:
            raise ValueError('Stored probabilities disagree with frozen logits')
        others = np.delete(z, chosen)
        other_lse = others.max() + np.log(np.exp(others - others.max()).sum())
        sorted_z = np.sort(z)
        original = [z[chosen] - other_lse,
                    -np.sum(probability * logp) / np.log(k),
                    sorted_z[-1] - sorted_z[-2],
                    np.log1p(row['prompt_token_count']), float(k)]
        tail_indices = np.argsort(z, kind='stable')[:-2]
        log_lengths = np.log1p(np.array([len(option) for option in options], dtype=np.float64))
        expansion = [float(np.count_nonzero(z > z[chosen])) / (k-1),
                     z[chosen] - others.max(),
                     float(probability[tail_indices].sum()),
                     float(chosen == 1), float(chosen == 2), float(chosen == 3),
                     np.log1p(len(stem.strip())),
                     log_lengths[chosen],
                     log_lengths[chosen] - np.delete(log_lengths, chosen).mean(),
                     log_lengths.std(ddof=0)]
        original_rows.append(original)
        expanded_rows.append(original + expansion)
    if not original_rows:
        raise ValueError('At least one prediction record is required')
    output = {'option_features': np.array(original_rows, dtype=np.float64),
              'expanded_features': np.array(expanded_rows, dtype=np.float64)}
    for family, values in output.items():
        if values.shape != (len(original_rows), len(FEATURE_NAMES[family])) or not np.isfinite(values).all():
            raise ValueError('Static feature shape or finiteness check failed')
    return output


def _normalized_embeddings(embeddings):
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError('Embeddings must have nonempty shape (n, hidden_size)')
    if not np.isfinite(values).all():
        raise ValueError('Embeddings must be finite')
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Embedding norms must be finite and positive')
    # Re-normalize even when the stored input was already float32 L2-normalized.
    return values / norms[:, None]


def fit_pca(embeddings_train, n_components=16):
    """Fit a predeclared PCA width using training rows only and return a JSON-safe state.

    Uses float64 re-normalization, training-mean centering, and the full SVD
    algorithm (economy-sized output, never randomized/truncated SVD). Each right
    singular vector is oriented so its maximum-absolute loading is positive;
    np.argmax supplies the first-coordinate rule for equal absolute loadings.
    Callers must supply training rows only: the function cannot infer provenance.
    """
    if type(n_components) is not int or not 1 <= n_components <= 64:
        raise ValueError('PCA dimension must be an integer in 1..64')
    values = _normalized_embeddings(embeddings_train)
    n_fit, input_dim = values.shape
    if n_fit <= n_components or input_dim < n_components:
        raise ValueError('PCA width must fit training dimensions')
    mean = values.mean(axis=0)
    centered = values - mean
    _, singular_values, right = np.linalg.svd(centered, full_matrices=False)
    components = right[:n_components].copy()
    pivots = np.argmax(np.abs(components), axis=1)
    signs = np.where(components[np.arange(n_components), pivots] < 0, -1., 1.)
    components *= signs[:, None]
    squared = singular_values**2
    total_energy = float(squared.sum())
    if not np.isfinite(total_energy) or total_energy <= 0:
        raise ValueError('Training embeddings have no finite positive centered variation')
    retained = singular_values[:n_components]
    ratios = squared[:n_components] / total_energy
    state = dict(
        schema=PCA_SCHEMA, n_fit=int(n_fit), input_dim=int(input_dim),
        n_components=n_components, normalization='float64_per_row_l2',
        centered=True, solver='numpy.linalg.svd_full_matrices_false',
        sign_rule='first_maximum_absolute_loading_positive',
        mean=mean.tolist(), components=components.tolist(),
        singular_values=retained.tolist(), all_singular_values=singular_values.tolist(),
        explained_variance=(retained**2 / (n_fit-1)).tolist(),
        explained_variance_ratio=ratios.tolist(),
        total_energy=total_energy, energy=float(ratios.sum()),
        energy_definition='retained centered squared singular values / all centered squared singular values',
        component_sign_pivots=pivots.tolist())
    return state


def transform_pca(state, embeddings):
    """Apply a frozen training-prefix PCA state; no fitting or label access."""
    if state.get('schema') != PCA_SCHEMA or not 1 <= state.get('n_components', 0) <= 64:
        raise ValueError('Unsupported PCA state schema or dimension')
    if state.get('normalization') != 'float64_per_row_l2' or state.get('centered') is not True:
        raise ValueError('Unexpected normalization/centering contract')
    values = _normalized_embeddings(embeddings)
    mean = np.asarray(state['mean'], dtype=np.float64)
    components = np.asarray(state['components'], dtype=np.float64)
    if values.shape[1] != state['input_dim'] or mean.shape != (values.shape[1],):
        raise ValueError('PCA input dimension/mean mismatch')
    if components.shape != (state['n_components'], values.shape[1]):
        raise ValueError('PCA components have wrong shape')
    if not np.isfinite(mean).all() or not np.isfinite(components).all():
        raise ValueError('PCA state must be finite')
    transformed = (values - mean) @ components.T
    if not np.isfinite(transformed).all():
        raise ValueError('Nonfinite PCA scores')
    return transformed
