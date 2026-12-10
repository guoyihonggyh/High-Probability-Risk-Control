"""Build checkpoint policy and representation tables on the reserved prompts."""
import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import numpy as np

POLICY_BATCH = 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def policy_batches(rows, batch_size=POLICY_BATCH):
    ordered = sorted(rows, key=lambda row: (len(row['tokens']), row['prompt_id']))
    require(len({row['prompt_id'] for row in ordered}) == len(ordered), 'Duplicate policy prompt IDs')
    require(len(ordered) % batch_size == 0, 'Canonical policy pool requires full fixed-size batches')
    return [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]


def feature_batches(rows, bucket, action=None):
    """Deterministic B4 bucket groups with unique prompt_id % 4 slots."""
    queues = defaultdict(lambda: [deque() for _ in range(4)])
    for row in sorted(rows, key=lambda row: row['prompt_id']):
        if action is not None and action >= row['option_count']:
            continue
        width = bucket(len(row['tokens']) + (action is not None))
        queues[width][row['prompt_id'] % 4].append(row)
    groups = []
    for width in sorted(queues):
        slot_queues = queues[width]
        while any(slot_queues):
            groups.append([queue.popleft() for queue in slot_queues if queue])
    return groups


def normalize_log_probs(logits, option_counts, temperature=.8):
    import numpy as np
    logits = np.asarray(logits)
    counts = np.asarray(option_counts)
    require(logits.ndim == 2 and logits.shape[1] == 4 and counts.shape == logits.shape[:1], 'Bad probability shapes')
    require(np.isfinite(logits).all() and np.isin(counts, (2, 3, 4)).all(), 'Invalid logits or option counts')
    require(temperature == .8, 'Protocol requires temperature .8')
    out = np.full(logits.shape, -np.inf, dtype=np.float64)
    for i, count in enumerate(counts.tolist()):
        z = logits[i, :count].astype(np.float64) / temperature
        z -= z.max()
        out[i, :count] = z - np.log(np.exp(z).sum())
        probabilities = np.exp(out[i, :count])
        require(np.isfinite(out[i, :count]).all() and (probabilities > 0).all(), 'Categorical probability underflow')
        require(abs(float(probabilities.sum()) - 1.) < 1e-12, 'Categorical probabilities do not sum to one')
    return out


def canonical_forward(model, group, categorical, pad_id, torch, action=None):
    slots = [row['prompt_id'] % 4 for row in group]
    appended = None if action is None else [categorical.LETTER_TOKEN_IDS[action]] * len(group)
    ids, mask = categorical.canonical_layout([row['tokens'] for row in group], slots, pad_id, appended)
    ids = torch.tensor(ids, dtype=torch.long, device='cuda')
    mask = torch.tensor(mask, dtype=torch.long, device='cuda')
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        hidden = model.base_model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                  use_cache=False, return_dict=True).last_hidden_state[:, -1, :]
        # Match the original canonical path: full output head, then select ABCD.
        four = model.get_output_embeddings()(hidden).index_select(-1, torch.tensor(
            categorical.LETTER_TOKEN_IDS, dtype=torch.long, device='cuda'))
        require(torch.isfinite(hidden).all().item() and torch.isfinite(four).all().item(), 'Nonfinite canonical base forward')
        selected = hidden[slots]
        # Per-row norm matches frozen_features; matrix-shaped norms could change rounding.
        vectors = torch.stack([row / torch.linalg.vector_norm(row) for row in selected])
    return four[slots].float().cpu().numpy(), vectors.float().cpu().numpy()


def extract(rows, model, pad_id):
    import torch
    import layout
    from model import option_logits, underlying

    pos = {row['prompt_id']: i for i, row in enumerate(rows)}
    ids = np.array([r['prompt_id'] for r in rows], dtype=np.int64)
    counts = np.array([r['option_count'] for r in rows], dtype=np.int64)
    letters = torch.arange(32, 36, device='cuda')
    logits = np.empty((len(rows), 4), dtype=np.float32)
    model.eval()
    for batch in policy_batches(rows):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            batch_logits = option_logits(model, batch, pad_id, letters)
        logits[[pos[r['prompt_id']] for r in batch]] = batch_logits.cpu().numpy()
    log_probs = normalize_log_probs(logits, counts)
    dim = model.config.hidden_size
    if dim != 1536:
        raise ValueError('Unexpected base-model representation size')
    data = dict(prompt_ids=ids, option_counts=counts, gate_logits=np.empty_like(logits),
                prompt_embeddings=np.empty((len(rows), dim), dtype=np.float32),
                answer_embeddings=np.zeros((len(rows), 4, dim), dtype=np.float32))
    for action in (None, 0, 1, 2, 3):
        for batch in feature_batches(rows, layout.length_bucket, action):
            slots = [pos[r['prompt_id']] for r in batch]
            four, vectors = canonical_forward(underlying(model), batch, layout, pad_id, torch, action)
            if action is None:
                data['prompt_embeddings'][slots] = vectors
                data['gate_logits'][slots] = four
            else:
                data['answer_embeddings'][slots, action] = vectors
    return data, log_probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoints', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--step', type=int, choices=range(0, 691, 69),
                        help='Process one checkpoint. The default processes all eleven.')
    parser.add_argument('--model', help='Optional local snapshot of the pinned base.')
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from gate import fit
    from train import load_model_inputs, tokenize
    from model import configure_runtime

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA device is required')
    configure_runtime(2026100510)
    tokenizer, base = load_model_inputs(args.model)
    model = PeftModel.from_pretrained(base, args.checkpoints / 'step00000').to('cuda').eval()
    rows = [tokenize(json.loads(line), tokenizer)
            for line in (args.data / 'conformal_questions.jsonl').read_text().splitlines()]
    roles = json.loads((args.data / 'roles.json').read_text())
    labels = json.loads((args.data / 'gate_train_labels.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for step in (range(0, 691, 69) if args.step is None else [args.step]):
        path = args.output / f'step{step:05d}.npz'
        if path.exists():
            raise FileExistsError(path)
        if step:
            name = f'checkpoint_{step}'
            model.load_adapter(args.checkpoints / f'step{step:05d}', adapter_name=name)
            model.set_adapter(name)
        data, log_probs = extract(rows, model, tokenizer.pad_token_id)
        scores, betas = fit(rows, data, log_probs, roles, labels)
        with path.with_suffix('.tmp').open('xb') as handle:
            np.savez_compressed(handle, ids=data['prompt_ids'], counts=data['option_counts'],
                                log_probs=log_probs, scores=scores, betas=betas)
        path.with_suffix('.tmp').replace(path)
        if step:
            model.set_adapter('default')
            model.delete_adapter(name)
        print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
