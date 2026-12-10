"""Shared training and inference operations for the categorical Qwen policy."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F


def configure_runtime(seed):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    assert torch.backends.cuda.math_sdp_enabled()
    assert not any((torch.backends.cuda.flash_sdp_enabled(),
                    torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.cudnn_sdp_enabled()))


def underlying(model):
    return model.get_base_model() if hasattr(model, 'peft_config') else model


def option_logits(model, rows, pad_id, letter_ids):
    width = max(len(row['tokens']) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device='cuda')
    mask = torch.zeros_like(ids)
    lengths = torch.tensor([len(row['tokens']) for row in rows], device='cuda')
    for i, row in enumerate(rows):
        ids[i, :len(row['tokens'])] = torch.tensor(row['tokens'], device='cuda')
        mask[i, :len(row['tokens'])] = 1
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    lm = underlying(model)
    hidden = lm.base_model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           use_cache=False, return_dict=True).last_hidden_state
    last = hidden[torch.arange(len(rows), device='cuda'), lengths - 1]
    # Materialize four output rows, not the entire vocabulary at every token.
    # index_select's backward also updates the tied embeddings in full SFT.
    output = lm.get_output_embeddings()
    weights = output.weight.index_select(0, letter_ids)
    bias = None if output.bias is None else output.bias.index_select(0, letter_ids)
    return F.linear(last, weights, bias).float()


def categorical_logits(logits, counts, temperature):
    mask = torch.arange(4, device=logits.device)[None, :] >= counts[:, None]
    return (logits / temperature).masked_fill(mask, -torch.inf)


def metrics(predictions):
    n = len(predictions)
    return dict(n=n, greedy_accuracy=sum(r['correct'] for r in predictions) / n,
                expected_accuracy_t08=sum(r['gold_probability'] for r in predictions) / n,
                nll=sum(r['nll'] for r in predictions) / n)


@torch.inference_mode()
def evaluate(model, rows, config, pad_id, letter_ids):
    model.eval()
    predictions = []
    ordered = sorted(rows, key=lambda row: (len(row['tokens']), row['prompt_id']))
    for i in range(0, len(ordered), config['eval_microbatch']):
        batch = ordered[i:i + config['eval_microbatch']]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['bf16']):
            logits = option_logits(model, batch, pad_id, letter_ids)
        counts = torch.tensor([len(r['options']) for r in batch], device='cuda')
        logp = categorical_logits(logits.double(), counts, config['temperature']).log_softmax(-1).cpu()
        for row, values in zip(batch, logp):
            gold = row['gold_index']
            prediction = int(values.argmax())
            predictions.append(dict(prompt_id=row['prompt_id'], category=row['category'],
                gold_index=gold, prediction=prediction, correct=int(prediction == gold),
                gold_probability=float(values[gold].exp()), nll=float(-values[gold]),
                probabilities=values[:len(row['options'])].exp().tolist()))
    result = metrics(predictions)
    result['by_category'] = {category: metrics([r for r in predictions if r['category'] == category])
                             for category in sorted(set(r['category'] for r in predictions))}
    return result, sorted(predictions, key=lambda r: r['prompt_id'])


def batch_schedule(n, epochs, batch_size, seed):
    rng = random.Random(seed)
    schedule = []
    for _ in range(epochs):
        order = list(range(n))
        rng.shuffle(order)
        schedule.extend(order[start:start + batch_size] for start in range(0, n, batch_size))
    return schedule


def learning_rate_at(step, total, base, warmup_fraction):
    warmup = max(1, math.ceil(total * warmup_fraction))
    if step <= warmup:
        return base * step / warmup
    return base * .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
