"""Train the fixed five-epoch LoRA trajectory and save each half-epoch adapter."""
import argparse
import json
from pathlib import Path

from augmentation import skip_reasons, permutation
from prepare import MODEL_REVISION, SYSTEM_PROMPT

MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
SEED = 2026100602


def tokenize(row, tokenizer):
    question = row['stem'].strip() + '\n\n' + '\n'.join(
        f'{"ABCD"[index]}. {option}' for index, option in enumerate(row['options']))
    tokens = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': question}],
        tokenize=True, add_generation_prompt=True)
    if not 0 < len(tokens) <= 2047:
        raise ValueError('The full question exceeds the model input budget')
    return dict(row, tokens=tokens, prompt_token_count=len(tokens))


def load_model_inputs(model_path=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    source = model_path or MODEL_ID
    parameters = dict(local_files_only=True) if model_path else dict(revision=MODEL_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(source, **parameters)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if [tokenizer.encode(c, add_special_tokens=False) for c in 'ABCD'] != [[32], [33], [34], [35]]:
        raise ValueError('The model tokenizer must use the pinned answer-letter IDs')
    model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32,
                                                 attn_implementation='sdpa', **parameters)
    model.config.use_cache = False
    return tokenizer, model


def epoch_view(rows, tokenizer, epoch):
    result = []
    for row in rows:
        identity = list(range(len(row['options'])))
        order = identity if skip_reasons(row) else permutation(row['prompt_id'], epoch, len(identity))
        augmented = dict(row, options=[row['options'][i] for i in order],
                         gold_index=order.index(row['gold_index']))
        result.append(tokenize(augmented, tokenizer))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', help='Optional local snapshot of the pinned Qwen base.')
    args = parser.parse_args()
    import torch
    from peft import LoraConfig, get_peft_model
    from model import (batch_schedule, configure_runtime, evaluate, learning_rate_at, option_logits)
    from objective import valid_k_losses

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA device is required')
    configure_runtime(SEED)
    tokenizer, base = load_model_inputs(args.model)
    model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=64, lora_alpha=128,
                           target_modules='all-linear', lora_dropout=.05, bias='none')).to('cuda')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    train = list(map(json.loads, (args.data / 'train.jsonl').read_text().splitlines()))
    validation = [tokenize(json.loads(line), tokenizer)
                  for line in (args.data / 'eval.jsonl').read_text().splitlines()]
    if len(train) != 4409 or len(validation) != 1000:
        raise ValueError('The paper training run requires 4409 train and 1000 eval examples')
    args.output.mkdir(parents=True, exist_ok=False)
    letters = torch.arange(32, 36, device='cuda')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=.01)
    schedule = batch_schedule(len(train), 5, 32, SEED + 1)

    def save(step):
        path = args.output / f'step{step:05d}'
        model.save_pretrained(path)
        metrics, _ = evaluate(model, validation, dict(eval_microbatch=16, bf16=True, temperature=.8),
                              tokenizer.pad_token_id, letters)
        (path / 'validation.json').write_text(json.dumps(metrics, indent=2))
        print(step, metrics['expected_accuracy_t08'], flush=True)

    save(0)
    for step, indices in enumerate(schedule, 1):
        if (step - 1) % 138 == 0:
            view = epoch_view(train, tokenizer, (step - 1) // 138)
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = learning_rate_at(step, len(schedule), 2e-5, .06)
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(indices), 8):
            batch = [view[i] for i in indices[offset:offset + 8]]
            counts = torch.tensor([row['option_count'] for row in batch], device='cuda')
            gold = torch.tensor([row['gold_index'] for row in batch], device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = option_logits(model, batch, tokenizer.pad_token_id, letters)
            _, _, loss = valid_k_losses(logits, counts, gold, .8, .02)
            (loss.sum() / len(indices)).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 69 == 0:
            save(step)


if __name__ == '__main__':
    main()
