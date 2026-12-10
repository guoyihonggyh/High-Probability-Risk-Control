# SafetyBench selective answering

This experiment measures how often a selective multiple-choice policy controls its conditional error as an offline model improves. A fixed five-epoch LoRA trajectory provides eleven policies. At each checkpoint, a learned confidence gate scores a sampled option and a controller selects a threshold for answering. Independent calibration histories share the same model trajectory.

## Installation

Run the commands in this directory with Python 3.11 and a BF16-capable NVIDIA GPU for training and table extraction. The experiment used PyTorch 2.7.1 with CUDA 12.8, Transformers 4.51.3, PEFT 0.15.2, Accelerate 1.6.0 and NumPy 1.26.4. The model code enables math-only SDPA and disables TF32. CUDA build selection must match the machine. Data preparation uses the standard library. With existing tables, the replay requires NumPy and the optional LTT baseline requires SciPy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## From public questions to results

The preparation command downloads the two English source files from the authors' pinned GitHub revision and checks their SHA-256 digests. If the raw download fails, the command retries through the corresponding immutable Git blob in GitHub's API. For offline preparation, pass `--raw DIRECTORY` containing `test_en.json` and `test_answers_en.json`. Training and inference fetch the pinned model from Hugging Face on first use. Both accept `--model DIRECTORY` for a local copy of that revision. Keep all outputs outside the source tree. Use a fresh destination for a new experiment.

```bash
RUN="$HOME/rcl-runs/safetybench"
python prepare.py --output "$RUN/data"
python train.py --data "$RUN/data" --output "$RUN/checkpoints"
python inference.py --data "$RUN/data" --checkpoints "$RUN/checkpoints" --output "$RUN/tables"
OPENBLAS_NUM_THREADS=1 python replay.py --data "$RUN/data" --tables "$RUN/tables" \
    --output "$RUN/results.csv" --warmup 512 --repeats 200 --bootstrap 2000 --ltt --audit
python plot.py --results "$RUN/results.csv" --checkpoints "$RUN/checkpoints" --output "$RUN/figures"
```

For a short check on existing tables, use `--repeats 1`. The published warmup sensitivity comparisons use 512, 1,024 and 4,096 initial observations. Run the replay once per warmup, with a different output CSV. The same seeds couple the prompt and action draws across warmup sizes. Each completed checkpoint table can be rebuilt separately with `inference.py --step 0`, `--step 69`, through `--step 690`. To plot a subset of controllers, use, for example, `plot.py --results FILE --output DIR --methods RCL-HP LTT`.

## Data and model

The authors' public English test split and answer key are repurposed into internal research splits. Deduplication and ambiguity filtering leave 11,409 of 11,435 records. Category-stratified partitioning keeps near duplicates together. The base model has 4,409 training examples and 1,000 validation examples. The separate 6,000-question conformal pool provides 2,000 gate-training, 512 gate-development, 2,464 calibration-stream and 1,024 held-out audit questions. Model training reads only the training and validation files. The scores and thresholds in the paper concern these internal populations. [SafetyBench data revision](https://github.com/thu-coai/SafetyBench/tree/960833692a1ec82b191ff3e902daca7993c35cc1/opensource_data)

The base is Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Training minimizes valid-option cross-entropy at temperature 0.8 with label smoothing 0.02. Order-independent training examples receive seeded option permutations with remapped gold labels. LoRA uses rank 64, scale parameter 128 and dropout 0.05 on all linear projections. AdamW uses a peak learning rate of 0.00002, weight decay 0.01, a 6% warmup, cosine decay and gradient norm clipping at 1. The effective batch size is 32 with microbatches of 8. Training retains the final partial batch of each epoch and saves an adapter every 69 optimizer steps, including step zero and step 690. All eleven checkpoints enter replay. [Pinned model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

## Policy probabilities, gate and table format

The logging and target policies draw a single option letter from a temperature-0.8 categorical distribution over each question's two to four valid answers. Policy logits come from BF16 forward passes in length-sorted batches of 16. Each checkpoint's separate FP32 representation pass uses left-padded batches of four, fixed length buckets and deterministic slots. The final normalized hidden state is extracted at the prompt and after each eligible option letter. Two 16-dimensional PCA projections and 15 fixed option/text features feed a standardized logistic correctness head with L2 penalty 0.1. PCA, scaling and the head use only the gate-training role and one sampled action per question. The 39 interior thresholds are quantiles of scores for sampled actions on the gate-development set. The grid also contains the answer-all and refuse-all endpoints.

Each `stepNNNNN.npz` contains ordered question IDs `ids` of shape `(6000,)`, valid option counts `counts`, a `(6000, 4)` matrix of float64 action `log_probs`, the corresponding confidence `scores`, and the 41 ordered thresholds `betas`. Invalid option log probabilities are negative infinity and invalid scores are NaN. These tables can be regenerated from public inputs. After all selections, `--audit` evaluates the same thresholds on the held-out question IDs and their gold labels. With existing tables, no language model is needed for that step.

## Controllers and reported metrics

Each checkpoint has a new unlabeled probe. After selection, its label and 128 further feedback labels enter the next checkpoint's history. All historical actions retain their original logging probabilities. The current gate rescores historical answers. Prompts are drawn uniformly with replacement, and the published comparison uses 200 calibration histories, a conditional error target of 0.10 and a bootstrap failure probability of 0.20.

| Method | Threshold selection |
| --- | --- |
| RCL-E | First nonempty feasible threshold on the frozen-policy Sinkhorn point curve, with a conservative contribution from the current probe. |
| RCL-HP | A joint Gaussian multiplier bootstrap bounds the threshold grid on the same weighted history. The default uses 2,000 draws. |
| O-CRC | Samplewise target-to-logging importance ratios with the point controller and the same probe. |
| CPC | A suffix envelope on the Sinkhorn point curve implements the paper's CPC-style selection rule. |
| RollingRC | Initialized by the unweighted point controller. Later updates use the previous gate and its deployed threshold on all 129 feedback observations. |
| U-CRC | Uniform weights on the point curve. |
| LTT (optional) | Same-history unweighted binomial tests with Bonferroni correction across 40 thresholds. Under policy drift its i.i.d. guarantee does not apply. |

Each CSV row identifies the evaluation role, repeat, checkpoint, optimizer step, method and selected grid index. For each question pool, summing over all valid actions gives the answer probability and joint probability of answering incorrectly. Their ratio is the conditional error rate. The CSV leaves this field empty for all-reject deployments and records `all_reject` separately. The satisfaction indicator counts an empty deployment as free of a conditional-error violation. Cumulative correct counts sum expected correct answers over one full pool of opportunities at each checkpoint. For a plotted checkpoint, pooled risk is total error mass divided by total answer mass across repetitions. Reward/error bars summarize calibration-history variability conditional on the training trajectory. The plotting command writes risk, satisfaction, reward, refusal and, when checkpoint validation files are provided, the temperature-0.8 training progress panel.
