# High Probability Risk Control for Online Policy Learning

Research code for the NeurIPS 2026 paper by Yihong Guo, Drew Prinster, Suchi Saria and Anqi Liu. Given data collected under a sequence of policies, the method estimates the risk of each proposed deployment policy and selects one that satisfies a risk threshold. [Paper](https://arxiv.org/abs/2611.13163) · [Project page and poster](https://guoyihonggyh.github.io/High-Probability-Risk-Control/)

## Quick start

Python 3.10 or newer is required for the core library. The example uses NumPy on CPU, runs in seconds and needs no model weights, datasets or credentials.

```bash
git clone https://github.com/guoyihonggyh/High-Probability-Risk-Control.git
cd High-Probability-Risk-Control
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/select_policy.py
```

The example builds a likelihood matrix for each of two candidates, computes a Sinkhorn row and compares it with the exact frozen-policy marginal. It then estimates both risks and chooses the first candidate whose bootstrap upper bound is at most 0.6. The example prints estimated risks of 0.282 and 0.881 and selects candidate 0.

## Experiments

| Experiment | Data collection and risk | Guide |
| --- | --- | --- |
| Breast cancer diagnosis | An online contextual bandit updates the diagnosis policy; risk is the false negative rate among malignant cases. The Wisconsin dataset comes with scikit-learn. | [Bandit setup and commands](bandits/README.md) |
| Stock investment | An online contextual bandit chooses a trading action; risk is the probability of choosing the worst action. The guide covers the market-data input and its preparation. | [Stock data and runs](bandits/README.md) |
| SafetyBench | An offline-trained sequence of checkpoints supplies answer policies. Calibration selects when to answer, controlling the error rate among answered questions. Training, checkpoint scoring and calibration are separate stages. | [SafetyBench pipeline](safetybench/README.md) |
| Factual medical question answering | A confidence threshold filters claims from cached MedLFQA answers. Mean per-answer false discovery proportion is the risk; claim recall measures utility. Each holdout uses a fixed distribution. | [Medical QA replication](medical_qa/README.md) |
| Approximation and bootstrap diagnostics | Small-bag exact weights, variance matching, linearization remainder, covariance stability and score consistency. Frozen policy probabilities are included for the two fixed-population simulations. | [Diagnostics and output definitions](diagnostics/README.md) |

Each guide gives its dependencies, data preparation, run commands and output definitions. The bandit and question-answering guides also cover aggregation or plotting. Use the data-specific guide when reproducing a result. A shortened run exercises the pipeline, while the paper settings average across many seeds or histories.

A two-round breast cancer run exercises online model training and calibration on the bundled dataset.

```bash
python -m pip install -e '.[bandits]'
python bandits/run.py breast --method rcl-hp --seed 0 --rounds 2 --output outputs/breast
```

This produces one CSV row per collection round and a final summary for seed 0. The bandit guide lists the collection schedule used by the released drivers and the corresponding manuscript descriptions. The stock study can read existing aligned price-derived matrices or build them from daily ETF prices. Reproducing the LLM training trajectory requires a BF16-capable NVIDIA GPU. Medical QA and the bootstrap diagnostics can run entirely on CPU.

## Weights, bounds and policy selection

A likelihood matrix has one row per policy and one column per observation. Entry `J[r, i]` is the probability that policy `r` assigns to the observed action at context `i`. A candidate deployment policy supplies the last row. When the design includes a hypothetical test point, it occupies an additional column with its specified loss.

- **Adaptive exact permutation.** The policy can change with the counterfactual prefix. The exact routines accept a callback that evaluates the next observation under that prefix. Subset dynamic programming applies when the policy depends on the observed subset irrespective of its order.
- **Frozen exact permutation.** Holding the observed policy sequence fixed yields a matrix permanent marginal. Enumeration and subset or grouped dynamic programming provide exact references for tractable instances.
- **Sinkhorn approximation.** Log-domain matrix scaling balances the frozen likelihood matrix to prescribed row and column masses. The candidate row supplies the approximate weights. The solver reports residuals, convergence and the effect of the numerical floor.
- **RCL-E and RCL-HP.** RCL-E uses a point risk estimate for selection in the monotone setting. RCL-HP adds a Gaussian multiplier margin based on the maximum over the candidate family. The same random multipliers are shared across candidates. The simultaneous guarantee is asymptotic under the paper's assumptions at a given deployment round.

The core API lives in [permutation_weight.py](permutation_weight.py) and [bootstrap_utils.py](bootstrap_utils.py). `sinkhorn_log_domain` returns the balanced matrix and target row. For a unit target-row mass the row sums to one up to the reported tolerance. `gaussian_multiplier_max_ucb_single` accepts normalized weights with shape `(candidates, observations)` and a common loss vector. The multi-risk function accepts `(candidates, risks, observations)` and a loss matrix. In these functions `alpha` names the bootstrap **failure probability** (the paper's δ). The deployment risk threshold (the paper's α) is applied separately. The experiment guides specify their losses, candidate augmentation, tie rules and fallbacks.

## Verification

```bash
python -m pip install -e '.[diagnostics,test]'
python -m pytest -q tests
python -m diagnostics.exact --n-values 4 5 --out-dir outputs/exact
python -m diagnostics.bootstrap variance --histories 8 --max-t 200 --output outputs/variance
```

The tests check exact marginals against enumeration, grouped likelihoods, strict suffix weighting, Sinkhorn residuals, risk perturbations and shared-multiplier bootstrap calculations. Experiment outputs are written to the paths specified in the commands.

### Checks against reference runs

- **Bandits.** For seed 0, the breast and stock RCL-HP trajectories matched the server implementations on selected policy, held-out risk and reward at all 20 and 19 rounds, respectively. The breast O-CRC guide gives the flag for historical provisional-action indexing. Some older breast cancer plots lack a complete mapping from plotted values to individual seed runs.
- **Medical QA.** Using the versions in its guide, the full 1,000-holdout run reproduced all 80,000 combinations of split, target and method, including the selected thresholds, held-out risks, recalls and satisfaction indicators.
- **SafetyBench.** The public questions reproduced the four conformal role assignments. With the eleven original checkpoint tables, the replay reproduced all 198 controller selections checked across three histories and all eleven LTT selections checked in a separate history. Checkpoint training and GPU feature extraction were verified against the source implementation. These replay checks start from cached model outputs.
- **Bootstrap diagnostics.** Both fixed-population simulations were run for all 3,000 histories. The variance ratios, remainder, relative covariance errors and score discrepancies matched the reference summaries at all 25 checkpoints in each design.

## Citation

```bibtex
@inproceedings{guo2026highprobability,
  title = {High Probability Risk Control for Online Policy Learning},
  author = {Guo, Yihong and Prinster, Drew and Saria, Suchi and Liu, Anqi},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2611.13163}
}
```
