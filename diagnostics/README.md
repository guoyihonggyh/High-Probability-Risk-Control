# Permutation and bootstrap diagnostics

Run these commands from the repository root after installing the diagnostics dependencies.

```bash
python -m pip install -e '.[diagnostics]'
python -m diagnostics.exact --n-values 4 5 --seeds 0 --out-dir outputs/exact
python -m diagnostics.bootstrap variance --output outputs/variance
python -m diagnostics.bootstrap expansion --output outputs/expansion
python -m diagnostics.plot outputs/variance/variance.csv --output outputs/figures
python -m diagnostics.plot outputs/expansion/expansion.csv --output outputs/figures
```

For a CPU smoke run, add `--histories 8 --max-t 200` to either bootstrap command. The full designs use 3,000 independent histories. More histories improve the precision of the reported Monte Carlo summaries. All output paths are chosen by the caller.

## What each experiment measures

| Command | Design | Output |
| --- | --- | --- |
| `exact` | Small malignant-context bags from the Wisconsin Diagnostic Breast Cancer dataset shipped with scikit-learn. At each counterfactual prefix the adaptive calculation refits a permutation-invariant ridge learner. | `summary.csv` gives pairwise weight and risk discrepancies, `weights.csv` the observation-level weights, and `selections.csv` the downstream candidate choices. |
| `variance` | 212 equally likely contexts, three frozen targets and 25 nested checkpoints from 100 through 2,500 logged observations. | `variance_by_candidate.csv` compares the conditional multiplier variance averaged across histories with the empirical sampling variance. `variance.csv` reports the equal-weight mean of the three ratios and its pointwise Monte Carlo interval. |
| `expansion` | 200 equally likely contexts, three frozen targets and 25 checkpoints from 100 through 1,638,400 logged observations. | `expansion.csv` contains the scaled first-order remainder, relative Frobenius discrepancy of the predictable covariance and mean squared score error. The squared errors sum over the three candidates. |

The exact diagnostic separates the adaptive permutation marginal, the exact marginal of the frozen likelihood matrix, its tightly converged Sinkhorn approximation, and a finite-iteration approximation. The first difference measures policy freezing. The second measures entropy relaxation. This diagnostic uses its own ridge policy and small-bag design.

## Fixed-policy designs

The two CSV files in `designs/` specify the frozen policies used by the simulation. Each row is one equally likely context. The columns give the probability of action zero under the initial logger, the reference logger and the three target policies at biases 0, 6 and 12. Action one has the complementary probability. These small tables preserve the original experiment's numerical inputs so the simulation can run from a clone with NumPy. They contain only probabilities.

The policies were evaluated on malignant contexts in the public Wisconsin dataset using a 32-hidden-unit network, configuration B, seed 0. Historical endpoints use snapshots 0 and 19. The candidates use snapshot 20. The 212-context design uses all malignant contexts. The 200-context design retains the original 76 contexts and adds 124 distinct contexts sampled from the remainder. Each experiment estimates risk over its own fixed empirical population.

The logger updates after 100, 200, 400 and subsequent doubling checkpoints. It interpolates between reference and initial log odds using the history's observed mean loss. The simulation samples with replacement, compresses repeated rows and columns by their exact counts, and adds a common hypothetical action-zero observation with loss one for all three targets. The expansion uses an independent prefix-count stream to inspect intermediate checkpoints without changing the logging path. The variance calculation uses the exact conditional covariance of Gaussian multipliers. The bands describe Monte Carlo uncertainty at individual checkpoints.

The empirical appendix panels use these numerical designs. Their archived simulation counts are 3,000 histories for both studies. The manuscript's narrative and captions list other counts in places. Use `--histories` to run a specified alternative count.
