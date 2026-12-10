# Sequential contextual bandits

These experiments learn a policy from logged actions and calibrate a policy parameter after each batch. The breast cancer task trades diagnostic accuracy against false-negative risk. The stock task trades next-day ETF return against the probability of selecting the ETF with the largest downside. Each run produces a trajectory for one method and one random seed.

## Run a first experiment

From the repository root, install PyTorch, NumPy, pandas, scikit-learn, and Matplotlib in your Python environment. Install `yfinance` if you want to download ETF prices. The breast cancer data ships with scikit-learn. The drivers use CUDA when available and otherwise run on CPU. To select CPU explicitly, set `CUDA_VISIBLE_DEVICES=""` before launching.

```bash
python -m pip install -e '.[bandits]'
python bandits/run.py breast --method rcl-hp --seed 0 --rounds 2 --output results/breast/rcl-hp
python bandits/stock/data.py --output data/stock
python bandits/run.py stock --method rcl-hp --seed 0 --data-dir data/stock --output results/stock/rcl-hp
```

Omit `--rounds` to run the full protocol. Choose a separate output directory per method. Reusing a directory for a different method with the same seed overwrites that seed's files. Use `--delta` to change the bootstrap failure probability, which defaults to 0.1.

## Tasks and methods

| Setting | Breast cancer diagnosis | Stock investment |
| --- | --- | --- |
| Data | Wisconsin Diagnostic Breast Cancer, 569 patients and 30 features | Six ETFs and 48 features over a reference panel of 2,704 trading dates |
| Split | Stratified random split, 398 training and 171 held out | Random split, 1,892 training and 812 held out on the reference panel |
| Actions | Predict benign or malignant | Select SPY, QQQ, IWM, TLT, GLD, or EEM |
| Risk target | False-negative rate below 0.04 among malignant cases | Largest-downside event probability below 0.10 |
| Collection | 20 patients per round for 20 rounds, last batch 18 | 100 dates per round for 19 rounds, last batch 92 |
| Policy update | IPS objective, hidden width 64, 40 epochs per update | Shared context encoder and action-specific reward/risk predictions, up to 10 epochs, early stopping patience 5 |
| Calibration | 162 class-1 logit biases from 0 to 10 | Reward minus lambda times predicted risk. RCL-HP/unweighted use 20 values from 0 to 40. RCL-E/O-CRC/CPC use 99 values from 0 to 40 |

The paper describes an offline warm-up and subsequent batch sizes of 50 and 20 for breast, and 300 and 50 for stock. The recovered executable protocols above start with an empty buffer and collect 20 and 100 respectively in round 1 and subsequent rounds. The first deployment uses the initial policy with parameter zero. Model fitting and calibration begin in round 2.

Both tasks standardize context features over the full context panel before the fixed split (split seed 42). Sampling order and model initialization vary by experiment seed. The initial policy collects a batch before the first update. The drivers fit the policy on alternating positions of the growing buffer and reserve the other positions for calibration. Each calibration augments the history with one provisional observation. The held-out labels are used for reporting. The final breast cancer summary uses the bias deployed in the last round.

| `--method` | Controller |
| --- | --- |
| `rcl-e` | Select the first candidate whose Sinkhorn-weighted point estimate is strictly below the target. |
| `rcl-hp` | Select the first candidate whose point estimate plus the shared Gaussian multiplier correction is strictly below the target. Each calibration uses 300 draws. |
| `cpc` | Select the first candidate for which all subsequent grid values also satisfy the point-risk criterion. This is the experiment's CPC-style implementation with frozen policy weights. |
| `ocrc` | Use self-normalized target-to-logging propensity ratios and select the first feasible candidate. |
| `rolling` | Update the parameter after each deployed batch. The breast update uses observed FNR, gain 3, and range [0, 10]. The stock update uses the batch SNIPS risk, gain 5, and range [0, 8]. |
| `unweighted` | Weight the augmented calibration observations equally and select the first feasible candidate. |
| `suffix-2`, `suffix-3` | Breast ablations. Keep the last two or three chronological likelihood factors with the target last. All observed and provisional sample columns remain eligible. Point calibration uses the resulting frozen-suffix weights. |

Grid searches use the largest candidate when none qualifies. For breast FNR, the calibration weights are restricted to positives and renormalized. The RCL-HP bootstrap uses the initial provisional loss vector across candidates, as in the source experiment. The point rules use the candidate's provisional action. The public O-CRC uses that same action when computing propensities. An earlier standalone O-CRC driver overwrote it with an indicator of prediction correctness. Pass `--legacy-ocrc` to reproduce the early driver’s provisional-action encoding and ratio normalization. It affects both the propensity column and provisional loss for the O-CRC estimator. Use a separate output directory for this comparison.

```bash
python bandits/run.py breast --method ocrc --legacy-ocrc --seed 0 --output results/breast/ocrc-legacy
```

## Stock data

The default preparation window is 2015-01-01 through 2025-12-31 (exclusive). The builder obtains adjusted daily close and volume and computes six ticker-specific blocks of eight features. These include 5-, 20-, and 60-day returns, 20- and 60-day volatility, 20- and 60-day price-to-moving-average ratios, and a 20-day volume z-score. Each action's reward is its next-day return. The risk matrix assigns 1 to the first ETF attaining the largest positive downside and 0 to the others. Dates with no downside have an all-zero risk vector. The experiment multiplies returns by 1,000 when training and reporting reward. This is a randomly split contextual bandit study, so its reported return is an average action reward.

To use a local licensed price extract, supply six files named `SPY.csv`, `QQQ.csv`, `IWM.csv`, `TLT.csv`, `GLD.csv`, and `EEM.csv` with columns `Date`, `Close` (adjusted), and `Volume`. When a price file contains an `Adj Close` column, the builder uses it in preference to `Close`. Both input modes produce the same three-file schema. If Yahoo is unavailable or throttles requests, the local files let you run the full data preparation and experiment offline.

```bash
python bandits/stock/data.py --prices-dir data/prices --output data/stock
```

| Input to the experiment | Expected columns |
| --- | --- |
| `context.csv` | `Date`, then 48 numeric columns in ticker order and feature order defined in `stock/data.py` |
| `reward_matrix.csv` | `Date,SPY,QQQ,IWM,TLT,GLD,EEM`, with unscaled next-day returns |
| `risk_matrix.csv` | Same columns and date order, with binary largest-downside labels |

The reference feature panel spans 2015-03-31 through 2025-12-29 after warm-up and next-day alignment. A fresh download reproduced all 2,704 trading dates and every binary risk label. Adjusted-price revisions changed context features and unscaled returns by at most 0.00000175 and 0.00000167, respectively, in that comparison. Future vendor revisions can change exact results. For byte-level checks, the original CSV SHA-256 hashes were `cb49d4de36876678221c5497f3e94ecd054e3750d25cbd7de5819c9ed6c654fc` (context), `91df07ecd4f9f8ebd887a4de34d32bbf0a57005b2555060ed37033dcd4c4c7da` (reward), and `c8fc4e3dc117a046fb8623e035bd3fc8a8baa4ff5354e88065c378fc731419ee` (risk).

## Aggregate and plot

Each seed produces `seed_NNNN_all_rounds.csv` and `seed_NNNN_final.csv`. The stock driver also writes the final PyTorch state dictionary and held-out prediction arrays. The split seed stays fixed across experiment seeds, so across-seed variation measures policy training, logging, and calibration randomness conditional on the split.

```bash
for method in rcl-e rcl-hp cpc ocrc rolling unweighted; do
    for seed in 0 1 2; do
        python bandits/run.py stock --data-dir data/stock --method "$method" --seed "$seed" --output "results/stock/$method"
    done
    python bandits/summarize.py stock --input "results/stock/$method" --output "results/stock/$method.csv"
done

python bandits/plot.py --series RCL-E results/stock/rcl-e.csv --series RCL-HP results/stock/rcl-hp.csv \
    --risk-target 0.1 --from-round 8 --output results/stock/comparison.pdf
```

`summarize.py` averages within each original collection round over complete, equal-length seed trajectories. It reports sample SD, pointwise normal 95% intervals for the mean, and the fraction of seeds with risk at or below the target. For a single seed the SD and intervals are undefined. Stock summaries use action-averaged held-out reward and risk. Breast defaults to action-sampled FNR and accuracy. Pass `--breast-metric expected` for action-averaged FNR and accuracy. The stock risk comparison in the paper uses seeds 0 through 499, grid cap 40, and rounds 8 through 19. RCL-E uses the reconstructed first-feasible Sinkhorn rule. The plotting command computes curves from supplied trajectories. Historical breast figure panels drew on multiple runs and metric conventions, and the full seed provenance for all panels is unavailable.

For a paired breast estimator comparison, run `rcl-e` across seeds and compare its selected point estimate and the SNIPS estimate computed on that same history, candidate, and provisional draw.

```bash
python bandits/breast/estimator_errors.py --input results/breast/rcl-e --reference expected --output results/breast/estimator-errors.csv
```

The output reports across-seed variance of each estimate, mean signed error, and mean absolute error against the same held-out FNR. Choose `--reference sampled` to include action-sampling variation in that reference. Calibration starts at round 2. Historical Figure 3b used absolute error with differing sampled reference sets across methods. The shared-reference analysis and the chronological suffix ablations are intended for fresh comparisons and can differ from those historical plots.

## Stock confidence-level sensitivity

The stock driver can compare RCL-HP with concentration bounds and Learn-then-Test (LTT) on the same 20-candidate grid from 0 to 40. At each deployment each rule recomputes its candidate-specific Sinkhorn weights from its own logged history. Run these commands from the repository root with the prepared ETF matrices in `data/stock`.

```bash
for delta in 0.1 0.2 0.3 0.4; do
  for method in rcl-hp ucb-hoeffding ucb-bernstein ltt; do
    for seed in 0 1 2; do
      python bandits/run.py stock --method "$method" --delta "$delta" --seed "$seed" \
        --data-dir data/stock --output "results/sensitivity/$method/$delta"
    done
    python bandits/summarize.py stock --input "results/sensitivity/$method/$delta" \
      --output "results/sensitivity/$method/$delta/summary.csv"
  done
done
```

Use more seeds for reporting. Each summary gives the fraction of deployments meeting the held-out target. For bound-based methods, `bound_coverage` gives the fraction whose selected upper bound covers held-out action-averaged risk, and `bound_seeds` counts available bounds. The initial round precedes calibration and has no upper bound.

| Method | Selection statistic |
| --- | --- |
| `ucb-hoeffding` | Appendix G's weighted mean plus `sqrt(log(K/delta) * sum(w_i^2) / 2)`, with normalized weights and K candidates. Accepts bounds at or below the risk target. |
| `ucb-bernstein` | The stock source's empirical Bernstein variant. With `v = sum(w_i^2 * (loss_i - risk_hat)^2)` and `b = max(w_i) * max(loss_i)`, its margin is `sqrt(2 * v * log(K/delta)) + 3 * b * log(K/delta)`. Accepts bounds strictly below the target. |
| `ltt` | The stock source's weighted one-sided CLT test with fixed-sequence testing by default. The saved estimate is the selected candidate's weighted point estimate. |

Use `--ltt-test hb` to evaluate the Hoeffding–Bentkus p-value with effective sample size, or `--ltt-test hb-original` to use the observation count with the same weighted risk. Use `--ltt-correction bonferroni` for a cutoff of `delta/K`. Fixed-sequence testing starts with the largest policy parameter and stops at the first failed test. Each rule selects the smallest acceptable parameter and falls back to 40 if none pass. The weighted LTT variants are empirical comparisons under feedback shift. These commands generate new sensitivity trajectories. The exact source rule and seed histories used for every historical appendix curve could not be verified.
