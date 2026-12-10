# Factual medical question answering

Reproduce the four claim-filtering curves in Figure 2 from the public MedLFQA cache. Each record is a generated medical answer with one confidence score and one support label per atomic claim. This experiment uses cached model outputs and runs on CPU.

## Installation and data

Run the commands below from the directory containing this README. Use Python 3.11 or newer for the pinned dependencies below. Python 3.12, NumPy 2.3.5 and SciPy 1.16.3 reproduced the full reference run. A fresh virtual environment is sufficient.

```bash
python -m pip install "numpy==2.3.5" "scipy==1.16.3" matplotlib
python inputs.py --data data/medical_qa
```

The downloader retrieves nine files and verifies each SHA-256 checksum. To use an existing checkout of the pinned upstream revision, pass its `QA_expts/data` directory directly to `run.py`. The original questions come from Jeong et al.'s MedLFQA benchmark. The response and claim annotations come from Cherian, Gibbs and Candès. The cached scores and baseline protocol are distributed with the conformal policy control implementation. [MedLFQA](https://github.com/dmis-lab/OLAPH) · [Claim annotations](https://github.com/jjcherian/conformal-safety) · [Pinned upstream cache](https://github.com/samuelstanton/conformal-policy-control/tree/9c71e7ccc75ad8ab0a9d5ba86914bda51d89c516/QA_expts/data)

## Run

```bash
# Quick run on one complete holdout
python run.py --data data/medical_qa --output results/quick --trials 1

# Manuscript configuration: 1,000 holdouts, 2,000 Gaussian draws per holdout
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python run.py --data data/medical_qa --output results/full --workers 3
python plot.py --summary results/full/summary.csv --output results/figures
```

`trials.csv` records the selected threshold, held-out risk, recall and risk satisfaction for each split, method and target. `summary.csv` averages these results over splits. The plotting command writes the risk, recall and satisfaction panels as separate PDFs. Each run writes both CSV files to the requested output directory.

## Protocol

- Follow the upstream cleaning and duplicate-label repair. The final pool has 4,805 answer records with 81,196 claims. Each split assigns 3,363 records to calibration and 1,442 to evaluation. A question can have multiple records. Splits are disjoint by answer record.
- Calibrate at 20 risk targets from 0.005 to 0.100 in steps of 0.005. Within each split, construct a descending grid by subsampling unique calibration scores, with an explicit reject-all option. The upstream score jitter resolves ties. The original first target for Monotonized CRC uses its initial jitter, while later blocks use the state after 25 shuffles.
- **gCRC** scans thresholds until the first failure of the augmented-mean loss test. **Monotonized CRC** first takes the running maximum of each answer's FDP over the threshold grid. Both augment the calibration set with a worst-case loss of one.
- **LTT** scans thresholds using fixed-sequence Hoeffding–Bentkus tests at a failure probability of 0.2. **RCL-HP** estimates a one-sided joint margin from 2,000 Gaussian draws with the calibration loss covariance, uses the 80th percentile of their maxima, and selects the most permissive feasible candidate. The reject-all candidate has known risk zero.
- The false discovery proportion (FDP) is the unsupported fraction among claims scoring at least the chosen threshold, with zero loss for an empty answer. Recall counts supported claims scoring strictly above the threshold, following the source evaluation. Answers with no supported claims contribute zero recall. Both metrics average over answers. Satisfaction is the fraction of splits whose *held-out mean* FDP is at most the target.

At target risk 0.05, the manuscript run gives the following reference values. Finite Gaussian draws use an eigendecomposition. Changing the linear algebra library can change a draw and occasionally a selected RCL-HP threshold even with the same seed.

| Method | Mean held-out FDP | Mean recall | Satisfied splits |
| --- | ---: | ---: | ---: |
| gCRC | 0.04875 | 0.98498 | 622 / 1,000 |
| Monotonized CRC | 0.03068 | 0.91292 | 1,000 / 1,000 |
| LTT | 0.04353 | 0.97233 | 981 / 1,000 |
| RCL-HP | 0.04687 | 0.98077 | 874 / 1,000 |
