"""Plot checkpoint-level selective risk, satisfaction and cumulative reward."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoints', type=Path, help='Also plot validation accuracy from the saved training trajectory.')
    parser.add_argument('--role', choices=('cal_stream', 'audit'), default='cal_stream')
    parser.add_argument('--methods', nargs='+', default=['O-CRC', 'RollingRC', 'CPC', 'RCL-E', 'RCL-HP'])
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = defaultdict(list)
    with args.results.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['role'] == args.role:
                data[row['method'], int(row['checkpoint'])].append(row)
    if not all((method, cp) in data for method in args.methods for cp in range(11)):
        raise ValueError('At least one requested checkpoint, method or population is absent')
    args.output.mkdir(parents=True, exist_ok=True)
    settings = [('risk', 'Conditional error rate'), ('satisfaction', 'Risk satisfaction rate'),
                ('reward', 'Cumulative expected correct answers'), ('refusal', 'Refusal rate')]
    x = np.arange(11)
    for key, label in settings:
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        for method in args.methods:
            values, halfwidths = [], []
            for cp in x:
                rows = data[method, cp]
                a = np.array([float(r['answer']) for r in rows])
                e = np.array([float(r['joint_error']) for r in rows])
                if key == 'risk':
                    center = e.mean() / a.mean() if a.mean() > 0 else np.nan
                    influence = (e - center * a) / a.mean() if a.mean() else np.full(len(a), np.nan)
                else:
                    if key == 'refusal':
                        observations = 1.0 - a
                    elif key == 'satisfaction':
                        observations = [int(r['satisfied']) for r in rows]
                    else:
                        observations = [float(r['cumulative_correct']) for r in rows]
                    center = np.mean(observations)
                    influence = observations
                values.append(center)
                halfwidths.append(1.96 * np.std(influence, ddof=1) / np.sqrt(len(rows))
                                  if len(rows) > 1 else 0.)
            if key == 'satisfaction':
                ax.plot(x, values, marker='o', markersize=3, label=method)
            else:
                ax.errorbar(x, values, yerr=halfwidths, marker='o', markersize=3, label=method)
        if key in ('satisfaction', 'risk'):
            ax.axhline(.8 if key == 'satisfaction' else .1, color='gray', linestyle='--', linewidth=1)
        ax.set(xlabel='Checkpoint', ylabel=label, xticks=x)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.output / f'{key}.pdf')
        plt.close(fig)
    if args.checkpoints:
        acc = [json.loads((args.checkpoints / f'step{69 * cp:05d}' / 'validation.json').read_text())
               ['expected_accuracy_t08'] for cp in x]
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.plot(x, acc, marker='s', label='Validation, T = 0.8')
        ax.set(xlabel='Checkpoint', ylabel='Expected option accuracy', xticks=x)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output / 'training.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
