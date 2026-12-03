"""Audit published summaries and reconstruct HAPT person-bootstrap intervals."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / 'public_cohort_summaries' / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        expected, name = line.split('  ', 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    subjects = rows('HAPT_By_Volunteer.csv')
    assert len(subjects) == 9
    counts = np.array([int(row['windows']) for row in subjects])
    assert counts.sum() == 734
    trained = np.array([int(row['pretrained_correct_over_three_seeds']) for row in subjects])
    contrasts = rows('Frozen_and_Last_Block_Contrasts.csv')
    checked = []
    for control, column in [('random', 'random_correct_over_three_seeds'),
                            ('statistics', 'statistics_correct_over_three_seeds')]:
        baseline = np.array([int(row[column]) for row in subjects])
        differences = (trained - baseline) / 3.0
        draws = np.random.default_rng(20261124).integers(9, size=(10000, 9))
        boot = 100 * differences[draws].sum(1) / counts[draws].sum(1)
        observed = 100 * differences.sum() / counts.sum()
        interval = np.quantile(boot, [.025, .975])
        label = 'Pretrained minus frozen random' if control == 'random' else 'Pretrained minus statistics'
        expected = next(row for row in contrasts if row['cohort'] == 'HAPT' and row['contrast'] == label)
        np.testing.assert_allclose([observed, *interval],
                                   [float(expected[k]) for k in ['delta_pp', 'lower_pp', 'upper_pp']],
                                   rtol=0, atol=1e-10)
        checked.append(dict(comparison=label, delta_pp=observed, interval_pp=interval.tolist()))
    assert len(contrasts) == 11
    for row in contrasts:
        assert float(row['lower_pp']) <= float(row['delta_pp']) <= float(row['upper_pp'])
    print(json.dumps(dict(verified=True, volunteers=9, windows=734,
                          paired_intervals_reconstructed=checked), indent=2))


if __name__ == '__main__':
    main()
