"""
Does imputation create a trend, or a group difference, that is not there?

Lognormal records in date order. Each method imputes the non-detects, then the
imputed column goes through a Mann-Kendall test (tie-corrected, two-sided 5%) or,
for "two groups", a t-test of the logs of the first and second half. With no real
change, a sound method is flagged about 2.5% of the time in each direction.

Usage:  python run_tie_order.py        (about a minute; seeded)
"""
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm, ttest_ind

from ndimpute import impute

METHODS = {
    "ROS, tie_order='random' (default)": dict(method='ros'),
    "ROS, tie_order='row' (ros_legacy)": dict(method='ros_legacy'),
    "ROS, 'stochastic'": dict(method='ros', impute_type='stochastic'),
    "ROS, 'mean'": dict(method='ros', impute_type='mean'),
    "Parametric, 'mean'": dict(method='parametric'),
}
# name: (n, change in log-mean over the record, quantile of the limit in each half, censoring side)
SCENARIOS = {
    'flat': (100, 0.0, (0.4, 0.4), 'left'),
    'real fall': (100, -0.8, (0.4, 0.4), 'left'),
    'flat, right-censored': (100, 0.0, (0.6, 0.6), 'right'),
    'flat, limit falls 70th to 16th pct': (400, 0.0, (0.7, 0.16), 'left'),
    'same, re-censored at highest limit': (400, 0.0, (0.7, 0.16), 'recensor'),
    'two groups, no difference': (100, 0.0, (0.4, 0.4), 'groups'),
}
REPS, CHUNKS = 400, 8


def mann_kendall_z(x):
    n = len(x)
    s = np.sign(x[None] - x[:, None])[np.triu_indices(n, 1)].sum()
    t = np.unique(x, return_counts=True)[1]
    var = (n * (n - 1) * (2 * n + 5) - (t * (t - 1) * (2 * t + 5)).sum()) / 18
    return (s - np.sign(s)) / np.sqrt(var)


def run(args):
    scenario, chunk = args
    warnings.filterwarnings('ignore')
    n, change, q, kind = SCENARIOS[scenario]
    rng = np.random.default_rng([13, list(SCENARIOS).index(scenario), chunk])
    limit = np.exp(norm.ppf(np.where(np.arange(n) < n // 2, *q)))
    out = []
    for _ in range(REPS // CHUNKS):
        x = np.exp(rng.normal(size=n) + change * np.linspace(-0.5, 0.5, n))
        cens = x > limit if kind == 'right' else x < limit
        v = np.where(cens, limit, x)
        if kind == 'recensor':
            cens = v <= limit.max()
            v = np.where(cens, limit.max(), v)
        row = []
        for kw in [None, *METHODS.values()]:
            y = x if kw is None else impute(
                v, status=cens, censoring_type='right' if kind == 'right' else 'left',
                random_state=int(rng.integers(2**31)), **kw)['imputed_value'].to_numpy(float)
            row.append(ttest_ind(np.log(y[n // 2:]), np.log(y[:n // 2])).statistic
                       if kind == 'groups' else mann_kendall_z(y))
        out.append(row)
    return out


if __name__ == '__main__':
    print(f'% flagged rising / % flagged falling, {REPS} records per scenario\n')
    print('| Scenario | True values | ' + ' | '.join(METHODS) + ' |')
    print('| :--- |' + ' ---: |' * (len(METHODS) + 1))
    with Pool() as pool:
        for sc in SCENARIOS:
            z = np.concatenate(pool.map(run, [(sc, c) for c in range(CHUNKS)]))
            cells = [f'{100 * np.mean(k > 1.96):.0f} / {100 * np.mean(k < -1.96):.0f}' for k in z.T]
            print(f'| {sc} | ' + ' | '.join(cells) + ' |')
