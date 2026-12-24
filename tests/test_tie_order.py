"""
Matching of 'quantile' ROS values to rows censored at the same limit.

ROS gives the C rows censored at one limit C different values, but the data do
not say which row gets which (NADA returns ``$modeled`` sorted, with no row
index). Up to 0.1.1 they were assigned lowest to highest in row order, which
turned a flat, date-ordered record into a rising one. ``method='ros'`` now
shuffles them within each limit; ``method='ros_legacy'`` keeps the old matching.
"""
import os

import numpy as np
import pandas as pd
import pytest

from ndimpute import impute

pytestmark = pytest.mark.filterwarnings('ignore::UserWarning')

DATA = os.path.join(os.path.dirname(__file__), '..', 'validation', '11_r_parity', 'data')
N = 100


def _record(seed, ctype, n=N, limits=1):
    """Flat lognormal record with ~40% left- and/or right-censored values."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0, 1, n)
    lo = rng.choice([0.776, 0.5, 0.3][:limits], n)
    hi = rng.choice([1.288, 2.0, 3.0][:limits], n) if ctype == 'right' else np.full(n, 2.7)
    s = np.zeros(n, dtype=int)
    if ctype in ('left', 'mixed'):
        s[x < lo] = -1
    if ctype in ('right', 'mixed'):
        s[x > hi] = 1
    v = np.where(s == -1, lo, np.where(s == 1, hi, x))
    return v, (s if ctype == 'mixed' else s != 0)


def _imp(v, s, ctype, **kw):
    return impute(v, status=s, censoring_type=ctype, **kw)['imputed_value'].to_numpy(float)


def _mann_kendall_z(x):
    n = len(x)
    s = np.sign(x[None] - x[:, None])[np.triu_indices(n, 1)].sum()
    t = np.unique(x, return_counts=True)[1]
    var = (n * (n - 1) * (2 * n + 5) - (t * (t - 1) * (2 * t + 5)).sum()) / 18
    return (s - np.sign(s)) / np.sqrt(var)


# ------------------------------------------------------------------ parity with NADA / NADA2
@pytest.mark.parametrize('name', ['nada_ros.csv', 'nada2_ros.csv'])
def test_nada_parity_through_public_api(name):
    df = pd.read_csv(os.path.join(DATA, name))
    assert df['dataset'].nunique() == 60
    for _, d in df.groupby('dataset'):
        v, c, r = d['value'].to_numpy(), d['censored'].to_numpy(bool), d['r_modeled'].to_numpy()
        kw = dict(dist=d['dist'].iloc[0], clamp=False)
        # Row for row, given the row-order mapping used to write the reference files
        np.testing.assert_allclose(_imp(v, c, 'left', method='ros_legacy', **kw), r, rtol=1e-10, atol=1e-10)
        # As R returns it: sorted
        np.testing.assert_allclose(np.sort(_imp(v, c, 'left', method='ros', **kw)), np.sort(r),
                                   rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------ what 'random' changes, and what it does not
@pytest.mark.parametrize('ctype', ['left', 'right', 'mixed'])
@pytest.mark.parametrize('kw', [{}, {'plotting_position': 'simple'}, {'clamp': False}, {'dist': 'normal'},
                                {'dist': 'auto'}])
def test_same_values_within_each_limit(ctype, kw):
    v, s = _record(1, ctype, limits=3)
    kw = dict(kw, random_state=5)
    if ctype == 'mixed':
        kw['right_impute_type'] = 'mean'
    old, new = _imp(v, s, ctype, method='ros_legacy', **kw), _imp(v, s, ctype, method='ros', **kw)
    cens = np.asarray(s) != 0
    assert np.any(old != new)
    np.testing.assert_array_equal(new[~cens], v[~cens])
    for lim in np.unique(v[cens]):
        rows = cens & (v == lim)
        np.testing.assert_array_equal(np.sort(new[rows]), np.sort(old[rows]))


def test_repeatable_with_and_without_a_seed():
    v, s = _record(2, 'left')
    np.testing.assert_array_equal(_imp(v, s, 'left'), _imp(v, s, 'left'))
    a, b, c = (_imp(v, s, 'left', random_state=k) for k in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert np.any(a != c)


def test_unseeded_shuffle_differs_between_datasets():
    # One fixed permutation would give every site with C non-detects the same bias.
    orders = set()
    for k in range(5):
        x = np.random.default_rng(k).lognormal(2, 0.3, 40)
        v = np.concatenate([np.full(20, 1.0), x])
        out = _imp(v, np.arange(60) < 20, 'left', clamp=False)
        orders.add(tuple(np.argsort(out[:20])))
    assert len(orders) == 5


def test_seeded_right_censored_draws_do_not_depend_on_tie_order():
    v, s = _record(3, 'mixed')
    old, new = (_imp(v, s, 'mixed', method=m, random_state=11) for m in ('ros_legacy', 'ros'))
    np.testing.assert_array_equal(old[s == 1], new[s == 1])


def test_legacy_does_not_use_the_generator():
    v, s = _record(4, 'left')
    rng = np.random.default_rng(0)
    _imp(v, s, 'left', method='ros_legacy', random_state=rng)
    assert rng.bit_generator.state == np.random.default_rng(0).bit_generator.state


# ------------------------------------------------------------------ the defect itself
@pytest.mark.parametrize('ctype', ['left', 'right', 'mixed'])
def test_no_false_trend_in_date_ordered_rows(ctype):
    reps = 100 if ctype == 'mixed' else 200  # mixed needs a slow MLE fit per record
    z = {'ros': [], 'ros_legacy': []}
    for k in range(reps):
        v, s = _record([7, k], ctype)
        for m in z if k < 50 else ['ros']:
            z[m].append(_mann_kendall_z(_imp(v, s, ctype, method=m, random_state=k)))
    flagged = {m: np.mean(np.abs(q) > 1.96) for m, q in z.items()}
    assert flagged['ros'] < 0.10          # nominal 5%
    assert flagged['ros_legacy'] > 0.40   # the check can see the defect


@pytest.mark.parametrize('ctype', ['left', 'right', 'mixed'])
@pytest.mark.parametrize('kw', [{'method': 'ros', 'impute_type': 'mean'}, {'method': 'parametric'}])
def test_mean_imputation_does_not_depend_on_row_order(ctype, kw):
    v, s = _record(8, ctype, limits=3)
    if ctype == 'mixed' and kw['method'] == 'ros':
        kw = dict(kw, right_impute_type='mean')
    p = np.random.default_rng(0).permutation(N)
    np.testing.assert_allclose(_imp(v[p], s[p], ctype, **kw), _imp(v, s, ctype, **kw)[p], rtol=1e-9)


# ------------------------------------------------------------------ lwp_compat and the interface
def test_lwp_compat_keeps_row_order_unless_asked():
    v, s = _record(9, 'mixed')
    kw = dict(method='ros', lwp_compat=True, random_state=1)
    df = impute(v, status=s, censoring_type='mixed', **kw)
    assert df.attrs['tie_order'] == 'row'
    assert np.all(np.diff(df['imputed_value'].to_numpy()[s == -1]) > 0)
    assert not np.all(np.diff(_imp(v, s, 'mixed', tie_order='random', **kw)[s == -1]) > 0)


def test_lwp_compat_random_shuffles_limits_that_lwptrends_merges():
    # Limits above the largest detect are all reset to half that detect, so rows
    # with different limits become ties: early "<20" must not all rank below late "<10".
    detects = np.linspace(1, 8, 20)
    v = np.concatenate([np.full(15, 20.0), np.full(15, 10.0), detects])
    s = np.where(np.arange(50) < 30, -1, 0)
    kw = dict(method='ros', lwp_compat=True)
    row, rand = _imp(v, s, 'mixed', **kw), _imp(v, s, 'mixed', tie_order='random', **kw)
    assert row[:15].max() < row[15:30].min()
    assert rand[:15].max() > rand[15:30].min()
    np.testing.assert_array_equal(np.sort(row), np.sort(rand))


def test_attrs_and_errors():
    v, s = _record(10, 'left')
    a = impute(v, status=s).attrs
    assert (a['method'], a['tie_order']) == ('ros', 'random')
    a = impute(v, status=s, method='ros_legacy').attrs
    assert (a['method'], a['tie_order']) == ('ros_legacy', 'row')
    assert 'tie_order' not in impute(v, status=s, impute_type='mean').attrs
    with pytest.raises(ValueError, match='tie_order'):
        impute(v, status=s, tie_order='date')
    with pytest.raises(ValueError, match='ros_legacy'):
        impute(v, status=s, method='ros_legacy', tie_order='random')
