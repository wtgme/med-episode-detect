"""
Regression tests for episode_pipe.py on small hand-made patients.

    python -m pytest test_episode_pipe.py      # or: python test_episode_pipe.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import episode_pipe as ep  # noqa: E402


def _records(patients):
    """{patient_id: [(drug, 'YYYY-MM-DD'), ...]} -> a DataFrame load_data() accepts."""
    rows = [dict(patient_id=pid, drug_name=d, date=t, dose='10mg', source_table='x')
            for pid, recs in patients.items() for d, t in recs]
    return pd.DataFrame(rows)


def _monthly(drug, start, n, freq='MS'):
    return [(drug, d.strftime('%Y-%m-%d')) for d in pd.date_range(start, periods=n, freq=freq)]


def _episodes(patients, **kw):
    aps = ep.load_data(_records(patients))
    tl, _, _ = ep.run_detection(aps, workers=1, **kw)
    return {pid: g.sort_values('order') for pid, g in tl.groupby('patient_id')}


def _spread(drug, start, end, n, seed):
    """n mentions of a drug at fixed pseudo-random dates between start and end."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    fr = np.sort(np.random.default_rng(seed).random(n))
    return [(drug, (s + (e - s) * f).strftime('%Y-%m-%d')) for f in fr]


# A patient with a long, varied record (394 records, 10 drugs, log(n) ~ 6),
# shaped like a real case: a short first drug -- 7 olanzapine mentions with 2
# haloperidol among them -- before four years of risperidone.  The ordinal
# drug codes run 0..9, so the rbf kernel's median-heuristic scale is small and
# olanzapine (code 0) looks 64% similar to risperidone (code 2); together with
# the log(n) penalty, ordinal + rbf (the defaults before one-hot + l2)
# absorbs the first episode into risperidone.
SHORT_FIRST = (
    [('olanzapine', d) for d in ('2009-01-12', '2009-01-20', '2009-01-22', '2009-01-29', '2009-01-31',
                                 '2009-02-03', '2009-02-27')]
    + [('haloperidol', '2009-01-12'), ('haloperidol', '2009-01-22')]
    + _spread('risperidone', '2009-04-15', '2012-12-31', 80, 1)
    + [('aripiprazole', d) for d in ('2010-02-05', '2010-05-10', '2012-01-10', '2012-05-03', '2012-12-10')]
    + [('clozapine', '2011-03-01'), ('clozapine', '2013-09-10')]
    + _spread('quetiapine', '2012-10-01', '2013-11-15', 15, 2)
    + [('amisulpride', d) for d in ('2013-12-01', '2014-01-05', '2014-03-10')]
    + _spread('olanzapine', '2013-11-20', '2014-10-01', 10, 3)
    + _spread('zuclopenthixol', '2014-08-01', '2015-09-20', 20, 4) + [('flupentixol', '2014-10-05')]
    + _spread('aripiprazole', '2015-08-15', '2016-02-10', 6, 5)
    + _spread('quetiapine', '2016-04-10', '2018-09-10', 60, 6)
    + _spread('haloperidol', '2018-09-01', '2019-02-20', 8, 7)
    + _spread('quetiapine', '2019-04-10', '2022-12-20', 80, 8)
    + _spread('haloperidol', '2019-12-10', '2020-08-20', 15, 9)
    + _spread('paliperidone', '2020-09-01', '2023-02-10', 35, 10)
)


def test_single_medication_patients_get_one_episode():
    eps = _episodes({
        'one_record': [('olanzapine', '2020-01-01')],
        'three_records': _monthly('olanzapine', '2020-01-01', 3),
        'ten_records': _monthly('olanzapine', '2020-01-01', 10),
    })
    assert set(eps) == {'one_record', 'three_records', 'ten_records'}
    for pid, n in [('one_record', 1), ('three_records', 3), ('ten_records', 10)]:
        g = eps[pid]
        assert list(g['medication']) == ['olanzapine']
        assert g['n_mentions'].iloc[0] == n


def test_short_first_episode_absorbed_with_ordinal_rbf():
    # The previous defaults (ordinal codes, rbf cost) absorb it.
    g = _episodes({'p': SHORT_FIRST}, encoding='ordinal', kernel='rbf')['p']
    assert g['medication'].iloc[0] == 'risperidone'
    assert g['date'].iloc[0] == pd.Timestamp('2009-01-12')   # starts on the first (olanzapine) record


def test_defaults_find_short_first_episode():
    assert (ep.CONFIG['encoding'], ep.CONFIG['kernel'], ep.CONFIG['require_dose']) == ('onehot', 'l2', False)
    g = _episodes({'p': SHORT_FIRST})['p']
    assert list(g['medication'].iloc[:2]) == ['olanzapine', 'risperidone']


def test_no_dose_rows_kept_by_default():
    recs = _records({'p': _monthly('olanzapine', '2020-01-01', 8)})
    recs.loc[:3, 'dose'] = None                  # half the mentions have no dose
    aps = ep.load_data(recs)
    assert len(aps) == 8
    assert len(ep.load_data(recs, require_dose=True)) == 4


def test_onehot_encoding_finds_short_first_episode():
    # With every drug equally different, 7 mentions are enough evidence for
    # PELT itself, with the rbf or the l2 (mentions x Gini impurity) cost.
    risperidone_first = min(t for d, t in SHORT_FIRST if d == 'risperidone')
    for kernel in ('rbf', 'l2'):
        g = _episodes({'p': SHORT_FIRST}, encoding='onehot', kernel=kernel)['p']
        assert list(g['medication'].iloc[:2]) == ['olanzapine', 'risperidone'], kernel
        first, second = g.iloc[0], g.iloc[1]
        assert (first['date'], first['end_date']) == (pd.Timestamp('2009-01-12'), pd.Timestamp('2009-02-27'))
        assert first['n_mentions'] == 7
        assert second['date'] == pd.Timestamp(risperidone_first)   # starts at its own first mention
        assert list(g['order']) == list(range(len(g)))


def test_onehot_l2_ignores_stray_mentions():
    # Runs of 1-3 stray mentions of another drug inside a long episode are noise, not episodes.
    recs = _monthly('quetiapine', '2010-01-01', 300, freq='W')
    for i in range(10, 290, 40):
        for j in range(1 + (i // 40) % 3):
            recs[i + j] = ('haloperidol', recs[i + j][1])
    g = _episodes({'p': recs}, encoding='onehot', kernel='l2')['p']
    assert list(g['medication']) == ['quetiapine']


def test_onehot_encoding_runs():
    patients = {'p': _monthly('olanzapine', '2015-01-01', 20) + _monthly('aripiprazole', '2016-09-01', 20)}
    g = _episodes(patients, encoding='onehot')['p']
    assert list(g['medication']) == ['olanzapine', 'aripiprazole']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f"ok  {name}")
