#!/usr/bin/env python
"""
Evaluate episode_pipe.py against human-annotated antipsychotic episodes.

Run from the repository root:

    python evaluation/evaluate_episodes.py                      # default CONFIG
    python evaluation/evaluate_episodes.py --penalties none 3 5 7 10   # sweep

Everything this script reads or writes stays inside evaluation/ (plus the
medication input file it reads), and evaluation/.gitignore keeps the whole
folder out of git.  See evaluation/README.md for the metrics.

Inputs
------
Medication records (--input), one row per antipsychotic mention:
    brcid, drug_same_name, start_date, dose, source_table [, Depot, status, tense]
    Other columns (snippet, ...) are not read.
Human annotation (--gold), one row per episode:
    brcid, DRUG_ORDER, DRUG, START_DATE, STOP_DATE   (NULL = unknown / ongoing)

Only patients present in BOTH files are evaluated.
"""
import argparse
import io
import json
import multiprocessing
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from tqdm import tqdm

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
import episode_pipe as ep  # noqa: E402  (the algorithm under evaluation)

DEFAULT_INPUT = '/home/jovyan/work/TRS/data/antipsychotics_with_snippets_20231004.csv'
DEFAULT_GOLD = EVAL_DIR / 'FEPAPepisodedataJan23.csv'
DEFAULT_OUT = EVAL_DIR / 'results'

# Input column -> column name episode_pipe.load_data() expects.
INPUT_COLS = {
    'brcid': 'patient_id',
    'drug_same_name': 'drug_name',
    'start_date': 'date',
    'dose': 'dose',
    'source_table': 'source_table',
    'Depot': 'Depot',
}
OPTIONAL_INPUT_COLS = ['status', 'tense']
GOLD_COLS = ['brcid', 'DRUG_ORDER', 'DRUG', 'START_DATE', 'STOP_DATE']
NULL_TOKENS = ['NULL', 'null', 'Null', 'NONE', 'None', 'none', 'NaN', 'nan', 'NA', 'N/A', '']

SCOPES = ['common_window', 'all']   # first one is the headline scope
PRIMARY_SCOPE = SCOPES[0]
ROUTE_SUFFIX_RE = re.compile(r'_(oral|lai)$', re.IGNORECASE)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def norm_id(s):
    """Patient ids as clean strings, so '123', 123 and 123.0 all match."""
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


def parse_dates(s, dayfirst, label):
    """
    Parse a date column to day resolution.  Tries fast format inference first
    and falls back to per-element parsing if that leaves >1% unparsed, which
    happens when one file mixes formats (e.g. '2015-03-01' and '01/03/2015').
    """
    raw = s.astype('object').where(s.notna(), None)
    present = pd.Series(raw).notna()
    out = pd.to_datetime(raw, errors='coerce', dayfirst=dayfirst)
    if present.sum() and (out[present].isna().mean() > 0.01):
        try:
            out = pd.to_datetime(raw, errors='coerce', dayfirst=dayfirst, format='mixed')
        except (TypeError, ValueError):   # pandas < 2 has no format='mixed'
            out = pd.Series([pd.to_datetime(x, errors='coerce', dayfirst=dayfirst)
                             for x in raw], index=s.index)
    out = pd.Series(out, index=s.index).dt.normalize()
    bad = present & out.isna()
    examples = pd.DataFrame({'raw': s[present], 'parsed': out[present].dt.strftime('%Y-%m-%d')})
    print(f"  {label}: {present.sum():,} non-empty, {bad.sum():,} unparseable "
          f"(dayfirst={dayfirst}). Examples raw -> parsed:")
    for _, r in examples.drop_duplicates('raw').head(4).iterrows():
        print(f"      {r['raw']!s:>22} -> {r['parsed']}")
    if bad.any():
        print(f"      unparseable examples: {s[bad].drop_duplicates().head(5).tolist()}")
    return out


def to_days(x):
    """Timestamps -> integer day numbers (numpy)."""
    return pd.to_datetime(pd.Series(x)).values.astype('datetime64[D]').astype(np.int64)


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def collapse(seq):
    """Merge consecutive repeats: [a, a, b, a] -> [a, b, a]."""
    return [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]


def prf(tp, n_pred, n_gold):
    """Precision, recall, F1 = 2TP / (n_pred + n_gold); F1 is 0 when one side is empty."""
    p = tp / n_pred if n_pred else np.nan
    r = tp / n_gold if n_gold else np.nan
    f = 2 * tp / (n_pred + n_gold) if (n_pred + n_gold) else np.nan
    return p, r, f


def penalty_tag(pen):
    return 'pen_logn' if pen is None else f"pen_{pen:g}"


# ---------------------------------------------------------------------------
# Drug name normalisation (comparison only; the pipeline sees raw names)
# ---------------------------------------------------------------------------
class DrugNormaliser:
    """
    Maps any drug string to a generic name using the repo's gazetteer
    (antipsychotics_lookup.json, brand names included) and optional user
    overrides.  Applied identically to gold DRUG and predicted medication, so
    'Zyprexa', 'Olanzapine 10mg' and 'olanzapine' all compare equal.
    Order: override -> exact surface form -> single generic contained in the
    string -> first of several (flagged) -> unchanged (flagged 'unmapped').
    """

    def __init__(self, overrides=None):
        with open(REPO_ROOT / 'antipsychotics_lookup.json') as f:
            lookup = json.load(f)
        self.surface = {e['gazetteer'].lower().strip(): e['drug_name'].lower().strip() for e in lookup}
        for g in set(self.surface.values()):
            self.surface.setdefault(g, g)
        self.surface.update(ep.BRAND_TO_GENERIC)
        forms = sorted(self.surface, key=len, reverse=True)
        self.pattern = re.compile(r'\b(' + '|'.join(map(re.escape, forms)) + r')\b')
        self.overrides = {k.lower().strip(): v.lower().strip() for k, v in (overrides or {}).items()}
        self.log = {}

    def __call__(self, raw, side):
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            return np.nan
        s = re.sub(r'\s+', ' ', str(raw).lower().strip())
        s = ROUTE_SUFFIX_RE.sub('', s)
        if s in self.overrides:
            out, how = self.overrides[s], 'override'
        elif s in self.surface:
            out, how = self.surface[s], 'exact'
        else:
            gens = list(dict.fromkeys(self.surface[h] for h in self.pattern.findall(s)))
            if len(gens) == 1:
                out, how = gens[0], 'contains'
            elif gens:
                out, how = gens[0], 'MULTIPLE:' + '|'.join(gens)
            else:
                out, how = s, 'UNMAPPED'
        key = (side, str(raw))
        n = self.log.get(key, (out, how, 0))[2]
        self.log[key] = (out, how, n + 1)
        return out

    def report(self):
        rows = [{'side': k[0], 'raw_name': k[1], 'normalised': v[0], 'how': v[1], 'n_rows': v[2]}
                for k, v in self.log.items()]
        return pd.DataFrame(rows).sort_values(['side', 'how', 'n_rows'], ascending=[True, True, False])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_input(path, dayfirst, keep_status=None, keep_tense=None):
    print(f"\nReading medication records: {path}")
    wanted = set(INPUT_COLS) | set(OPTIONAL_INPUT_COLS)
    df = pd.read_csv(path, usecols=lambda c: c.strip() in wanted, dtype=str,
                     keep_default_na=True, low_memory=False)
    df.columns = df.columns.str.strip()
    missing = {'brcid', 'drug_same_name', 'start_date'} - set(df.columns)
    if missing:
        sys.exit(f"Input file is missing required columns: {sorted(missing)}")
    print(f"  {len(df):,} rows, {df['brcid'].nunique():,} patients")

    for col, keep in (('status', keep_status), ('tense', keep_tense)):
        if col in df.columns:
            print(f"  `{col}` values: {df[col].fillna('<NA>').value_counts().head(10).to_dict()}")
            if keep:
                keep_l = {k.lower() for k in keep}
                before = len(df)
                df = df[df[col].fillna('').str.lower().str.strip().isin(keep_l)]
                print(f"  kept {col} in {sorted(keep_l)}: {len(df):,} of {before:,} rows")

    df['brcid'] = norm_id(df['brcid'])
    df['start_date'] = parse_dates(df['start_date'], dayfirst, 'input start_date')
    out = df.rename(columns=INPUT_COLS)
    for c in ('dose', 'source_table'):
        if c not in out.columns:
            out[c] = np.nan
    keep_cols = [c for c in INPUT_COLS.values() if c in out.columns]
    return out[keep_cols]


def load_gold(path, dayfirst):
    print(f"\nReading human annotation: {path}")
    g = pd.read_csv(path, sep=None, engine='python', dtype=str,
                    na_values=NULL_TOKENS, keep_default_na=True)
    cols = {c.strip().lower(): c for c in g.columns}
    missing = [c for c in GOLD_COLS if c.lower() not in cols]
    if missing:
        sys.exit(f"Annotation file is missing columns {missing}; found {list(g.columns)}")
    g = g[[cols[c.lower()] for c in GOLD_COLS]]
    g.columns = GOLD_COLS
    g = g[g['brcid'].notna()].copy()
    print(f"  {len(g):,} episodes, {g['brcid'].nunique():,} patients")
    for c in ('DRUG', 'START_DATE', 'STOP_DATE'):
        g[c] = g[c].where(~g[c].astype(str).str.strip().isin(NULL_TOKENS), np.nan)

    out = pd.DataFrame({
        'patient_id': norm_id(g['brcid']),
        'order': pd.to_numeric(g['DRUG_ORDER'], errors='coerce'),
        'drug_raw': g['DRUG'],
        'start_raw': g['START_DATE'],
        'stop_raw': g['STOP_DATE'],
        'start': parse_dates(g['START_DATE'], dayfirst, 'gold START_DATE'),
        'stop': parse_dates(g['STOP_DATE'], dayfirst, 'gold STOP_DATE'),
    })
    out = out.sort_values(['patient_id', 'order', 'start'], na_position='last').reset_index(drop=True)
    print(f"  START_DATE missing: {out['start'].isna().sum():,}   "
          f"STOP_DATE missing (unknown/ongoing): {out['stop'].isna().sum():,}")
    return out


def fill_gold_ends(gold, censor, null_stop_rule):
    """
    Give every dated gold episode a usable end date `end`.
      STOP_DATE known                -> end = STOP_DATE           (end_known)
      STOP_DATE NULL, rule next_start and a later-ordered episode starts after
                                        this one -> end = that start - 1 day
      otherwise (ongoing / last)     -> end = patient's last medication record
                                        (censoring date), or the start if later
    STOP < START is treated as a data error: end = start, flagged.
    """
    gold = gold.copy()
    gold['dated'] = gold['start'].notna()
    gold['end'] = gold['stop']
    gold['end_known'] = gold['stop'].notna()
    gold['end_rule'] = np.where(gold['end_known'], 'stop_date', '')
    gold['censor'] = gold['patient_id'].map(censor)

    for _, idx in gold.groupby('patient_id').groups.items():
        sub = gold.loc[idx]
        for i in idx:
            if gold.at[i, 'end_known'] or not gold.at[i, 'dated']:
                continue
            st = gold.at[i, 'start']
            nxt = None
            if null_stop_rule == 'next_start':
                later = sub[(sub['order'] > gold.at[i, 'order']) & (sub['start'] > st)]['start']
                if len(later):
                    nxt = later.min()
            if nxt is not None:
                gold.at[i, 'end'] = nxt - pd.Timedelta(days=1)
                gold.at[i, 'end_rule'] = 'next_start'
            else:
                c = gold.at[i, 'censor']
                gold.at[i, 'end'] = max(c, st) if pd.notna(c) else st
                gold.at[i, 'end_rule'] = 'censored_last_record'

    bad = gold['dated'] & gold['end_known'] & (gold['end'] < gold['start'])
    if bad.any():
        print(f"  WARNING: {bad.sum()} gold episodes have STOP_DATE < START_DATE; using end = start")
        gold.loc[bad, 'end'] = gold.loc[bad, 'start']
        gold.loc[bad, 'end_rule'] = 'stop_before_start'
        gold.loc[bad, 'end_known'] = False
    print(f"  gold end dates: {gold.loc[gold['dated'], 'end_rule'].value_counts().to_dict()}")
    return gold.drop(columns='censor')


# ---------------------------------------------------------------------------
# Running the algorithm
# ---------------------------------------------------------------------------
def prepare_pipeline_input(records, args):
    """
    Feed the records through episode_pipe.load_data() exactly as the pipeline
    would read its CSV (dose filter, route suffix, >5 records rule, sorting).
    Patient ids are swapped for integer codes on the way in, so ids with
    leading zeros survive the CSV round trip, and swapped back afterwards.
    """
    codes = {pid: i for i, pid in enumerate(sorted(records['patient_id'].unique()))}
    tmp = records.assign(patient_id=records['patient_id'].map(codes),
                         date=records['date'].dt.strftime('%Y-%m-%d'))
    buf = io.StringIO()
    tmp.to_csv(buf, index=False)
    buf.seek(0)
    print("\n--- episode_pipe.load_data() ---")
    aps = ep.load_data(buf, require_dose=args.require_dose, route_suffix=args.route_suffix,
                       date_from=args.date_from, date_to=args.date_to)
    print("--------------------------------")
    kept = len(aps) / max(len(records), 1)
    if args.require_dose and kept < 0.5:
        print(f"  WARNING: only {kept:.0%} of record rows survive the pipeline's dose / >5-record "
              f"filters. If your `dose` strings have no unit (e.g. '10' not '10mg') or "
              f"`source_table` never starts with '{ep.STRUCTURED_PREFIX}', consider --no-require-dose.")
    inv = {i: pid for pid, i in codes.items()}
    return aps, inv


def detect_episodes(aps, inv, penalty, min_size, kernel, workers):
    ep.aps = aps
    pids = aps['patient_id'].unique().tolist()
    jobs = [(p, penalty, min_size, kernel) for p in pids]
    rows, errors = [], []

    def consume(it):
        for pid, r, msg, _ in tqdm(it, total=len(jobs), desc=f"PELT {penalty_tag(penalty)}"):
            if r is None:
                errors.append((inv[pid], msg))
            else:
                rows.extend(r)

    if workers <= 1:
        consume(map(ep._process_patient, jobs))
    else:
        with multiprocessing.Pool(workers, initializer=ep._worker_init, initargs=(aps,)) as pool:
            consume(pool.imap_unordered(ep._process_patient, jobs, chunksize=10))
    if errors:
        print(f"  {len(errors)} patients failed in the pipeline, e.g. {errors[:3]}")

    pred = pd.DataFrame(rows, columns=['patient_id', 'order', 'medication', 'date', 'end_date', 'dose',
                                       'n_mentions', 'purity', 'max_gap_days'])
    pred['patient_id'] = pred['patient_id'].map(inv)
    pred['start'] = pd.to_datetime(pred['date']).dt.normalize()
    pred['end'] = pd.to_datetime(pred['end_date']).dt.normalize()
    return pred.sort_values(['patient_id', 'order']).reset_index(drop=True)


def merge_consecutive(pred):
    """Optional post-processing: merge adjacent predicted episodes of the same drug."""
    pred = pred.sort_values(['patient_id', 'order'])
    run = (pred['drug'] != pred.groupby('patient_id')['drug'].shift()).cumsum()
    out = pred.groupby(['patient_id', run], sort=False).agg(
        order=('order', 'first'), medication=('medication', 'first'), drug=('drug', 'first'),
        start=('start', 'min'), end=('end', 'max'), n_mentions=('n_mentions', 'sum'),
    ).reset_index(level=0).reset_index(drop=True)
    out['order'] = out.groupby('patient_id').cumcount()
    return out


# ---------------------------------------------------------------------------
# Evaluation scopes
# ---------------------------------------------------------------------------
def common_windows(gold, rec_span):
    """
    Per patient: the period covered by BOTH sources =
    [max(first record, first gold start), min(last record, last gold end)].
    """
    gd = gold[gold['dated']].groupby('patient_id').agg(g_lo=('start', 'min'), g_hi=('end', 'max'))
    w = gd.join(rec_span, how='inner')
    w['lo'] = w[['g_lo', 'r_lo']].max(axis=1)
    w['hi'] = w[['g_hi', 'r_hi']].min(axis=1)
    return w[w['lo'] <= w['hi']][['lo', 'hi']]


def apply_scope(df, scope, windows):
    """Adds s/e = the interval used for overlap; clips to the window in common_window scope."""
    df = df.copy()
    if scope == 'all':
        df['s'], df['e'] = df['start'], df['end']
        return df
    df = df[df['start'].notna()].join(windows, on='patient_id', how='inner')
    df['s'] = df[['start', 'lo']].max(axis=1)
    df['e'] = df[['end', 'hi']].min(axis=1)
    return df[df['s'] <= df['e']].drop(columns=['lo', 'hi'])


# ---------------------------------------------------------------------------
# Per-patient metrics
# ---------------------------------------------------------------------------
def match_overlap(g, p):
    """Max-IoU one-to-one matching between gold and predicted episodes of the same drug."""
    gs, ge, ps, pe = to_days(g['s']), to_days(g['e']), to_days(p['s']), to_days(p['e'])
    inter = np.clip(np.minimum(ge[:, None], pe[None]) - np.maximum(gs[:, None], ps[None]) + 1, 0, None)
    union = (ge - gs + 1)[:, None] + (pe - ps + 1)[None] - inter
    same = np.asarray(g['drug'], dtype=object)[:, None] == np.asarray(p['drug'], dtype=object)[None]
    iou = np.where(same, inter / union, 0.0)
    rows, cols = linear_sum_assignment(-iou)
    keep = iou[rows, cols] > 0
    return rows[keep], cols[keep], iou[rows, cols][keep]


def match_start(g, p, tol):
    """One-to-one matching: same drug and |start difference| <= tol days, minimising the difference."""
    d = np.abs(to_days(g['start'])[:, None] - to_days(p['start'])[None])
    ok = (np.asarray(g['drug'], dtype=object)[:, None] == np.asarray(p['drug'], dtype=object)[None]) & (d <= tol)
    if not ok.any():
        return 0
    cost = np.where(ok, d, 10 ** 9)
    r, c = linear_sum_assignment(cost)
    return int(ok[r, c].sum())


def day_level(g, p):
    """Day x drug coverage counts. A day is TP for a drug if both sources say the patient is on it."""
    if not len(g) and not len(p):
        return dict(day_tp=0, day_fp=0, day_fn=0, day_union=0, day_agree=0)
    g, p = g[g['drug'].notna()], p[p['drug'].notna()]
    both = pd.concat([g[['drug', 's', 'e']], p[['drug', 's', 'e']]])
    if both.empty:
        return dict(day_tp=0, day_fp=0, day_fn=0, day_union=0, day_agree=0)
    lo, hi = to_days(both['s']).min(), to_days(both['e']).max()
    L = int(hi - lo + 1)
    drugs = sorted(both['drug'].dropna().unique())
    di = {d: k for k, d in enumerate(drugs)}

    def cover(df):
        m = np.zeros((len(drugs), L), dtype=bool)
        for d, s, e in zip(df['drug'], to_days(df['s']), to_days(df['e'])):
            m[di[d], s - lo:e - lo + 1] = True
        return m

    G, P = cover(g), cover(p)
    any_day = G.any(0) | P.any(0)
    return dict(day_tp=int((G & P).sum()), day_fp=int((P & ~G).sum()), day_fn=int((G & ~P).sum()),
                day_union=int(any_day.sum()), day_agree=int(((G == P).all(0) & any_day).sum()))


def evaluate_scope(gold_s, pred_s, patients, has_pred, tols):
    """Returns (per-patient table, episode pair table)."""
    gby = dict(tuple(gold_s.groupby('patient_id')))
    pby = dict(tuple(pred_s.groupby('patient_id')))
    empty_p = pred_s.iloc[0:0]
    rows, pairs = [], []

    for pid in patients:
        g_all = gby[pid].sort_values(['order', 'start'], na_position='last')
        g = g_all[g_all['dated']].reset_index(drop=True)
        p = pby.get(pid, empty_p).sort_values('start').reset_index(drop=True)

        seq_g = collapse(g_all['drug'].fillna('?').tolist())
        seq_p = collapse(p['drug'].tolist())
        edit = levenshtein(seq_g, seq_p)
        set_g, set_p = set(seq_g) - {'?'}, set(seq_p)

        r = dict(patient_id=pid, has_prediction=pid in has_pred,
                 n_gold=len(g_all), n_gold_dated=len(g), n_pred=len(p),
                 n_gold_collapsed=len(seq_g), n_pred_collapsed=len(seq_p),
                 seq_gold=' > '.join(seq_g), seq_pred=' > '.join(seq_p),
                 first_drug_gold=seq_g[0] if seq_g else np.nan,
                 first_drug_pred=seq_p[0] if seq_p else np.nan,
                 seq_exact=seq_g == seq_p, seq_edit=edit,
                 seq_norm_edit=edit / max(len(seq_g), len(seq_p), 1),
                 drug_jaccard=len(set_g & set_p) / len(set_g | set_p) if (set_g | set_p) else np.nan)
        r['first_drug_match'] = bool(seq_g and seq_p and seq_g[0] == seq_p[0])
        r['first_start_diff_days'] = ((p['start'].iloc[0] - g['start'].iloc[0]).days
                                      if len(g) and len(p) else np.nan)

        # Episode matching
        mg = mp = np.array([], dtype=int)
        miou = np.array([])
        if len(g) and len(p):
            mg, mp, miou = match_overlap(g, p)
        r['tp_overlap'] = len(mg)
        r['tp_iou50'] = int((miou >= 0.5).sum())
        for t in tols:
            r[f'tp_start{t}'] = match_start(g, p, t) if len(g) and len(p) else 0
        r.update(day_level(g, p))
        rows.append(r)

        # Pair table: every gold and every predicted episode appears once
        gi_matched = dict(zip(mg, zip(mp, miou)))
        for gi, ge_ in g.iterrows():
            row = dict(patient_id=pid, gold_order=ge_['order'], gold_drug_raw=ge_['drug_raw'],
                       gold_drug=ge_['drug'], gold_start=ge_['start'], gold_stop_raw=ge_['stop_raw'],
                       gold_end_used=ge_['end'], gold_end_rule=ge_['end_rule'])
            if gi in gi_matched:
                pi, iou = gi_matched[gi]
                pe_ = p.loc[pi]
                row.update(status='matched', pred_order=pe_['order'], pred_medication=pe_['medication'],
                           pred_drug=pe_['drug'], pred_start=pe_['start'], pred_end=pe_['end'], iou=iou,
                           start_diff_days=(pe_['start'] - ge_['start']).days,
                           end_diff_days=(pe_['end'] - ge_['end']).days if ge_['end_known'] else np.nan)
            else:
                row['status'] = 'missed'
            pairs.append(row)
        for pi in sorted(set(range(len(p))) - set(mp)):
            pe_ = p.loc[pi]
            pairs.append(dict(patient_id=pid, status='spurious', pred_order=pe_['order'],
                              pred_medication=pe_['medication'], pred_drug=pe_['drug'],
                              pred_start=pe_['start'], pred_end=pe_['end']))
        for _, ge_ in g_all[~g_all['dated']].iterrows():
            pairs.append(dict(patient_id=pid, status='gold_undated', gold_order=ge_['order'],
                              gold_drug_raw=ge_['drug_raw'], gold_drug=ge_['drug'],
                              gold_stop_raw=ge_['stop_raw']))

    pp = pd.DataFrame(rows)
    pp['ep_f1_overlap'] = [prf(a, b, c)[2] for a, b, c in zip(pp['tp_overlap'], pp['n_pred'], pp['n_gold_dated'])]
    cols = ['patient_id', 'status', 'gold_order', 'gold_drug_raw', 'gold_drug', 'gold_start', 'gold_stop_raw',
            'gold_end_used', 'gold_end_rule', 'pred_order', 'pred_medication', 'pred_drug', 'pred_start',
            'pred_end', 'iou', 'start_diff_days', 'end_diff_days']
    return pp, pd.DataFrame(pairs).reindex(columns=cols)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def pooled(pp, tols):
    """Micro-averaged metrics from summed per-patient counts (used for bootstrap too)."""
    s = pp.sum(numeric_only=True)
    m = {}
    for name, tp in [('overlap', 'tp_overlap'), ('iou50', 'tp_iou50')] + [(f'start{t}', f'tp_start{t}') for t in tols]:
        m[f'ep_{name}_P'], m[f'ep_{name}_R'], m[f'ep_{name}_F1'] = prf(s[tp], s['n_pred'], s['n_gold_dated'])
    m['day_P'], m['day_R'], m['day_F1'] = prf(s['day_tp'], s['day_tp'] + s['day_fp'], s['day_tp'] + s['day_fn'])
    m['day_agreement'] = s['day_agree'] / s['day_union'] if s['day_union'] else np.nan
    m['first_drug_acc'] = pp['first_drug_match'].mean()
    m['seq_exact'] = pp['seq_exact'].mean()
    return m


BOOT_METRICS = ['ep_overlap_P', 'ep_overlap_R', 'ep_overlap_F1', 'day_F1', 'first_drug_acc', 'seq_exact']


def aggregate(pp, pairs, tols, n_boot, seed=0):
    out = dict(n_patients=len(pp), n_patients_with_prediction=int(pp['has_prediction'].sum()),
               n_gold_episodes=int(pp['n_gold'].sum()), n_gold_dated=int(pp['n_gold_dated'].sum()),
               n_pred_episodes=int(pp['n_pred'].sum()))
    if not len(pp):
        return out
    # Episode counts per patient
    diff = pp['n_pred'] - pp['n_gold']
    out['count_exact'] = (diff == 0).mean()
    out['count_within1'] = (diff.abs() <= 1).mean()
    out['count_MAE'] = diff.abs().mean()
    out['count_bias_pred_minus_gold'] = diff.mean()
    out['count_spearman'] = (spearmanr(pp['n_gold'], pp['n_pred'])[0]
                             if pp['n_gold'].nunique() > 1 and pp['n_pred'].nunique() > 1 else np.nan)
    out['count_exact_collapsed'] = (pp['n_pred_collapsed'] == pp['n_gold_collapsed']).mean()
    # Sequence
    out['seq_norm_edit_mean'] = pp['seq_norm_edit'].mean()
    out['drug_set_jaccard_mean'] = pp['drug_jaccard'].mean()
    # First episode start
    fd = pp['first_start_diff_days'].dropna()
    out['first_start_n'] = len(fd)
    out['first_start_absdiff_median'] = fd.abs().median()
    for t in tols:
        out[f'first_start_within{t}'] = (fd.abs() <= t).mean() if len(fd) else np.nan
    # Pooled episode / day metrics
    out.update(pooled(pp, tols))
    # Date errors on overlap-matched pairs
    mt = pairs[pairs['status'] == 'matched']
    sd, ed = mt['start_diff_days'].dropna(), mt['end_diff_days'].dropna()
    out['matched_start_diff_median'] = sd.median()
    out['matched_start_absdiff_median'] = sd.abs().median()
    out['matched_start_absdiff_IQR'] = (f"{sd.abs().quantile(.25):.0f}-{sd.abs().quantile(.75):.0f}"
                                        if len(sd) else '')
    out['matched_end_n_known'] = len(ed)
    out['matched_end_diff_median'] = ed.median()
    out['matched_end_absdiff_median'] = ed.abs().median()
    # Patient-level bootstrap CIs
    if n_boot and len(pp) > 1:
        rng = np.random.default_rng(seed)
        boot = {k: [] for k in BOOT_METRICS}
        for _ in range(n_boot):
            m = pooled(pp.iloc[rng.integers(0, len(pp), len(pp))], tols)
            for k in BOOT_METRICS:
                boot[k].append(m[k])
        for k in BOOT_METRICS:
            out[f'{k}_CI95'] = f"{np.nanpercentile(boot[k], 2.5):.3f}-{np.nanpercentile(boot[k], 97.5):.3f}"
    return out


def per_drug_table(pairs):
    g = pairs[pairs['status'].isin(['matched', 'missed'])]
    p = pairs[pairs['status'].isin(['matched', 'spurious'])]
    t = pd.DataFrame({
        'n_gold': g.groupby('gold_drug').size(),
        'n_pred': p.groupby('pred_drug').size(),
        'tp': g[g['status'] == 'matched'].groupby('gold_drug').size(),
    }).fillna(0).astype(int)
    t['recall'] = t['tp'] / t['n_gold'].replace(0, np.nan)
    t['precision'] = t['tp'] / t['n_pred'].replace(0, np.nan)
    t['F1'] = 2 * t['precision'] * t['recall'] / (t['precision'] + t['recall'])
    return t.sort_values('n_gold', ascending=False).rename_axis('drug').reset_index()


# ---------------------------------------------------------------------------
# Timeline plots for error analysis
# ---------------------------------------------------------------------------
def plot_timelines(pids, gold, pred, aps, inv, path, title):
    import plotly.express as px
    import plotly.graph_objects as go

    recs = aps[['patient_id', 'drug_name', 'date']].copy()
    recs['patient_id'] = recs['patient_id'].map(inv)
    drugs = sorted(set(gold['drug'].dropna()) | set(pred['drug'].dropna()))
    palette = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
    cmap = {d: palette[i % len(palette)] for i, d in enumerate(drugs)}

    parts = [f"<html><head><meta charset='utf-8'><title>{title}</title></head><body>"
             f"<h2>{title}</h2><p>Gold = human annotation (hover shows the raw STOP_DATE and how a NULL stop "
             f"was filled). Predicted = episode_pipe output. Records = the medication mentions the "
             f"algorithm saw, coloured by normalised drug.</p>"]
    for k, pid in enumerate(pids):
        g = gold[(gold['patient_id'] == pid) & gold['dated']]
        p = pred[pred['patient_id'] == pid]
        bars = pd.concat([
            pd.DataFrame({'row': 'Gold', 'drug': g['drug'], 'Start': g['start'],
                          'Finish': g['end'] + pd.Timedelta(days=1),
                          'info': 'order ' + g['order'].astype(str) + ' | raw: ' + g['drug_raw'].astype(str)
                                  + ' | stop: ' + g['stop_raw'].astype(str) + ' (' + g['end_rule'] + ')'}),
            pd.DataFrame({'row': 'Predicted', 'drug': p['drug'], 'Start': p['start'],
                          'Finish': p['end'] + pd.Timedelta(days=1),
                          'info': 'order ' + p['order'].astype(str) + ' | ' + p['medication'].astype(str)}),
        ])
        if bars.empty:
            continue
        fig = px.timeline(bars, x_start='Start', x_end='Finish', y='row', color='drug',
                          color_discrete_map=cmap, hover_data=['info'])
        r = recs[recs['patient_id'] == pid]
        if len(r):
            r = r.assign(drug=r['drug_name'].map(lambda x: NORMALISER(x, 'pred_plot')))
            for d, rd in r.groupby('drug'):
                fig.add_trace(go.Scatter(x=rd['date'], y=['Records'] * len(rd), mode='markers',
                                         marker=dict(size=7, color=cmap.get(d, '#888'), symbol='line-ns-open'),
                                         name=f"{d} (record)", legendgroup=d, showlegend=False,
                                         hovertext=rd['drug_name'], hoverinfo='x+text'))
        fig.update_yaxes(categoryorder='array', categoryarray=['Records', 'Predicted', 'Gold'], title=None)
        fig.update_layout(title=f"patient {pid}", height=280, margin=dict(l=10, r=10, t=40, b=10))
        parts.append(fig.to_html(full_html=False, include_plotlyjs=(k == 0)))
    parts.append("</body></html>")
    Path(path).write_text('\n'.join(parts), encoding='utf-8')
    NORMALISER.log = {k: v for k, v in NORMALISER.log.items() if k[0] != 'pred_plot'}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
NORMALISER = None


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--input', default=DEFAULT_INPUT, help='medication records CSV')
    a.add_argument('--gold', default=str(DEFAULT_GOLD), help='human annotation CSV')
    a.add_argument('--out', default=str(DEFAULT_OUT), help='output folder (default evaluation/results)')
    a.add_argument('--penalties', nargs='+', default=['config'],
                   help="PELT penalties to evaluate: 'config' (episode_pipe CONFIG), 'none' "
                        "(adaptive log n) or numbers, e.g. --penalties none 3 5 7 10")
    a.add_argument('--min-size', type=int, default=ep.CONFIG['min_size'])
    a.add_argument('--kernel', default=ep.CONFIG['kernel'])
    a.add_argument('--require-dose', action=argparse.BooleanOptionalAction, default=ep.CONFIG['require_dose'],
                   help="pipeline dose filter (default from episode_pipe CONFIG)")
    a.add_argument('--route-suffix', action=argparse.BooleanOptionalAction, default=ep.CONFIG['route_suffix'])
    a.add_argument('--date-from', default=ep.CONFIG['date_from'])
    a.add_argument('--date-to', default=ep.CONFIG['date_to'])
    a.add_argument('--keep-status', nargs='*', help='keep only these `status` values (default: all)')
    a.add_argument('--keep-tense', nargs='*', help='keep only these `tense` values (default: all)')
    a.add_argument('--gold-dayfirst', action=argparse.BooleanOptionalAction, default=True,
                   help='parse ambiguous gold dates as DD/MM/YYYY (default on)')
    a.add_argument('--input-dayfirst', action=argparse.BooleanOptionalAction, default=False,
                   help='parse ambiguous input dates as DD/MM/YYYY (default off)')
    a.add_argument('--null-stop', choices=['next_start', 'censor'], default='next_start',
                   help='how a NULL STOP_DATE is filled for overlap metrics (see README)')
    a.add_argument('--merge-consecutive', action='store_true',
                   help='merge adjacent predicted episodes of the same drug before scoring')
    a.add_argument('--drug-map', help='optional CSV with columns raw_name,normalised to override name mapping')
    a.add_argument('--tolerances', nargs='+', type=int, default=[30, 90],
                   help='start-date tolerances in days for episode matching')
    a.add_argument('--bootstrap', type=int, default=1000, help='patient bootstrap resamples for CIs (0 = off)')
    a.add_argument('--plot-n', type=int, default=30, help='plot the N worst patients (0 = no plot)')
    a.add_argument('--plot-ids', nargs='*', help='also plot these brcids')
    a.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return a.parse_args()


def main():
    global NORMALISER
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tols = sorted(set(args.tolerances))
    penalties = []
    for p in args.penalties:
        p = p.lower()
        penalties.append(ep.CONFIG['penalty'] if p == 'config' else None if p == 'none' else float(p))
    penalties = list(dict.fromkeys(penalties))

    overrides = None
    if args.drug_map:
        dm = pd.read_csv(args.drug_map, dtype=str)
        overrides = dict(zip(dm['raw_name'], dm['normalised']))
    NORMALISER = DrugNormaliser(overrides)

    # ---- Load both sources and restrict to common patients ----------------
    gold = load_gold(args.gold, args.gold_dayfirst)
    records = load_input(args.input, args.input_dayfirst, args.keep_status, args.keep_tense)
    records = ep.filter_dates(records, 'date', args.date_from, args.date_to)

    common = sorted(set(gold['patient_id']) & set(records['patient_id']))
    only_gold = gold['patient_id'].nunique() - len(common)
    only_input = records['patient_id'].nunique() - len(common)
    print(f"\nPatients: {len(common):,} in both files | {only_gold:,} only in annotation | "
          f"{only_input:,} only in medication records")
    if not common:
        sys.exit("No common patients - check that brcid values look the same in both files.")
    gold = gold[gold['patient_id'].isin(common)].reset_index(drop=True)
    records = records[records['patient_id'].isin(common)].reset_index(drop=True)
    print(f"  common patients: {len(gold):,} gold episodes, {len(records):,} medication records")

    gold['drug'] = [NORMALISER(x, 'gold') for x in gold['drug_raw']]
    rec_span = records.groupby('patient_id')['date'].agg(r_lo='min', r_hi='max')
    gold = fill_gold_ends(gold, rec_span['r_hi'], args.null_stop)
    windows = common_windows(gold, rec_span)
    print(f"  {len(windows):,} patients have a period covered by both sources (common window)")

    aps, inv = prepare_pipeline_input(records, args)
    has_pred_input = {inv[c] for c in aps['patient_id'].unique()}
    print(f"  {len(has_pred_input):,} of {len(common):,} common patients pass the pipeline's "
          f"filters (others get no predicted episodes and score as all-missed)")

    run_cfg = dict(min_size=args.min_size, kernel=args.kernel, require_dose=args.require_dose,
                   route_suffix=args.route_suffix, date_from=args.date_from, date_to=args.date_to,
                   null_stop=args.null_stop, merge_consecutive=args.merge_consecutive,
                   keep_status=args.keep_status, keep_tense=args.keep_tense)
    summaries = []

    for pen in penalties:
        tag = penalty_tag(pen)
        print(f"\n=== Running episode_pipe with penalty={tag} ===")
        pred = detect_episodes(aps, inv, pen, args.min_size, args.kernel, args.workers)
        pred['drug'] = [NORMALISER(x, 'pred') for x in pred['medication']]
        if args.merge_consecutive:
            pred = merge_consecutive(pred)
        pred.drop(columns=['date', 'end_date'], errors='ignore').to_csv(out / f'predicted_episodes_{tag}.csv', index=False)
        has_pred = set(pred['patient_id'])

        for scope in SCOPES:
            g_s, p_s = apply_scope(gold, scope, windows), apply_scope(pred, scope, windows)
            if scope == 'all':
                patients = sorted(set(g_s['patient_id']))
            else:  # patients with at least one dated gold episode in their common window
                patients = sorted(set(g_s.loc[g_s['dated'], 'patient_id']))
            pp, pairs = evaluate_scope(g_s, p_s, patients, has_pred, tols)
            pp.to_csv(out / f'per_patient_{tag}_{scope}.csv', index=False)
            pairs.to_csv(out / f'episode_pairs_{tag}_{scope}.csv', index=False)

            for subset, mask in [('all_common', np.ones(len(pp), bool)), ('with_prediction', pp['has_prediction'].values)]:
                sub_pp = pp[mask]
                sub_pairs = pairs[pairs['patient_id'].isin(sub_pp['patient_id'])]
                s = dict(penalty=tag, scope=scope, subset=subset)
                s.update(aggregate(sub_pp, sub_pairs, tols, args.bootstrap))
                s.update(run_cfg)
                summaries.append(s)

            if scope == PRIMARY_SCOPE:
                per_drug_table(pairs).to_csv(out / f'per_drug_{tag}.csv', index=False)
                pd.crosstab(pp['first_drug_gold'].fillna('-'), pp['first_drug_pred'].fillna('(none)'),
                            rownames=['gold_first'], colnames=['pred_first']).to_csv(
                    out / f'first_drug_confusion_{tag}.csv')
                if args.plot_n or args.plot_ids:
                    worst = pp.sort_values(['ep_f1_overlap', 'n_gold_dated'], ascending=[True, False])
                    extra = norm_id(pd.Series(args.plot_ids or [], dtype=str)).tolist()
                    ids = list(dict.fromkeys(worst['patient_id'].head(args.plot_n).tolist() + extra))
                    plot_timelines(ids, gold, pred, aps, inv, out / f'timelines_{tag}.html',
                                   f"Gold vs predicted episodes ({tag}, lowest episode F1 first)")

    NORMALISER.report().to_csv(out / 'drug_name_mapping.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'summary.csv', index=False)
    report = make_report(summary, tols, len(common), only_gold, only_input, out)
    (out / 'report.txt').write_text(report, encoding='utf-8')
    print('\n' + report)


def make_report(summary, tols, n_common, only_gold, only_input, out):
    def f(x, kind):
        if isinstance(x, str):
            return x
        if x is None or pd.isna(x):
            return '-'
        return {'int': f"{x:,.0f}", 'pct': f"{x:.1%}", 'num': f"{x:.3f}", 'day': f"{x:.0f}"}[kind]

    rows = [
        ('Patients evaluated', 'n_patients', 'int'),
        ('  ...with any predicted episode', 'n_patients_with_prediction', 'int'),
        ('Gold episodes (dated)', 'n_gold_dated', 'int'),
        ('Predicted episodes', 'n_pred_episodes', 'int'),
        ('Episode count exact match', 'count_exact', 'pct'),
        ('Episode count within +/-1', 'count_within1', 'pct'),
        ('Episode count MAE', 'count_MAE', 'num'),
        ('Episode count bias (pred-gold)', 'count_bias_pred_minus_gold', 'num'),
        ('First drug accuracy', 'first_drug_acc', 'pct'),
        ('  95% CI', 'first_drug_acc_CI95', 'str'),
        ('First episode |start diff| median (days)', 'first_start_absdiff_median', 'day'),
    ] + [(f'First episode start within {t} days', f'first_start_within{t}', 'pct') for t in tols] + [
        ('Drug sequence exact match', 'seq_exact', 'pct'),
        ('Drug sequence normalised edit distance', 'seq_norm_edit_mean', 'num'),
        ('Episode precision (same drug, overlap)', 'ep_overlap_P', 'num'),
        ('Episode recall (same drug, overlap)', 'ep_overlap_R', 'num'),
        ('Episode F1 (same drug, overlap)', 'ep_overlap_F1', 'num'),
        ('  95% CI', 'ep_overlap_F1_CI95', 'str'),
        ('Episode F1 (same drug, IoU >= 0.5)', 'ep_iou50_F1', 'num'),
    ] + [(f'Episode F1 (same drug, start +/-{t} days)', f'ep_start{t}_F1', 'num') for t in tols] + [
        ('Matched |start diff| median (days)', 'matched_start_absdiff_median', 'day'),
        ('Matched |start diff| IQR (days)', 'matched_start_absdiff_IQR', 'str'),
        ('Matched |end diff| median (days, known stops)', 'matched_end_absdiff_median', 'day'),
        ('Day-level drug F1', 'day_F1', 'num'),
        ('  95% CI', 'day_F1_CI95', 'str'),
        ('Day-level exact drug-set agreement', 'day_agreement', 'pct'),
    ]
    lines = ["EVALUATION OF episode_pipe AGAINST HUMAN ANNOTATION", "=" * 64,
             f"Common patients: {n_common:,}  (only in annotation: {only_gold:,}; "
             f"only in records: {only_input:,})", ""]
    w = max(len(r[0]) for r in rows) + 2
    for scope in SCOPES:
        t = summary[(summary['scope'] == scope) & (summary['subset'] == 'all_common')].set_index('penalty')
        desc = ("episodes clipped to the period covered by both sources" if scope == 'common_window'
                else "all episodes, no clipping")
        lines.append(f"Scope: {scope} ({desc})")
        lines.append(' ' * w + ''.join(f"{c:>14}" for c in t.index))
        for label, key, kind in rows:
            if key in t.columns:
                lines.append(f"{label:<{w}}" + ''.join(f"{f(t.at[c, key], kind):>14}" for c in t.index))
        lines.append('')
    lines.append(f"All metrics, incl. the 'with_prediction' patient subset: {out / 'summary.csv'}")
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
