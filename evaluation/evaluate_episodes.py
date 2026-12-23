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

All record preprocessing and episode detection is done by episode_pipe.py
(load_data, run_detection, ...), and the timelines are drawn with
so a change to the pipeline is picked up here without editing this file.
This script only adds what the pipeline does not have: reading the annotation,
matching names and episodes, scoring, and the gold-vs-pipeline viewer
(evaluation/viewer.py).
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
import episode_pipe as ep  # noqa: E402  (the algorithm under evaluation)
import viewer  # noqa: E402  (evaluation/viewer.py: the gold-vs-pipeline timeline page)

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


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def norm_id(s):
    """Patient ids as clean strings, so '123', 123 and 123.0 all match."""
    return s.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)


EXCEL_EPOCH = pd.Timestamp('1899-12-30')   # day 0 of Excel's 1900 date system
TZ_SUFFIX = r'\s*(?:UTC|GMT|Z|[+-]\d{2}:?\d{2})$'
ISO_LIKE = r'\d{4}-\d{1,2}-\d{1,2}'


def _parse_text_dates(txt, dayfirst):
    """Parse date strings; per-element fallback when one column mixes formats."""
    if txt.empty:
        return pd.Series(pd.NaT, index=txt.index, dtype='datetime64[ns]')
    with warnings.catch_warnings():
        # pandas warns about format inference / dayfirst; mixed formats are handled here.
        warnings.simplefilter('ignore', UserWarning)
        out = pd.to_datetime(txt, errors='coerce', dayfirst=dayfirst)
        if out.isna().mean() > 0.01:
            try:
                out = pd.to_datetime(txt, errors='coerce', dayfirst=dayfirst, format='mixed')
            except (TypeError, ValueError):   # pandas < 2 has no format='mixed'
                out = pd.Series([pd.to_datetime(x, errors='coerce', dayfirst=dayfirst) for x in txt],
                                index=txt.index)
    return pd.Series(out, index=txt.index)


def parse_gold_dates(s, dayfirst, label):
    """
    Parse the ANNOTATION's dates (the pipeline never reads that file, so this
    is evaluation-only; record dates are parsed by episode_pipe.parse_dates).
    Returns time-zone-naive dates at day resolution.  Handles:
      - plain numbers such as 40283: Excel serial dates (days since 1899-12-30)
      - a trailing time zone ('2010-08-31 00:00:00 UTC'): dropped, keeping the
        calendar date as written
      - ISO dates (YYYY-MM-DD ...): read year-first whatever dayfirst says
      - anything else (e.g. 31/08/2010): read with dayfirst
    """
    txt = s.astype('object').where(s.notna(), None)
    txt = pd.Series(txt, index=s.index).dropna().astype(str).str.strip()
    txt = txt[txt != '']
    out = pd.Series(pd.NaT, index=s.index, dtype='datetime64[ns]')

    is_num = txt.str.fullmatch(r'\d+(?:\.\d+)?')
    serial = pd.to_numeric(txt[is_num], errors='coerce')
    serial = serial[(serial >= 1) & (serial < 2958466)]   # Excel's valid range
    out.loc[serial.index] = EXCEL_EPOCH + pd.to_timedelta(serial.round(), unit='D')

    rest = txt[~is_num].str.replace(TZ_SUFFIX, '', regex=True)
    iso = rest.str.match(ISO_LIKE)
    for part, dfirst in ((rest[iso], False), (rest[~iso], dayfirst)):
        parsed = _parse_text_dates(part, dfirst)
        if len(parsed):
            if getattr(parsed.dt, 'tz', None) is not None:
                parsed = parsed.dt.tz_localize(None)
            out.loc[parsed.index] = parsed.values
    out = out.dt.normalize()

    present = s.index.isin(txt.index)
    bad = present & out.isna()
    kinds = (f"{len(serial):,} Excel serial, {int(iso.sum()):,} ISO, "
             f"{int((~iso).sum()):,} other (dayfirst={dayfirst})")
    print(f"  {label}: {present.sum():,} non-empty ({kinds}), {bad.sum():,} unparseable. "
          f"Examples raw -> parsed:")
    examples = pd.DataFrame({'raw': s[present], 'parsed': out[present].dt.strftime('%Y-%m-%d')})
    for _, r in examples.drop_duplicates('raw').head(4).iterrows():
        print(f"      {r['raw']!s:>24} -> {r['parsed']}")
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
        s = re.sub(r'\s+', ' ', ep.strip_route_suffix(str(raw).strip()).lower())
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
def load_input(path, keep_status=None, keep_tense=None):
    print(f"\nReading medication records: {path}")
    wanted = set(INPUT_COLS) | set(OPTIONAL_INPUT_COLS)
    df = pd.read_csv(path, usecols=lambda c: c.strip() in wanted, dtype=str,
                     keep_default_na=True, low_memory=False)
    df.columns = df.columns.str.strip()
    df['row_id'] = df.index          # row number in the file: links a record to its snippet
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
    # Dates are left as text: episode_pipe.load_data() parses them itself.
    # Show how the pipeline's parser reads them, as a check only.
    raw = df['start_date']
    parsed = ep.parse_dates(raw)
    print(f"  start_date as parsed by episode_pipe.parse_dates(): {raw.notna().sum():,} non-empty, "
          f"{(raw.notna() & parsed.isna()).sum():,} unparseable. Examples raw -> parsed:")
    ex = pd.DataFrame({'raw': raw, 'parsed': parsed}).dropna().drop_duplicates('raw').head(4)
    for _, r in ex.iterrows():
        print(f"      {r['raw']!s:>22} -> {r['parsed']:%Y-%m-%d}")
    out = df.rename(columns=INPUT_COLS)
    for c in ('dose', 'source_table'):
        if c not in out.columns:
            out[c] = np.nan
    keep_cols = [c for c in list(INPUT_COLS.values()) + ['row_id'] if c in out.columns]
    return out[keep_cols]


def load_gold(path, dayfirst, extra_cols=(), optional_cols=()):
    print(f"\nReading human annotation: {path}")
    g = pd.read_csv(path, sep=None, engine='python', dtype=str,
                    na_values=NULL_TOKENS, keep_default_na=True)
    cols = {c.strip().lower(): c for c in g.columns}
    missing = [c for c in list(GOLD_COLS) + list(extra_cols) if c.lower() not in cols]
    extra_cols = list(extra_cols) + [c for c in optional_cols if c and c.lower() in cols and c not in extra_cols]
    if missing:
        sys.exit(f"Annotation file is missing columns {missing}; found {list(g.columns)}")
    g = g[[cols[c.lower()] for c in list(GOLD_COLS) + list(extra_cols)]]
    g.columns = list(GOLD_COLS) + [f'x:{c}' for c in extra_cols]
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
        'start': parse_gold_dates(g['START_DATE'], dayfirst, 'gold START_DATE'),
        'stop': parse_gold_dates(g['STOP_DATE'], dayfirst, 'gold STOP_DATE'),
        **{f'x:{c}': g[f'x:{c}'] for c in extra_cols},
    })
    out.attrs['extra_cols'] = extra_cols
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
def run_pipeline_preprocessing(records, args):
    """episode_pipe.load_data() on the common patients' records (as a DataFrame)."""
    print("\n--- episode_pipe.load_data() ---")
    aps = ep.load_data(records, require_dose=args.require_dose, route_suffix=args.route_suffix,
                       date_from=args.date_from, date_to=args.date_to)
    print("--------------------------------")
    kept = len(aps) / max(len(records), 1)
    if args.require_dose and kept < 0.5:
        print(f"  WARNING: only {kept:.0%} of record rows survive the pipeline's dose / >5-record "
              f"filters. If your `dose` strings have no unit (e.g. '10' not '10mg') or "
              f"`source_table` never starts with '{ep.STRUCTURED_PREFIX}', consider --no-require-dose.")
    return aps


def record_spans(records, args):
    """
    First and last usable record date per patient, before the dose and
    >5-record filters (so patients the pipeline drops still have a span).
    Uses the pipeline's own date parsing and date window.
    """
    d = records[['patient_id', 'date']].assign(date=ep.parse_dates(records['date']))
    d = ep.filter_dates(d, 'date', args.date_from, args.date_to)
    return d.groupby('patient_id')['date'].agg(r_lo='min', r_hi='max').apply(lambda c: c.dt.normalize())


# ---------------------------------------------------------------------------
# Evaluation scopes
# ---------------------------------------------------------------------------
def classify_ends(gold, switch_days=30):
    """
    How each annotated episode ended:
      switch        STOP_DATE recorded and another drug's episode starts within
                    switch_days of it
      stop          STOP_DATE recorded, no switch
      not_recorded  no STOP_DATE
    """
    kind = pd.Series('not_recorded', index=gold.index)
    for _, g in gold[gold['dated']].groupby('patient_id'):
        for i, e in g[g['end_known']].iterrows():
            others = g[(g['drug'] != e['drug']) & g['start'].notna()]
            near = (others['start'] - e['end']).abs() <= pd.Timedelta(days=switch_days)
            kind.at[i] = 'switch' if near.any() else 'stop'
    gold = gold.copy()
    gold['end_kind'] = kind
    known = gold[gold['dated'] & gold['end_known']]
    print(f"  annotated ends: {known['end_kind'].value_counts().to_dict()} "
          f"(switch = another drug starts within {switch_days} days)")
    return gold


def followup_ends(gold, args):
    """
    Per patient: the date annotated follow-up ended, or None when no option is set.
      --followup-end-col COL                     the date in COL
      --followup-start-col COL --followup-months N   the date in COL plus N months
    Dates are read like the other annotation dates (Excel serials, UTC suffixes).
    """
    if args.followup_end_col:
        col, label = args.followup_end_col, f"follow-up end ({args.followup_end_col})"
        d = parse_gold_dates(gold[f'x:{col}'], args.gold_dayfirst, label)
        how = f"the date in {col}"
    elif args.followup_start_col:
        col = args.followup_start_col
        d = parse_gold_dates(gold[f'x:{col}'], args.gold_dayfirst, f"follow-up start ({col})")
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = d + pd.DateOffset(months=args.followup_months)
        how = f"{col} + {args.followup_months} months"
    else:
        return None, None

    ok = d.notna()
    if ok.any() and (d[ok].dt.year < 1990).mean() > 0.5:
        sys.exit(f"Column {col!r} does not look like dates (e.g. {gold.loc[ok, f'x:{col}'].head(3).tolist()}). "
                 f"If it is a flag or a number of months, use --followup-start-col with --followup-months.")
    per = pd.DataFrame({'patient_id': gold['patient_id'], 'cap': d}).dropna()
    n_diff = int((per.groupby('patient_id')['cap'].nunique() > 1).sum())
    if n_diff:
        print(f"  WARNING: {n_diff} patients have more than one follow-up end; using the latest")
    cap = per.groupby('patient_id')['cap'].max()
    n_pat = gold['patient_id'].nunique()
    print(f"  follow-up end = {how}: known for {len(cap):,} of {n_pat:,} patients "
          f"(the rest are not capped). Examples: "
          + ', '.join(f"{p} -> {c:%Y-%m-%d}" for p, c in cap.head(3).items()))
    return cap, how


def common_windows(gold, rec_span, cap=None):
    """
    Per patient: the period covered by BOTH sources =
    [max(first record, first gold start), min(last record, last gold end)],
    ending no later than the annotation's follow-up end when one is given.
    """
    gd = gold[gold['dated']].groupby('patient_id').agg(g_lo=('start', 'min'), g_hi=('end', 'max'))
    w = gd.join(rec_span, how='inner')
    w['lo'] = w[['g_lo', 'r_lo']].max(axis=1)
    w['hi'] = w[['g_hi', 'r_hi']].min(axis=1)
    if cap is not None:
        w['hi'] = w[['hi']].join(cap.rename('cap')).min(axis=1)
    return w[w['lo'] <= w['hi']][['lo', 'hi']]


def gap_baseline(aps, gap_days, min_mentions):
    """
    Simple reference method on the same preprocessed records the pipeline sees:
    each drug's mentions form one episode until there is no mention of that
    drug for more than `gap_days`; episodes with fewer than `min_mentions`
    mentions are dropped.  Drugs are handled independently, so episodes of
    different drugs may overlap.  Same columns as episode_pipe.run_detection().
    """
    d = aps[['patient_id', 'drug_name', 'date']].dropna().sort_values(
        ['patient_id', 'drug_name', 'date'], kind='stable')
    gap = d.groupby(['patient_id', 'drug_name'], sort=False)['date'].diff().dt.days
    new = gap.isna() | (gap > gap_days)
    d = d.assign(ep=new.cumsum().values, gap_in=gap.where(~new))
    eps = d.groupby('ep', sort=False).agg(
        patient_id=('patient_id', 'first'), medication=('drug_name', 'first'),
        date=('date', 'min'), end_date=('date', 'max'), n_mentions=('date', 'size'),
        max_gap_days=('gap_in', 'max'))
    eps = eps[eps['n_mentions'] >= min_mentions].copy()
    eps['max_gap_days'] = eps['max_gap_days'].fillna(0)
    eps = eps.sort_values(['patient_id', 'date', 'medication'])
    eps['order'] = eps.groupby('patient_id').cumcount()
    eps['dose'] = np.nan
    eps['purity'] = np.nan
    return eps[ep.EPISODE_COLUMNS].reset_index(drop=True)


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


def match_start(g, p, tol, by=('start',)):
    """
    One-to-one matching: same drug and |date difference| <= tol days for every
    column in `by` ('start', 'end' or both), minimising the largest difference.
    """
    d = np.max([np.abs(to_days(g[c])[:, None] - to_days(p[c])[None]) for c in by], axis=0)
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
        # First antipsychotic's duration: same first drug, annotated stop recorded
        r['first_dur_gold'] = r['first_dur_pred'] = r['first_end_diff_days'] = np.nan
        if len(g) and len(p) and r['first_drug_match'] and g['end_known'].iloc[0]:
            g0, p0 = g.iloc[0], p.iloc[0]
            r['first_dur_gold'] = (g0['end'] - g0['start']).days
            r['first_dur_pred'] = (p0['end'] - p0['start']).days
            r['first_end_diff_days'] = (p0['end'] - g0['end']).days

        # Episode matching
        mg = mp = np.array([], dtype=int)
        miou = np.array([])
        if len(g) and len(p):
            mg, mp, miou = match_overlap(g, p)
        r['tp_overlap'] = len(mg)
        r['tp_iou50'] = int((miou >= 0.5).sum())
        gk = g[g['end_known']]
        r['n_gold_known_end'] = len(gk)
        for t in tols:
            r[f'tp_start{t}'] = match_start(g, p, t) if len(g) and len(p) else 0
            r[f'tp_end{t}'] = match_start(gk, p, t, by=('end',)) if len(gk) and len(p) else 0
            r[f'tp_startend{t}'] = match_start(gk, p, t, by=('start', 'end')) if len(gk) and len(p) else 0
        r.update(day_level(g, p))
        rows.append(r)

        # Pair table: every gold and every predicted episode appears once
        gi_matched = dict(zip(mg, zip(mp, miou)))
        for gi, ge_ in g.iterrows():
            row = dict(patient_id=pid, gold_order=ge_['order'], gold_drug_raw=ge_['drug_raw'],
                       gold_drug=ge_['drug'], gold_start=ge_['start'], gold_stop_raw=ge_['stop_raw'],
                       gold_end_used=ge_['end'], gold_end_rule=ge_['end_rule'], gold_end_kind=ge_['end_kind'])
            if gi in gi_matched:
                pi, iou = gi_matched[gi]
                pe_ = p.loc[pi]
                row.update(status='matched', pred_order=pe_['order'], pred_medication=pe_['medication'],
                           pred_drug=pe_['drug'], pred_start=pe_['start'], pred_end=pe_['end'], iou=iou,
                           start_diff_days=(pe_['start'] - ge_['start']).days,
                           end_diff_days=(pe_['end'] - ge_['end']).days if ge_['end_known'] else np.nan,
                           end_diff_lastdoc_days=((pe_['end'] - ge_['lastdoc']).days
                                                  if pd.notna(ge_.get('lastdoc')) else np.nan))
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
            'gold_end_used', 'gold_end_rule', 'gold_end_kind', 'pred_order', 'pred_medication', 'pred_drug',
            'pred_start', 'pred_end', 'iou', 'start_diff_days', 'end_diff_days', 'end_diff_lastdoc_days']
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
    for t in tols:   # share of annotated stops the pipeline ends near (same drug, one-to-one)
        nk = s.get('n_gold_known_end', 0)
        m[f'end_recall{t}'] = s.get(f'tp_end{t}', 0) / nk if nk else np.nan
        m[f'startend_recall{t}'] = s.get(f'tp_startend{t}', 0) / nk if nk else np.nan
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
    out['matched_end_absdiff_IQR'] = (f"{ed.abs().quantile(.25):.0f}-{ed.abs().quantile(.75):.0f}" if len(ed) else '')
    out['matched_end_later'] = (ed > 0).mean() if len(ed) else np.nan
    out['matched_end_earlier'] = (ed < 0).mean() if len(ed) else np.nan
    for t in sorted(set(tols) | {180}):
        out[f'matched_end_within{t}'] = (ed.abs() <= t).mean() if len(ed) else np.nan

    T = max(tols)
    for name, x in [('switch', mt.loc[mt['gold_end_kind'] == 'switch', 'end_diff_days']),
                    ('stop', mt.loc[mt['gold_end_kind'] == 'stop', 'end_diff_days']),
                    ('lastdoc', mt['end_diff_lastdoc_days'])]:
        x = x.dropna()
        out[f'matched_end_{name}_n'] = len(x) if len(x) else np.nan
        out[f'matched_end_{name}_absdiff_median'] = x.abs().median()
        out[f'matched_end_{name}_diff_median'] = x.median()
        out[f'matched_end_{name}_within{T}'] = (x.abs() <= T).mean() if len(x) else np.nan
    # First antipsychotic's duration
    fdur = pp[['first_dur_gold', 'first_dur_pred']].dropna()
    dd = fdur['first_dur_pred'] - fdur['first_dur_gold']
    out['first_dur_n'] = len(fdur)
    out['first_dur_absdiff_median'] = dd.abs().median()
    out['first_dur_diff_median'] = dd.median()
    for t in tols:
        out[f'first_dur_within{t}'] = (dd.abs() <= t).mean() if len(dd) else np.nan
    out['first_dur_spearman'] = (spearmanr(fdur['first_dur_gold'], fdur['first_dur_pred'])[0]
                                 if len(fdur) > 2 else np.nan)
    # Patient-level bootstrap CIs
    if n_boot and len(pp) > 1:
        rng = np.random.default_rng(seed)
        keys = BOOT_METRICS + [f'end_recall{max(tols)}']
        boot = {k: [] for k in keys}
        for _ in range(n_boot):
            m = pooled(pp.iloc[rng.integers(0, len(pp), len(pp))], tols)
            for k in keys:
                boot[k].append(m[k])
        for k in keys:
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
def build_viewers(jobs, records, gold, args, out):
    """
    Write one viewer page per penalty (evaluation/viewer.py).  The snippet text
    is read once, only for the patients shown.
    """
    if not jobs:
        return
    ids = sorted({pid for j in jobs for pid in j['ids']})
    rec = records[records['patient_id'].isin(ids)].copy()
    rec['date'] = ep.parse_dates(rec['date']).dt.normalize()
    names = {v: NORMALISER(v, 'records') for v in rec['drug_name'].dropna().unique()}
    rec['drug'] = rec['drug_name'].map(names)
    rec['structured'] = viewer.is_structured(rec['source_table'], args.structured_sources)
    print(f"\nBuilding the viewer for {len(ids):,} patients ...")
    kinds = (rec.assign(source_table=rec['source_table'].fillna('<blank>'))
             .groupby('source_table')['structured'].agg(['size', 'first']).sort_values('size', ascending=False))
    print("  viewer: records by source_table (structured = starts with "
          f"{' / '.join(args.structured_sources) or 'nothing'}; change with --structured-sources):")
    for src, r in kinds.head(15).iterrows():
        print(f"      {src!s:>30}  {r['size']:>9,}  {'structured' if r['first'] else 'clinical text'}")
    snippets = {} if args.no_snippets else viewer.read_snippets(
        args.input, rec['row_id'].tolist(), args.snippet_col, args.snippet_chars)
    built = datetime.now().strftime('%Y-%m-%d %H:%M')
    order = (f"random sample (seed {args.sample_seed})" if args.plot_sample else "lowest episode F1 first")
    pages = []
    for j in jobs:
        payload = viewer.build_payload(j['ids'], rec, gold, j['pred'], snippets)
        sub = (f"{len(j['ids'])} patients, {order} · pipeline <b>{j['tag']}</b> · "
               f"human annotation: {Path(args.gold).name} · built {built}")
        path = out / f"timelines_{j['tag']}.html"
        viewer.write_viewer(path, payload, j['ids'],
                            {'sub': sub, 'snippets': bool(snippets), 'tag': j['tag'], 'built': built})
        pages.append((path, j))
    if args.review_package:
        write_review_package(pages, out, built, order, args)


REVIEWER_README = """Episode review
==============

Open {page} in a web browser (Chrome, Edge or Firefox). It works offline and
needs no installation or password.

1. Type your initials in the Reviewer box.
2. For each patient, check the red bars on the timeline: each is one annotated
   medication episode, left edge = start, right edge = end (dashed = no stop
   date). The algorithm's episodes are hidden at first; tick "show algorithm
   episodes" to compare. Click a dot to read its note.
   - Change dates: drag a red bar's left edge (start) or right edge (end); drag its middle to move it.
   - Add an episode: press "Add episode", then drag along the drug's row from start to end.
   - Split an episode: press "Add episode", then click inside the bar where the new episode starts.
   - Remove an episode: "remove" in the list under the plot.
   - Exact dates: type them in the list under the plot.
   "How to review" on the page explains each step.
3. When a patient is done, tick "I have reviewed this patient".
4. Press "Export CSV" regularly and when you finish, and put the downloaded
   episode_review_<initials>_<date>.csv file in the returned/ folder.
   Your work is also kept in your browser; "Import CSV" continues from an
   exported file, for example on another computer.

This page contains patient identifiers and clinical text. Keep it, and the
exported files, inside the secure environment.

Page built {built}: {n} patients, {order}.  The list is in patients.csv.
"""


def write_review_package(pages, out, built, order, args):
    """
    A folder (and a zip of it) to put in a shared folder for reviewers: the page,
    instructions, the list of patients it contains, and returned/ for their exports.
    """
    stamp = built.replace(' ', '_').replace(':', '')
    for path, j in pages:
        pkg = out / f"review_package_{j['tag']}_{stamp}"
        (pkg / 'returned').mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, pkg / path.name)
        pd.DataFrame({'brcid': j['ids']}).to_csv(pkg / 'patients.csv', index=False)
        (pkg / 'HOW_TO_REVIEW.txt').write_text(
            REVIEWER_README.format(page=path.name, built=built, n=len(j['ids']), order=order), encoding='utf-8')
        zip_path = shutil.make_archive(str(pkg), 'zip', root_dir=out, base_dir=pkg.name)
        print(f"  review package: {pkg}/ and {Path(zip_path).name}")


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
    a.add_argument('--variants', nargs='+', default=[f"{ep.CONFIG['encoding']}:{ep.CONFIG['kernel']}"],
                   help="pipeline variants as ENCODING:KERNEL, e.g. ordinal:rbf onehot:rbf onehot:l2; "
                        "each is run with every penalty (default from episode_pipe CONFIG)")
    a.add_argument('--dev-frac', type=float, default=0.0,
                   help='split the scored patients into a development part of this size (e.g. 0.5) and a '
                        'test part: the penalty is chosen on development and reported on test (0 = off)')
    a.add_argument('--split-seed', default='dev-test-v1', help='changes which patients fall in each part')
    a.add_argument('--select-metric', default='ep_overlap_F1',
                   help='summary.csv metric maximised on the development part (default ep_overlap_F1)')
    a.add_argument('--require-dose', action=argparse.BooleanOptionalAction, default=ep.CONFIG['require_dose'],
                   help="pipeline dose filter (default from episode_pipe CONFIG)")
    a.add_argument('--route-suffix', action=argparse.BooleanOptionalAction, default=ep.CONFIG['route_suffix'])
    a.add_argument('--date-from', default=ep.CONFIG['date_from'])
    a.add_argument('--date-to', default=ep.CONFIG['date_to'])
    a.add_argument('--keep-status', nargs='*', help='keep only these `status` values (default: all)')
    a.add_argument('--keep-tense', nargs='*', help='keep only these `tense` values (default: all)')
    a.add_argument('--gold-dayfirst', action=argparse.BooleanOptionalAction, default=True,
                   help='parse ambiguous gold dates as DD/MM/YYYY (default on)')
    a.add_argument('--baseline-gaps', nargs='*', type=int, default=[90],
                   help='gap baseline(s) to score alongside the pipeline: a drug\'s mentions form one '
                        'episode until a gap of more than G days (default 90; give no value to skip)')
    a.add_argument('--baseline-min-mentions', type=int, default=2,
                   help='gap baseline: drop episodes with fewer mentions (default 2)')
    a.add_argument('--followup-end-col',
                   help='annotation column holding the date annotated follow-up ended (e.g. month_24_cap); '
                        'caps the scored period and NULL stops')
    a.add_argument('--followup-start-col',
                   help='annotation column holding the follow-up start date (e.g. accepted_date); '
                        'use with --followup-months')
    a.add_argument('--followup-months', type=int, help='follow-up length in months after --followup-start-col')
    a.add_argument('--gold-lastdoc-col', default='DRUG_LASTDOCUMENTDATE',
                   help="annotation column with the drug's last document date; pipeline ends are also "
                        "compared with it when the file has it ('' to skip)")
    a.add_argument('--null-stop', choices=['next_start', 'censor'], default='next_start',
                   help='how a NULL STOP_DATE is filled for overlap metrics (see README)')
    a.add_argument('--drug-map', help='optional CSV with columns raw_name,normalised to override name mapping')
    a.add_argument('--tolerances', nargs='+', type=int, default=[30, 90],
                   help='start-date tolerances in days for episode matching')
    a.add_argument('--bootstrap', type=int, default=1000, help='patient bootstrap resamples for CIs (0 = off)')
    a.add_argument('--plot-n', type=int, default=50,
                   help='viewer: the N patients with the lowest episode F1 (0 = no viewer)')
    a.add_argument('--plot-ids', nargs='*', help='viewer: also these brcids')
    a.add_argument('--plot-sample', type=int, default=0,
                   help='viewer: a random sample of N scored patients instead of the lowest-F1 ones '
                        '(an unbiased set for clinicians to review)')
    a.add_argument('--sample-seed', type=int, default=0, help='viewer: seed for --plot-sample')
    a.add_argument('--review-package', action='store_true',
                   help='viewer: also write a folder and zip for reviewers (page, instructions, patient list)')
    a.add_argument('--plot-all', action='store_true',
                   help='viewer: every scored patient (large page; consider --no-snippets)')
    a.add_argument('--no-snippets', action='store_true', help='viewer: leave the snippet text out')
    a.add_argument('--structured-sources', nargs='*', default=[ep.STRUCTURED_PREFIX],
                   help="viewer: source_table values (prefixes, any case) that are structured records rather "
                        f"than mentions in clinical text; default: {ep.STRUCTURED_PREFIX}, as in the pipeline")
    a.add_argument('--snippet-col', default='snippet', help='viewer: column holding the snippet text')
    a.add_argument('--snippet-chars', type=int, default=1500, help='viewer: characters kept per snippet')
    a.add_argument('--workers', type=int, default=None,
                   help='worker processes for episode_pipe.run_detection (default: cores - 1)')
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
    baseline_gaps = list(dict.fromkeys(args.baseline_gaps or []))
    variants = []
    for v in dict.fromkeys(args.variants):
        enc, _, kernel = v.partition(':')
        if enc not in ('ordinal', 'onehot') or not kernel:
            sys.exit(f"--variants takes ENCODING:KERNEL with ENCODING ordinal or onehot, e.g. onehot:l2 (got {v!r})")
        variants.append((enc, kernel))
    if not 0 <= args.dev_frac < 1:
        sys.exit("--dev-frac must be at least 0 and below 1")
    if args.followup_end_col and (args.followup_start_col or args.followup_months):
        sys.exit("Use either --followup-end-col, or --followup-start-col with --followup-months, not both.")
    if bool(args.followup_start_col) != (args.followup_months is not None):
        sys.exit("--followup-start-col and --followup-months go together.")
    extra_cols = [c for c in (args.followup_end_col, args.followup_start_col) if c]

    overrides = None
    if args.drug_map:
        dm = pd.read_csv(args.drug_map, dtype=str)
        overrides = dict(zip(dm['raw_name'], dm['normalised']))
    NORMALISER = DrugNormaliser(overrides)

    # ---- Load both sources and restrict to common patients ----------------
    gold = load_gold(args.gold, args.gold_dayfirst, extra_cols, optional_cols=[args.gold_lastdoc_col])
    records = load_input(args.input, args.keep_status, args.keep_tense)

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
    rec_span = record_spans(records, args)
    cap, cap_how = followup_ends(gold, args)
    censor = rec_span['r_hi']
    if cap is not None:   # an episode still ongoing is known only up to the end of follow-up
        censor = pd.concat([censor, cap.rename('cap')], axis=1).min(axis=1)
    gold = fill_gold_ends(gold, censor, args.null_stop)
    gold = classify_ends(gold)
    ld = args.gold_lastdoc_col
    if ld and f'x:{ld}' in gold.columns:
        gold['lastdoc'] = parse_gold_dates(gold[f'x:{ld}'], args.gold_dayfirst, f'gold {ld}')
    else:
        gold['lastdoc'] = pd.NaT
    windows = common_windows(gold, rec_span, cap)
    print(f"  {len(windows):,} patients have a period covered by both sources (common window)")

    aps = run_pipeline_preprocessing(records, args)
    records['used'] = records['row_id'].isin(set(aps['row_id']))
    print(f"  {aps['patient_id'].nunique():,} of {len(common):,} common patients pass the pipeline's "
          f"filters (others get no predicted episodes and score as all-missed)")

    run_cfg = dict(min_size=args.min_size, require_dose=args.require_dose,
                   route_suffix=args.route_suffix, date_from=args.date_from, date_to=args.date_to,
                   null_stop=args.null_stop, followup_end=cap_how,
                   baseline_min_mentions=args.baseline_min_mentions,
                   keep_status=args.keep_status, keep_tense=args.keep_tense,
                   dev_frac=args.dev_frac, split_seed=args.split_seed if args.dev_frac else '')
    summaries, viewer_jobs = [], []

    def is_dev(pid):
        """Fixed development / test assignment: the same patients every run with the same seed."""
        h = hashlib.sha1(f"{args.split_seed}|{pid}".encode()).hexdigest()
        return int(h[:12], 16) / 16 ** 12 < args.dev_frac

    systems = ([('pipeline', (pen, enc, kernel)) for enc, kernel in variants for pen in penalties]
               + [('baseline', (g,)) for g in baseline_gaps])
    for kind, param in systems:
        if kind == 'pipeline':
            pen, enc, kernel = param
            tag = penalty_tag(pen) + ('' if (enc, kernel) == ('ordinal', 'rbf') else f'_{enc}_{kernel}')
            print(f"\n=== Running episode_pipe: penalty={penalty_tag(pen)}, encoding={enc}, kernel={kernel} ===")
            pred, _, _ = ep.run_detection(aps, penalty=pen, min_size=args.min_size, kernel=kernel,
                                          workers=args.workers, encoding=enc)
        else:
            tag = f'baseline_gap{param[0]}'
            print(f"\n=== Gap baseline: new episode after more than {param[0]} days without a mention ===")
            pred = gap_baseline(aps, param[0], args.baseline_min_mentions)
        pred = pred.sort_values(['patient_id', 'order']).reset_index(drop=True)
        pred.to_csv(out / f'predicted_episodes_{tag}.csv', index=False)
        pred['start'] = pd.to_datetime(pred['date']).dt.normalize()
        pred['end'] = pd.to_datetime(pred['end_date']).dt.normalize()
        pred['drug'] = [NORMALISER(x, 'pred') for x in pred['medication']]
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

            subsets = [('all_common', np.ones(len(pp), bool)), ('with_prediction', pp['has_prediction'].values)]
            if args.dev_frac and scope == PRIMARY_SCOPE:
                dev = pp['patient_id'].map(is_dev).values
                subsets += [('dev', dev), ('test', ~dev)]
            for subset, mask in subsets:
                sub_pp = pp[mask]
                sub_pairs = pairs[pairs['patient_id'].isin(sub_pp['patient_id'])]
                s = dict(system=tag, kind=kind, penalty=penalty_tag(param[0]) if kind == 'pipeline' else '',
                         encoding=param[1] if kind == 'pipeline' else '',
                         kernel=param[2] if kind == 'pipeline' else '',
                         scope=scope, subset=subset)
                s.update(aggregate(sub_pp, sub_pairs, tols, args.bootstrap))
                s.update(run_cfg)
                summaries.append(s)

            if scope == PRIMARY_SCOPE:
                per_drug_table(pairs).to_csv(out / f'per_drug_{tag}.csv', index=False)
                pd.crosstab(pp['first_drug_gold'].fillna('-'), pp['first_drug_pred'].fillna('(none)'),
                            rownames=['gold_first'], colnames=['pred_first']).to_csv(
                    out / f'first_drug_confusion_{tag}.csv')
                if kind == 'pipeline' and (args.plot_n or args.plot_ids or args.plot_all or args.plot_sample):
                    if args.plot_sample:   # the same patients for every system with the same seed
                        pool = sorted(pp['patient_id'])
                        rng = np.random.default_rng(args.sample_seed)
                        chosen = rng.choice(pool, size=min(args.plot_sample, len(pool)), replace=False)
                        picked = sorted(chosen.tolist())
                    else:
                        worst = pp.sort_values(['ep_f1_overlap', 'n_gold_dated'], ascending=[True, False])
                        n = len(worst) if args.plot_all else args.plot_n
                        picked = worst['patient_id'].head(n).tolist()
                    extra = [i for i in norm_id(pd.Series(args.plot_ids or [], dtype=str)).tolist()
                             if i in set(common)]
                    ids = list(dict.fromkeys(picked + extra))
                    viewer_jobs.append(dict(tag=tag, ids=ids, pred=pred))

    build_viewers(viewer_jobs, records, gold, args, out)
    NORMALISER.report().to_csv(out / 'drug_name_mapping.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'summary.csv', index=False)
    report = make_report(summary, tols, len(common), only_gold, only_input, out, cap_how,
                         baseline_gaps, args.baseline_min_mentions, args.select_metric)
    (out / 'report.txt').write_text(report, encoding='utf-8')
    print('\n' + report)


def make_report(summary, tols, n_common, only_gold, only_input, out, cap_how=None,
                baseline_gaps=(), baseline_min=2, select_metric='ep_overlap_F1'):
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
        ('Day-level drug F1', 'day_F1', 'num'),
        ('  95% CI', 'day_F1_CI95', 'str'),
        ('Day-level exact drug-set agreement', 'day_agreement', 'pct'),
        ('END OF EPISODE (annotated STOP_DATE recorded)', None, 'head'),
        ('Matched episodes with a recorded stop', 'matched_end_n_known', 'int'),
        ('  |end diff| median (days)', 'matched_end_absdiff_median', 'day'),
        ('  |end diff| IQR (days)', 'matched_end_absdiff_IQR', 'str'),
        ('  end diff, signed median (pipeline - annotation)', 'matched_end_diff_median', 'day'),
        ('  pipeline ends later than the annotation', 'matched_end_later', 'pct'),
        ('  pipeline ends earlier than the annotation', 'matched_end_earlier', 'pct'),
    ] + [(f'  end within {t} days', f'matched_end_within{t}', 'pct') for t in sorted(set(tols) | {180})] + [
    ] + [row for name, desc in [('switch', 'Annotation ended at a switch'),
                                ('stop', 'Annotation ended at a stop (no switch)'),
                                ('lastdoc', 'Compared with DRUG_LASTDOCUMENTDATE instead')]
         for row in [(desc, f'matched_end_{name}_n', 'int'),
                     ('  |end diff| median (days)', f'matched_end_{name}_absdiff_median', 'day'),
                     ('  end diff, signed median', f'matched_end_{name}_diff_median', 'day'),
                     (f'  end within {max(tols)} days', f'matched_end_{name}_within{max(tols)}', 'pct')]] + [(f'Annotated stops found, end within +/-{t} days', f'end_recall{t}', 'pct') for t in tols] + [
        ('  95% CI', f'end_recall{max(tols)}_CI95', 'str'),
    ] + [(f'Annotated episodes found, start and end within +/-{t} days', f'startend_recall{t}', 'pct')
         for t in tols] + [
        ('FIRST ANTIPSYCHOTIC DURATION (same first drug, stop recorded)', None, 'head'),
        ('  patients', 'first_dur_n', 'int'),
        ('  |duration diff| median (days)', 'first_dur_absdiff_median', 'day'),
        ('  duration diff, signed median (pipeline - annotation)', 'first_dur_diff_median', 'day'),
    ] + [(f'  duration within {t} days', f'first_dur_within{t}', 'pct') for t in tols] + [
        ('  Spearman correlation of durations', 'first_dur_spearman', 'num'),
    ]
    lines = ["EVALUATION OF episode_pipe AGAINST HUMAN ANNOTATION", "=" * 64,
             f"Common patients: {n_common:,}  (only in annotation: {only_gold:,}; "
             f"only in records: {only_input:,})"]
    if cap_how:
        lines.append(f"Scored period ends at the annotation's follow-up end: {cap_how}")
    if baseline_gaps:
        lines.append("baseline_gapG = reference method, not the pipeline: each drug's mentions form one "
                     f"episode until a gap of more than G days (episodes need >= {baseline_min} mentions)")
    lines.append('')
    w = max(len(r[0]) for r in rows) + 2
    cw = max([17] + [len(str(c)) + 2 for c in summary['system'].unique()])
    for scope in SCOPES:
        t = summary[(summary['scope'] == scope) & (summary['subset'] == 'all_common')].set_index('system')
        desc = ("episodes clipped to the period covered by both sources" if scope == 'common_window'
                else "all episodes, no clipping")
        lines.append(f"Scope: {scope} ({desc})")
        lines.append(' ' * w + ''.join(f"{c:>{cw}}" for c in t.index))
        for label, key, kind in rows:
            if kind == 'head':
                lines.append(label)
            elif key in t.columns and t[key].notna().any():
                lines.append(f"{label:<{w}}" + ''.join(f"{f(t.at[c, key], kind):>{cw}}" for c in t.index))
        lines.append('')
    if (summary['subset'] == 'dev').any():
        lines += selection_report(summary, select_metric, f)
    lines.append(f"All metrics, incl. the 'with_prediction' patient subset: {out / 'summary.csv'}")
    return '\n'.join(lines)


def selection_report(summary, metric, f):
    """
    Penalty chosen on the development patients, scored on the test patients
    (headline scope): per pipeline variant, and overall.
    """
    d = summary[(summary['scope'] == PRIMARY_SCOPE) & summary['subset'].isin(['dev', 'test'])]
    if metric not in d.columns:
        return [f"(--select-metric {metric!r} is not a summary.csv column; no selection made)", '']
    dev = d[d['subset'] == 'dev'].set_index('system')
    test = d[d['subset'] == 'test'].set_index('system')
    pipe = dev[dev['kind'] == 'pipeline']
    lines = [f"Penalty chosen on the development patients (n={int(dev['n_patients'].iloc[0]):,}) by {metric}, "
             f"scored on the test patients (n={int(test['n_patients'].iloc[0]):,}); scope {PRIMARY_SCOPE}"]
    cols = [('dev ' + metric, None), ('test ' + metric, metric), ('test 95% CI', f'{metric}_CI95'),
            ('test P', 'ep_overlap_P'), ('test R', 'ep_overlap_R'), ('test first drug', 'first_drug_acc')]
    head = f"{'variant':<16}{'chosen':>22}" + ''.join(f"{c:>{max(14, len(c) + 2)}}" for c, _ in cols)
    lines.append(head)

    def row(label, system):
        out = f"{label:<16}{system:>22}"
        for c, key in cols:
            w = max(14, len(c) + 2)
            if key is None:
                v = f(dev.at[system, metric], 'num')
            elif key in test.columns:
                v = f(test.at[system, key], 'pct' if key == 'first_drug_acc' else 'str' if key.endswith('CI95') else 'num')
            else:
                v = '-'
            out += f"{v:>{w}}"
        return out

    for (enc, kernel), g in pipe.groupby(['encoding', 'kernel'], sort=False):
        lines.append(row(f"{enc}:{kernel}", g[metric].astype(float).idxmax()))
    best = pipe[metric].astype(float).idxmax()
    lines.append(row('best overall', best))
    for system in dev.index[dev['kind'] == 'baseline']:
        lines.append(row('baseline', system))
    lines += ["Report the test-part numbers for the chosen system; the development part was used to choose it.", '']
    return lines


if __name__ == '__main__':
    main()
