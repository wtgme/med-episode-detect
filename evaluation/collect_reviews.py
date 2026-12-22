#!/usr/bin/env python
"""
Merge the clinicians' review exports (Export CSV in timelines_<system>.html)
and turn them into a corrected annotation.

    python evaluation/collect_reviews.py                       # evaluation/reviews/*.csv
    python evaluation/collect_reviews.py path/to/a.csv path/to/b.csv ...

Each export holds every patient that browser reviewed, so files can come from
different review pages (e.g. different random samples).  For each reviewer and
patient the latest saved version is used.

Writes to evaluation/reviews/ (ignored by git, like everything in evaluation/
except the code):
    reviews_merged.csv        the rows used, from every file
    corrected_annotation.csv  the reviewed patients' episodes in the annotation's
                              format (brcid, DRUG_ORDER, DRUG, START_DATE,
                              STOP_DATE; NULL where no stop is recorded), one
                              reviewer per patient -- usable as --gold
and prints what changed: original episodes kept, moved or removed, episodes
added, how far boundaries moved, and agreement between reviewers.
"""
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

REVIEW_DIR = Path(__file__).resolve().parent / 'reviews'
ORIG = ['brcid', 'drug', 'original_episode', 'original_start']


def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        if 'change' not in d.columns:
            print(f"  skipping {p}: not an export from the review page")
            continue
        d['file'] = Path(p).name
        frames.append(d)
    if not frames:
        sys.exit(f"No review files found (put the exported CSVs in {REVIEW_DIR} or pass them as arguments).")
    d = pd.concat(frames, ignore_index=True)
    # Per reviewer and patient, keep the rows of the file with the latest save of that patient.
    last = d.groupby(['reviewer', 'brcid', 'file'])['saved_at'].max().reset_index()
    last = last.sort_values('saved_at').drop_duplicates(['reviewer', 'brcid'], keep='last')
    return d.merge(last[['reviewer', 'brcid', 'file']], on=['reviewer', 'brcid', 'file'])


def days(a, b):
    return (pd.to_datetime(b, errors='coerce') - pd.to_datetime(a, errors='coerce')).dt.days


def summary(d):
    rev = d[d['patient_reviewed'] == 'yes']
    orig = rev[rev['original_episode'] != '']
    lines = [f"patients reviewed: {rev['brcid'].nunique()} (by {rev['reviewer'].nunique()} reviewer(s))"]
    if len(orig):
        counts = orig['change'].value_counts()
        n = len(orig)
        lines.append(f"original annotated episodes: {n}")
        for c in ('unchanged', 'changed', 'removed'):
            lines.append(f"  {c:10s} {counts.get(c, 0):5d}  ({100 * counts.get(c, 0) / n:.1f}%)")
        ch = orig[orig['change'] == 'changed']
        if len(ch):
            ds, de = days(ch['original_start'], ch['start']).abs(), days(ch['original_end'], ch['end']).abs()
            lines.append(f"  moved boundaries: start median {ds.median():.0f} days, end median {de.median():.0f} days")
    lines.append(f"episodes added: {(rev['change'] == 'added').sum()}")
    return lines


def agreement(d):
    rev = d[(d['patient_reviewed'] == 'yes') & (d['original_episode'] != '')]
    lines = []
    for a, b in combinations(sorted(rev['reviewer'].unique()), 2):
        m = rev[rev['reviewer'] == a].merge(rev[rev['reviewer'] == b], on=ORIG, suffixes=('_a', '_b'))
        if len(m):
            same = (m['change_a'] == m['change_b']).mean()
            lines.append(f"  {a} / {b}: {m['brcid'].nunique()} patients, {len(m)} original episodes, "
                         f"same decision (unchanged / changed / removed) {same:.0%}")
    return lines or ["  no patient was reviewed by more than one reviewer"]


def corrected(d):
    rev = d[(d['patient_reviewed'] == 'yes') & ~d['change'].isin(['removed', 'none'])]
    first = rev.groupby('brcid')['reviewer'].min()            # one reviewer per patient
    rev = rev[rev['reviewer'] == rev['brcid'].map(first)].copy()
    rev = rev.sort_values(['brcid', 'start', 'drug'])
    rev['DRUG_ORDER'] = rev.groupby('brcid').cumcount() + 1
    out = pd.DataFrame({
        'brcid': rev['brcid'], 'DRUG_ORDER': rev['DRUG_ORDER'], 'DRUG': rev['drug'],
        'START_DATE': rev['start'],
        'STOP_DATE': rev['end'].where(rev['end_recorded'] == 'yes', 'NULL'),
        'reviewer': rev['reviewer'], 'change': rev['change'],
    })
    n_multi = int((d[d['patient_reviewed'] == 'yes'].groupby('brcid')['reviewer'].nunique() > 1).sum())
    return out, n_multi


def main():
    paths = sys.argv[1:] or sorted(REVIEW_DIR.glob('episode_review_*.csv'))
    d = load(paths)
    REVIEW_DIR.mkdir(exist_ok=True)
    d.drop(columns='file').to_csv(REVIEW_DIR / 'reviews_merged.csv', index=False)
    corr, n_multi = corrected(d)
    corr.to_csv(REVIEW_DIR / 'corrected_annotation.csv', index=False)

    print(f"{len(paths)} file(s), reviewers: {', '.join(sorted(d['reviewer'].unique()))}\n")
    print('\n'.join(summary(d)))
    print("\nagreement between reviewers:")
    print('\n'.join(agreement(d)))
    print(f"\ncorrected annotation: {corr['brcid'].nunique()} patients, {len(corr)} episodes"
          + (f" ({n_multi} patients reviewed by several reviewers: the first reviewer's version is used)"
             if n_multi else ""))
    print(f"written: {REVIEW_DIR / 'reviews_merged.csv'}, {REVIEW_DIR / 'corrected_annotation.csv'}")
    print("To score the pipeline against it:  python evaluation/evaluate_episodes.py "
          f"--gold {REVIEW_DIR / 'corrected_annotation.csv'}")


if __name__ == '__main__':
    main()
