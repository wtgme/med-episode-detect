#!/usr/bin/env python
"""
Merge the clinicians' review exports (Export CSV in timelines_<system>.html)
and summarise them.

    python evaluation/collect_reviews.py                       # evaluation/reviews/*.csv
    python evaluation/collect_reviews.py path/to/a.csv path/to/b.csv

Writes to evaluation/reviews/ (ignored by git, like everything in evaluation/
except the code):
    reviews_merged.csv      every row from every file (the latest save of an
                            episode wins when a reviewer exported more than once)
    review_summary.csv      per source (pipeline / human): how many episodes
                            were judged, and the share correct / dates off /
                            wrong / unsure
and prints the summary, agreement between reviewers on episodes more than one
of them judged, and how many missing episodes were added.
"""
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

REVIEW_DIR = Path(__file__).resolve().parent / 'reviews'
VERDICTS = ['correct', 'dates', 'wrong', 'unsure']
KEY = ['brcid', 'source', 'drug', 'episode', 'start']


def load(paths):
    frames = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, keep_default_na=False, encoding='utf-8-sig')
        d['file'] = Path(p).name
        frames.append(d)
    if not frames:
        sys.exit(f"No review files found (put the exported CSVs in {REVIEW_DIR} or pass them as arguments).")
    d = pd.concat(frames, ignore_index=True)
    # A reviewer may export several times: keep the latest save of each row.
    d = d.sort_values('saved_at').drop_duplicates(['reviewer'] + KEY, keep='last')
    return d.sort_values(['brcid', 'reviewer', 'source', 'start']).reset_index(drop=True)


def summary(d):
    judged = d[d['source'].isin(['pipeline', 'human']) & d['verdict'].isin(VERDICTS)]
    rows = []
    for src, g in judged.groupby('source'):
        r = {'source': src, 'episodes judged': len(g), 'patients': g['brcid'].nunique()}
        for v in VERDICTS:
            r[f'{v} %'] = round(100 * (g['verdict'] == v).mean(), 1)
        rows.append(r)
    return pd.DataFrame(rows)


def agreement(d):
    judged = d[d['verdict'].isin(VERDICTS)]
    lines = []
    for a, b in combinations(sorted(judged['reviewer'].unique()), 2):
        m = judged[judged['reviewer'] == a].merge(judged[judged['reviewer'] == b], on=KEY, suffixes=('_a', '_b'))
        if len(m):
            same = (m['verdict_a'] == m['verdict_b']).mean()
            lines.append(f"  {a} / {b}: {len(m)} episodes judged by both, same verdict {same:.0%}")
    return lines or ["  no episode was judged by more than one reviewer"]


def main():
    paths = sys.argv[1:] or sorted(REVIEW_DIR.glob('episode_review_*.csv'))
    d = load(paths)
    REVIEW_DIR.mkdir(exist_ok=True)
    d.to_csv(REVIEW_DIR / 'reviews_merged.csv', index=False)
    s = summary(d)
    s.to_csv(REVIEW_DIR / 'review_summary.csv', index=False)

    print(f"{len(paths)} file(s), reviewers: {', '.join(sorted(d['reviewer'].unique()))}")
    print(f"patients marked reviewed: {d.loc[d['patient_reviewed'] == 'yes', 'brcid'].nunique()}\n")
    print(s.to_string(index=False) if len(s) else "no episode has a verdict yet")
    print(f"\nmissing episodes added: {(d['source'] == 'missing').sum()}")
    print("agreement between reviewers:")
    print('\n'.join(agreement(d)))
    print(f"\nwritten: {REVIEW_DIR / 'reviews_merged.csv'}, {REVIEW_DIR / 'review_summary.csv'}")


if __name__ == '__main__':
    main()
