"""
Detect antipsychotic medication episodes from structured prescription records.

Uses PELT (Pruned Exact Linear Time) change-point detection to segment each
patient's prescription history into discrete medication episodes, then
identifies concurrent / transitional polypharmacy periods.

Input : data/antipsychotic_prescriptions.csv  (one row per prescription)
        Required columns: patient_id, drug_name, date, dose, source_table.
        Optional: dose_value_float + dose_unit (structured dose fallback),
                  Depot (0 oral, 1 LAI; only needed for route_suffix).
Output: results/episodes.csv              (one row per episode, with
                                           confidence metrics)
        results/episodes_sequences.csv
        results/episodes_polypharmacy.csv
"""
# pip install ruptures tqdm pandas numpy
import multiprocessing
import os
import ruptures as rpt
import pandas as pd
import numpy as np
from tqdm import tqdm


DATA_FILE = 'data/antipsychotic_prescriptions.csv'
RESULTS_DIR = 'results'


# ---------------------------------------------------------------------------
# Tunable parameters
# ---------------------------------------------------------------------------
# Adjust these to control change-point detection sensitivity for every patient.
CONFIG = {
    # PELT penalty controlling episode granularity (higher → fewer episodes).
    #   None   → adaptive BIC-style penalty log(n), computed per patient so it
    #            scales with the length of that patient's prescription history.
    #   number → one fixed penalty applied to every patient (e.g. 7).
    'penalty': None,

    # Minimum number of prescriptions per episode segment (PELT min_size).
    'min_size': 2,

    # PELT cost model ('rbf', 'l2', ...).
    'kernel': 'rbf',

    # How drugs are turned into the signal PELT segments.
    #   'ordinal' → one integer per drug, in order of first appearance.  With
    #               the rbf kernel, drugs with nearby codes look similar (e.g.
    #               codes 1 and 2 ~0.9), so how detectable a switch is depends
    #               on the arbitrary code order.
    #   'onehot'  → one column per drug: every pair of drugs is equally
    #               different.
    'encoding': 'ordinal',

    # Short episodes at a segment's edge.  PELT needs roughly log(n) / (cost
    # per mention) mentions before a split pays for its penalty, so a short
    # episode next to a long one (e.g. a 5-mention first drug before years of
    # another) is absorbed into the long one.  When N > 0, a block of at least
    # N mentions of another drug before the dominant drug's first mention (or
    # after its last) in a segment becomes an episode of its own, unless it is
    # the drug of the neighbouring segment.  0 = off.
    'edge_min_mentions': 0,

    # Dose filter for rows outside the supplementary source.
    #   True  → keep such a row only when a numeric dose was parsed.
    #   False → keep every row.
    # Supplementary rows are kept either way.
    'require_dose': True,

    # True → append the route from the `Depot` column (0 → "_Oral",
    # 1 → "_LAI") so oral and long-acting injectable forms of one drug are
    # segmented as different medications.
    'route_suffix': False,

    # Optional 'YYYY-MM-DD' bounds (inclusive whole days).  Records outside
    # are dropped before segmentation, e.g. back-dated legacy notes or
    # mis-parsed future dates such as 2100 that would extend an episode.
    # Rows with an unparseable date are always dropped, bounds or not.
    'date_from': None,
    'date_to': None,
}


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Supplementary source: rows lack a structured dose field, so they are exempt
# from the dose filter and excluded from dose averaging.
STRUCTURED_PREFIX = 'supplementary'

# Every dose is reported in mg; each mass unit carries its factor to mg.
# `dose_value_float` may hold a pack or tablet count ("14 Tablet" -> 14), so it
# is only trusted as a dose when `dose_unit` is one of these.
UNIT_TO_MG = {
    'mg': 1.0, 'mgs': 1.0, 'milligram': 1.0, 'milligrams': 1.0,
    'g': 1000.0, 'gm': 1000.0, 'gms': 1000.0, 'gram': 1000.0, 'grams': 1000.0,
    'mcg': 0.001, 'mcgs': 0.001, 'microgram': 0.001, 'micrograms': 0.001,
}

# Free-text dose: a number followed by a word starting with m, n or g.  Same
# match positions as the original r'(\d+\.?\d* *)[mng]'; the unit word is
# captured only so g and mcg can be scaled to mg.  Words not in UNIT_TO_MG
# ("ml", "nocte", ...) keep factor 1, as before.
DOSE_PATTERN = r'(\d+\.?\d*) *([mng]\w*)'

# Depot column -> route label used when route_suffix=True.
ROUTE_LABELS = {0: 'Oral', 1: 'LAI'}

# Brand names normalised to the generic drug name (after lower-casing).
BRAND_TO_GENERIC = {'piportil': 'pipotiazine'}


# Per-patient work reads this module-level frame instead of pickling a copy of
# it with every task.  Set in __main__ and by _worker_init in each worker.
aps = None


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------
def parse_dates(dates):
    """
    Parse record dates the way the pipeline does: anything unparseable
    becomes NaT (and is dropped later by filter_dates).
    """
    return pd.to_datetime(dates, errors='coerce')


def filter_dates(df, date_col, date_from=None, date_to=None):
    """
    Drop rows with an unparseable date (NaT), then rows outside
    [date_from, date_to].  Both bounds are optional inclusive whole days, so
    date_to='2024-12-31' keeps a record timed 2024-12-31 15:00.

    NaT rows are always dropped: they sort to the end of each patient's
    timeline and would otherwise become the last episode's end date.  They are
    counted separately so the report does not pass them off as early or late
    records.
    """
    dates = df[date_col]
    no_date = dates.isna()
    too_early = (dates < pd.Timestamp(date_from)) if date_from is not None else pd.Series(False, index=df.index)
    too_late = (dates >= pd.Timestamp(date_to) + pd.Timedelta(days=1)) if date_to is not None else pd.Series(False, index=df.index)
    drop = no_date | too_early | too_late
    if drop.any():
        print(f"date window {date_from or '-'} .. {date_to or '-'}: dropped "
              f"{too_early.sum():,} earlier, {too_late.sum():,} later, "
              f"{no_date.sum():,} unparseable-date rows; {(~drop).sum():,} kept")
    return df[~drop]


def parse_dose_mg(df):
    """
    Numeric dose in mg for every row, NaN where none can be trusted.

    The `dose` string is parsed first ("600mg").  If `dose_value_float` and
    `dose_unit` columns exist, a row with no parsed dose falls back to
    `dose_value_float` when `dose_unit` names a mass unit.  g and mcg are
    converted to mg.
    """
    m = df['dose'].astype(str).str.lower().str.extract(DOSE_PATTERN)
    factor = m[1].map(UNIT_TO_MG).fillna(1.0)
    dose_mg = pd.to_numeric(m[0], errors='coerce') * factor

    if {'dose_value_float', 'dose_unit'} <= set(df.columns):
        unit = df['dose_unit'].astype(str).str.lower().str.strip()
        fallback = pd.to_numeric(df['dose_value_float'], errors='coerce') * unit.map(UNIT_TO_MG)
        dose_mg = dose_mg.fillna(fallback)  # non-mass unit -> NaN factor -> stays NaN
    return dose_mg


def add_route_suffix(df, name_col, depot_col='Depot'):
    """
    Append _Oral / _LAI to `name_col` from the Depot flag (0 oral, 1 LAI).

    Depot is coerced to a number first so "0"/"1" strings and 0.0/1.0 floats
    map correctly.  Rows with any other value (blank, 2, ...) have no known
    route; they are reported and dropped rather than left with a NaN name.
    """
    if depot_col not in df.columns:
        raise ValueError(f"route_suffix=True needs a `{depot_col}` column (0 oral, 1 LAI)")
    route = pd.to_numeric(df[depot_col], errors='coerce').map(ROUTE_LABELS)
    bad = route.isna()
    if bad.any():
        print(f"  route suffix: dropped {bad.sum():,} rows with unrecognised {depot_col} "
              f"values {sorted(df.loc[bad, depot_col].astype(str).unique())[:10]}")
    df = df[~bad].copy()
    df[name_col] = df[name_col] + '_' + route[~bad]
    print(f"route suffix on: {df[name_col].nunique()} drug-route medications")
    return df


def strip_route_suffix(name):
    """
    Inverse of add_route_suffix: 'olanzapine_LAI' -> 'olanzapine'.
    Names without a route suffix are returned unchanged.
    """
    for label in ROUTE_LABELS.values():
        suffix = '_' + label
        if isinstance(name, str) and name.lower().endswith(suffix.lower()):
            return name[:-len(suffix)]
    return name


# ---------------------------------------------------------------------------
# Load and preprocess antipsychotic prescription data
# ---------------------------------------------------------------------------
def load_data(data_file, require_dose=True, route_suffix=False, date_from=None, date_to=None):
    """
    Read the prescription records and apply preprocessing.  See CONFIG for
    the meaning of each option.

    Args:
        data_file: Path to the prescription CSV, or a DataFrame with the same
            columns (used by evaluation code that reads its own input files).

    Returns:
        The preprocessed DataFrame, sorted by (patient_id, date).
    """
    if isinstance(data_file, pd.DataFrame):
        df = data_file.copy()
        print(f"input DataFrame: {len(df):,} rows")
    else:
        df = pd.read_csv(data_file, low_memory=False)
        print(f"{data_file}: {len(df):,} rows")

    df.columns = df.columns.str.strip()  # Remove leading/trailing spaces from column names
    df['date'] = parse_dates(df['date'])
    df = filter_dates(df, 'date', date_from, date_to)

    df['drug_name'] = df['drug_name'].str.lower().str.strip().replace(BRAND_TO_GENERIC)
    print(df['drug_name'].value_counts())

    # Numeric dose in mg — see parse_dose_mg().
    df['dose_num'] = parse_dose_mg(df)

    # Keep rows with a parseable dose, or from the supplementary source whose
    # rows lack a structured dose field.  na=False: a blank source_table is
    # treated as non-supplementary, so it needs a dose like any other row.
    is_structured = df['source_table'].str.startswith(STRUCTURED_PREFIX, na=False)
    if require_dose:
        df = df[is_structured | df['dose_num'].notna()]
    print(f"dose filter {'on' if require_dose else 'off'}: {len(df):,} rows kept")

    # Preserve the original drug name before any route suffix is appended.
    df['drug_name_raw'] = df['drug_name']
    if route_suffix:
        df = add_route_suffix(df, 'drug_name')

    # Retain patients with more than 5 records (enough signal for change-point
    # detection), and patients with a single medication at any record count:
    # with one drug there is no change point to find, and their whole record is
    # one episode (see medication_timelines_improved).  Patients with several
    # drugs and <= 5 records are still left out.
    pc = df.groupby('patient_id')['drug_name'].agg(count='size', n_drugs=lambda s: s.nunique(dropna=False))
    keep = pc.index[(pc['count'] > 5) | (pc['n_drugs'] == 1)]
    print(f"patients kept: {len(keep):,} of {len(pc):,} "
          f"({int(((pc['count'] <= 5) & (pc['n_drugs'] == 1)).sum()):,} with <= 5 records and a single "
          f"medication; {int(((pc['count'] <= 5) & (pc['n_drugs'] != 1)).sum()):,} with <= 5 records "
          f"and several medications left out)")
    df = df[df['patient_id'].isin(keep)]
    df = df.sort_values(['patient_id', 'date']).reset_index(drop=True)

    print(df.shape, df['patient_id'].nunique())
    return df


# ---------------------------------------------------------------------------
# Polypharmacy detection
# ---------------------------------------------------------------------------
def detect_polypharmacy_periods(results, dg, exclude_augmentation=None):
    """
    Detect polypharmacy periods around change points.

    Args:
        results: List of medication episodes, each entry starting with
                 [patient_id, order, medication, date, end_date, dose]
                 (the confidence metrics that follow are not used here).
        dg: DataFrame with columns ['drug_name', 'date'] for the
            current patient only.
        exclude_augmentation: Medications to exclude from polypharmacy
            detection (e.g. ['aripiprazole']).  Defaults to an empty list.

    Returns:
        List of dicts describing detected polypharmacy periods.
    """
    if exclude_augmentation is None:
        exclude_augmentation = []

    polypharmacy_periods = []

    for i, episode in enumerate(results):
        patient_id, order, med, start, end, dose = episode[:6]

        # Normalise to pandas Timestamp
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)

        # ------------------------------------------------------------------
        # 1. Transition overlap: current med still mentioned after next starts
        #
        # Skipped (not `continue`d) when there is no real transition, so the
        # concurrent-therapy check below still runs for this episode.
        # ------------------------------------------------------------------
        is_transition = False
        if i + 1 < len(results):
            next_episode = results[i + 1]
            next_med = next_episode[2]
            next_start = pd.Timestamp(next_episode[3])
            is_transition = (
                # Not a real transition if the medication name is unchanged
                med.lower() != next_med.lower()
                # Ignore augmentation / side-effect management drugs
                and not any(aug in next_med.lower() for aug in exclude_augmentation)
            )

        if is_transition:
            transition_window = 14  # days either side of the change point
            window_start = end - pd.Timedelta(days=transition_window)
            window_end = next_start + pd.Timedelta(days=transition_window)

            current_in_window = dg[
                (dg['drug_name'] == med) &
                (dg['date'] >= window_start) &
                (dg['date'] <= window_end)
            ]
            next_in_window = dg[
                (dg['drug_name'] == next_med) &
                (dg['date'] >= window_start) &
                (dg['date'] <= window_end)
            ]

            if len(current_in_window) >= 2 and len(next_in_window) >= 2:
                # Current med must be mentioned *after* the next med first appears
                overlap_mentions = current_in_window[
                    current_in_window['date'] >= next_in_window['date'].min()
                ]
                if len(overlap_mentions) >= 2:
                    polypharmacy_periods.append({
                        'patient_id': patient_id,
                        'type': 'transition_overlap',
                        'primary_med': med,
                        'secondary_med': next_med,
                        'period_start': window_start,
                        'period_end': window_end,
                        'overlap_days': (
                            overlap_mentions['date'].max() -
                            next_in_window['date'].min()
                        ).days,
                    })

        # ------------------------------------------------------------------
        # 2. Concurrent therapy: another drug appears substantially during
        #    the same episode window
        # ------------------------------------------------------------------
        episode_records = dg[
            (dg['date'] >= start) &
            (dg['date'] <= end)
        ]
        concurrent_counts = episode_records['drug_name'].value_counts()

        # Require at least 3 mentions, or roughly 1 per month — computed once per episode
        episode_duration_days = (end - start).days
        min_mentions = max(3, episode_duration_days // 30)

        for concurrent_med, count in concurrent_counts.items():
            if concurrent_med.lower() == med.lower():
                continue
            if any(aug in concurrent_med.lower() for aug in exclude_augmentation):
                continue
            if count >= min_mentions:
                polypharmacy_periods.append({
                    'patient_id': patient_id,
                    'type': 'concurrent_therapy',
                    'primary_med': med,
                    'secondary_med': concurrent_med,
                    'period_start': start,
                    'period_end': end,
                    'secondary_mentions': count,
                })

    return polypharmacy_periods


# ---------------------------------------------------------------------------
# Episode confidence metrics
# ---------------------------------------------------------------------------
def episode_metrics(dg, cmed, start_date, end_date):
    """
    Confidence metrics for one detected episode.

    All three are read straight off the patient's record timeline inside the
    episode window, so each one can be checked by eye against the raw
    prescription rows rather than being a score with weights baked into it.

    Args:
        dg: The patient's full timeline, columns ['drug_name', 'date'].
        cmed: The episode's dominant medication.
        start_date: Episode start, after the boundary date correction.
        end_date: Episode end, after the boundary date correction.

    Returns:
        n_mentions: Mentions of `cmed` inside the window — how much evidence
            the episode rests on.
        purity: Fraction of all medication records in the window that are
            `cmed` — whether the majority-vote label really dominated the
            period, or only just won.  A single-mention episode scores 1.0, so
            purity is only meaningful read alongside n_mentions.
        max_gap_days: Longest interval between consecutive `cmed` mentions.
            purity is computed over the records that exist and is blind to
            their absence, so this is the only one of the three that shows an
            episode is really two episodes either side of a hole (see the
            medication-restart TODO below).  NaN when there are fewer than two
            mentions to form a gap.
    """
    window = dg[(dg['date'] >= start_date) & (dg['date'] <= end_date)]
    n_records = len(window)

    mention_dates = window.loc[window['drug_name'] == cmed, 'date']
    n_mentions = len(mention_dates)

    purity = n_mentions / n_records if n_records else np.nan

    if n_mentions >= 2:
        gaps = mention_dates.sort_values().diff().dropna().dt.days
        max_gap_days = float(gaps.max())
    else:
        max_gap_days = np.nan

    return n_mentions, purity, max_gap_days


# ---------------------------------------------------------------------------
# Episode extraction via change-point detection
# ---------------------------------------------------------------------------
def medication_timelines_improved(patient_id, penalty=None, min_size=2, kernel='rbf',
                                  encoding='ordinal', edge_min_mentions=0):
    """
    Detect medication episodes for a single patient using PELT change-point
    detection, then identify polypharmacy periods around each change point.

    dat includes all rows so the full prescription history feeds the
    polypharmacy checks in dg.  Dose averaging uses dose_dat, which drops the
    supplementary source (no structured dose field).

    Args:
        patient_id: Patient identifier.
        penalty: PELT penalty value (higher → fewer breakpoints).  If None
                 (default), an adaptive BIC-style penalty log(n) is computed
                 per patient, scaling with signal length only.
        min_size: Minimum segment length for PELT.
        kernel: PELT kernel ('rbf', 'l2', etc.).
        encoding: 'ordinal' or 'onehot' drug signal (see CONFIG).
        edge_min_mentions: Carve short edge blocks into their own episodes
            when > 0 (see CONFIG).

    Returns:
        results: List of episodes
                 [patient_id, order, medication, date, end_date, dose,
                  n_mentions, purity, max_gap_days] — see episode_metrics()
                 for the last three.
        med_seq: Ordered list of dominant medications across episodes.
        polypharmacy_periods: List of detected polypharmacy period dicts.
    """
    results = []
    med_seq = []

    # All rows for this patient — used for polypharmacy timeline
    dat = aps[aps['patient_id'] == patient_id]

    # Per-patient timeline for polypharmacy lookups.
    # Order is guaranteed by the global sort on aps after data loading.
    dg = dat[['drug_name', 'date']].copy()

    # Assign integer codes ordered by first appearance date so the signal
    # reflects the temporal order in which drugs were introduced.
    # dropna(): a missing drug name cannot be a category.
    first_appearances = dg.drop_duplicates(subset=['drug_name'], keep='first')
    valid_categories = first_appearances['drug_name'].dropna().tolist()
    dg['drug_name'] = (
        dg['drug_name']
        .astype('category')
        .cat.set_categories(valid_categories, ordered=True)
    )
    dg['drug_name_id'] = dg['drug_name'].cat.codes

    signal = np.array(dg['drug_name_id'])
    signal2 = np.array(dg['drug_name'])
    dates = np.array(dg['date'])

    single_med = dg['drug_name'].nunique(dropna=False) == 1
    if not single_med:
        # Adaptive jump: 0.1% of signal length, minimum 1
        jump = max(1, int(len(signal) * 0.001))
        if encoding == 'onehot':
            # One column per drug; a missing drug name (code -1) is an all-zero row.
            fit_signal = np.zeros((len(signal), max(len(valid_categories), 1)))
            known = signal >= 0
            fit_signal[np.flatnonzero(known), signal[known]] = 1.0
        elif encoding == 'ordinal':
            fit_signal = signal
        else:
            raise ValueError(f"unknown encoding {encoding!r}")
        algo = rpt.Pelt(model=kernel, jump=jump, min_size=min_size).fit(fit_signal)

        # BIC-style adaptive penalty: scales with signal length so longer records
        # require stronger evidence to add a breakpoint.  The RBF kernel cost is
        # already normalised, so var(signal) is not included (it would over-penalise
        # patients with many different medications).
        if penalty is None:
            pen = np.log(len(signal))
        else:
            pen = penalty
    # predict() returns segment ends b_1 < ... < b_k = n; segment j is
    # signal[b_{j-1}:b_j] (exclusive end, implicit b_0 = 0).  Prepending 1 and
    # subtracting 1 below gives, for each episode:
    #   seg_end_idx   = b_j - 1      -> the segment's OWN last record
    #   seg_start_idx = b_{j-1} - 1  -> the PREVIOUS segment's last record
    #                                   (0 for the first episode)
    # So adjacent episodes share one record at the START.  The slice is taken
    # inclusive of seg_end_idx so each episode keeps its own last record, and
    # Case 1 of the boundary correction below moves the date off the shared
    # record.
    #
    # A patient with a single medication has a constant signal and no change
    # point: PELT returns the one segment [n], which is set directly here
    # because PELT cannot run on fewer than 2 * min_size records.
    breakpoints = [1, len(signal)] if single_med else [1] + algo.predict(pen=pen)

    # Dose averaging uses only rows with a parseable numeric dose (excludes
    # supplementary source).  na=False keeps a blank source_table from
    # breaking the mask.
    dose_dat = dat[~dat['source_table'].str.startswith(STRUCTURED_PREFIX, na=False)].copy()
    dose_dat['dose_num'] = pd.to_numeric(dose_dat['dose_num'], errors='coerce')

    def emit(med, date, end_date):
        """Append one episode (average dose and confidence metrics included)."""
        # Average dose: inclusive on both ends
        dose = dose_dat[
            (dose_dat['drug_name'] == med) &
            (dose_dat['date'] >= date) &
            (dose_dat['date'] <= end_date)
        ]['dose_num'].mean()

        # Confidence metrics, computed on the corrected window so they
        # describe the episode as it is finally reported.
        n_mentions, purity, max_gap_days = episode_metrics(dg, med, date, end_date)

        results.append([patient_id, len(results), med, date, end_date, dose,
                        n_mentions, purity, max_gap_days])
        med_seq.append(med)

    def edge_block(lo, hi, neighbour_med):
        """
        The drug of records lo..hi-1 (a segment edge outside the dominant
        drug's mentions) and its first / last date, if it has at least
        edge_min_mentions mentions and is not the neighbouring segment's drug.
        """
        if not edge_min_mentions or hi <= lo:
            return None
        counts = pd.Series(signal2[lo:hi]).value_counts()
        if counts.empty or counts.iloc[0] < edge_min_mentions or counts.index[0] == neighbour_med:
            return None
        med = counts.index[0]
        med_dates = dates[lo:hi][signal2[lo:hi] == med]
        return med, pd.Timestamp(med_dates[0]), pd.Timestamp(med_dates[-1])

    # Convert 1-based breakpoints to 0-based array indices, and find each
    # segment's dominant medication (inclusive of the boundary point).
    segments = []
    for i in range(len(breakpoints) - 1):
        seg_start_idx = breakpoints[i] - 1
        seg_end_idx = breakpoints[i + 1] - 1
        episode_meds = signal2[seg_start_idx:seg_end_idx + 1]
        segments.append((seg_start_idx, seg_end_idx, pd.Series(episode_meds).value_counts().index[0]))

    for i, (seg_start_idx, seg_end_idx, cmed) in enumerate(segments):
        date = pd.Timestamp(dates[seg_start_idx])
        end_date = pd.Timestamp(dates[seg_end_idx])
        episode_meds = signal2[seg_start_idx:seg_end_idx + 1]

        # ------------------------------------------------------------------
        # Short episodes at the segment's edges (edge_min_mentions > 0).
        # The segment's own records start after the record it shares with
        # the previous segment.
        # ------------------------------------------------------------------
        lead = trail = None
        own_start = seg_start_idx if i == 0 else seg_start_idx + 1
        cmed_idx = own_start + np.flatnonzero(signal2[own_start:seg_end_idx + 1] == cmed)
        if edge_min_mentions and len(cmed_idx):
            prev_med = segments[i - 1][2] if i > 0 else None
            next_med = segments[i + 1][2] if i + 1 < len(segments) else None
            lead = edge_block(own_start, cmed_idx[0], prev_med)
            trail = edge_block(cmed_idx[-1] + 1, seg_end_idx + 1, next_med)
        if lead:
            emit(*lead)

        # ------------------------------------------------------------------
        # Boundary date correction
        #
        # seg_start_idx is shared with the previous episode, so its date may
        # belong to the outgoing drug; end_date may likewise land on a record
        # of another drug.  We shift:
        #   date     → first mention of cmed in this segment  (Case 1)
        #   end_date → last  mention of cmed in this segment  (Case 2)
        # but ONLY when the gap contains no other medication records.
        # The slice must be inclusive of seg_end_idx so that a boundary
        # prescription belonging to cmed is not mistakenly treated as a gap.
        # A carved edge block (above) has become its own episode, so the
        # date moves to cmed's first / last mention regardless.
        # ------------------------------------------------------------------
        cmed_mask = episode_meds == cmed
        if cmed_mask.any():
            seg_dates = dates[seg_start_idx:seg_end_idx + 1]
            cmed_seg_dates = seg_dates[cmed_mask]
            first_cmed_date = pd.Timestamp(cmed_seg_dates[0])
            last_cmed_date  = pd.Timestamp(cmed_seg_dates[-1])

            # Case 1: breakpoint landed on previous med's last mention —
            # push date forward to cmed's first mention if no other
            # medication appears in the segment during the gap.
            if first_cmed_date > date:
                has_meds_before = np.any(
                    (seg_dates > date) & (seg_dates < first_cmed_date)
                )
                if not has_meds_before or lead:
                    date = first_cmed_date

            # Case 2: breakpoint landed on next med's first mention —
            # pull end_date backward to cmed's last mention if no other
            # medication appears in the segment during the gap.
            if last_cmed_date < end_date:
                has_meds_after = np.any(
                    (seg_dates > last_cmed_date) & (seg_dates < end_date)
                )
                if not has_meds_after or trail:
                    end_date = last_cmed_date

        emit(cmed, date, end_date)
        if trail:
            emit(*trail)

    polypharmacy_periods = detect_polypharmacy_periods(results, dg)

    return results, med_seq, polypharmacy_periods


# TODO: detect medication restarts — a threshold could flag them, but it is
#       ambiguous whether a gap represents a true restart or missing data.


# ---------------------------------------------------------------------------
# Multiprocessing helpers
# ---------------------------------------------------------------------------
def _worker_init(aps_df):
    """Initialise each worker process with a shared copy of the DataFrame."""
    global aps
    aps = aps_df


def _process_patient(args):
    """
    Top-level wrapper required for pickling with multiprocessing.Pool.

    Returns (patient_id, results, med_seq, polypharmacy_periods) on success, or
    (patient_id, None, error_string, None) on failure so the main process can log the error.
    """
    patient_id, penalty, min_size, kernel, *opts = args
    try:
        r, med_seq, poly = medication_timelines_improved(
            patient_id, penalty=penalty, min_size=min_size, kernel=kernel,
            **dict(zip(('encoding', 'edge_min_mentions'), opts))
        )
        return patient_id, r, med_seq, poly
    except Exception as e:
        return patient_id, None, str(e), None


# ---------------------------------------------------------------------------
# Run pipeline over all patients (parallel)
# ---------------------------------------------------------------------------
EPISODE_COLUMNS = ['patient_id', 'order', 'medication', 'date', 'end_date', 'dose',
                   'n_mentions', 'purity', 'max_gap_days']


def run_detection(aps_df, penalty=None, min_size=2, kernel='rbf', workers=None,
                  encoding='ordinal', edge_min_mentions=0):
    """
    Detect episodes for every patient in `aps_df` (the output of load_data).

    Args:
        aps_df: Preprocessed prescription records.
        penalty, min_size, kernel, encoding, edge_min_mentions: See CONFIG.
        workers: Worker processes; None leaves one core free for the OS,
            1 runs in this process (no multiprocessing).

    Returns:
        timelines: DataFrame of episodes with EPISODE_COLUMNS.
        med_seqs: {patient_id: ordered list of episode medications}.
        polys: {patient_id: list of polypharmacy period dicts}.
    """
    global aps
    aps = aps_df

    patient_ids = aps['patient_id'].unique().tolist()
    args_list = [(patient_id, penalty, min_size, kernel, encoding, edge_min_mentions)
                 for patient_id in patient_ids]

    if workers is None:
        workers = max(1, os.cpu_count() - 1)  # leave one core free for the OS
    print(f"Processing {len(patient_ids)} patients using {workers} workers …")

    res, med_seqs, polys = [], {}, {}

    def collect(outputs):
        for patient_id, r, med_seq, poly in tqdm(outputs, total=len(patient_ids)):
            if r is None:
                print(f"Error processing patient {patient_id}: {med_seq}")  # med_seq carries the error msg
            elif r:
                res.extend(r)
                med_seqs[patient_id] = med_seq
                polys[patient_id] = poly

    if workers == 1:
        collect(map(_process_patient, args_list))
    else:
        with multiprocessing.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=(aps,),
        ) as pool:
            collect(pool.imap_unordered(_process_patient, args_list, chunksize=10))

    timelines = pd.DataFrame(res, columns=EPISODE_COLUMNS)
    return timelines, med_seqs, polys


if __name__ == '__main__':
    # Loaded here rather than at import time, so spawn-based platforms
    # (Windows, macOS) do not re-read the CSV in every worker process.
    aps = load_data(
        DATA_FILE,
        require_dose=CONFIG['require_dose'],
        route_suffix=CONFIG['route_suffix'],
        date_from=CONFIG['date_from'],
        date_to=CONFIG['date_to'],
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    timelines, med_seqs, polys = run_detection(
        aps, penalty=CONFIG['penalty'], min_size=CONFIG['min_size'], kernel=CONFIG['kernel'],
        encoding=CONFIG['encoding'], edge_min_mentions=CONFIG['edge_min_mentions'])

    timelines.to_csv(os.path.join(RESULTS_DIR, 'episodes.csv'), index=False)

    seq_rows = [
        {'patient_id': pid, 'order': i, 'medication': med}
        for pid, seq in med_seqs.items()
        for i, med in enumerate(seq)
    ]
    pd.DataFrame(seq_rows).to_csv(os.path.join(RESULTS_DIR, 'episodes_sequences.csv'), index=False)

    poly_cols = ['patient_id', 'type', 'primary_med', 'secondary_med',
                 'period_start', 'period_end', 'overlap_days', 'secondary_mentions']
    poly_rows = [period for periods in polys.values() for period in periods]
    pd.DataFrame(poly_rows, columns=poly_cols).to_csv(
        os.path.join(RESULTS_DIR, 'episodes_polypharmacy.csv'), index=False)

    print("Done.")
