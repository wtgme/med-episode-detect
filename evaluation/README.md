# Evaluation against human-annotated episodes

Only the code is tracked here: `evaluate_episodes.py`, `viewer.py`, `collect_reviews.py`, this README and `.gitignore`.
`evaluation/.gitignore` ignores everything else in the folder, so the annotation file you
put here and everything written to `results/` stay out of git.
Check with `git status` before committing: no data or results files should be listed.

## Files

| Path | What |
|---|---|
| `evaluate_episodes.py` | Runs `episode_pipe.py` on the medication records and scores it against the annotation |
| `viewer.py` | Writes the gold-vs-pipeline timeline page (called by `evaluate_episodes.py`) |
| `FEPAPepisodedataJan23.csv` | Human annotation (you add it): `brcid, DRUG_ORDER, DRUG, START_DATE, STOP_DATE` |
| `results/` | Everything the script writes |

Medication records are read from
`/home/jovyan/work/TRS/data/antipsychotics_with_snippets_20231004.csv` (`--input` to change).
Only `brcid, drug_same_name, start_date, dose, source_table, Depot, status, tense` are read;
`snippet` is read only for the patients shown in the viewer (`--no-snippets` to skip it).

## Run

From the repository root:

```bash
pip install -r requirements.txt scipy
python evaluation/evaluate_episodes.py                         # pipeline CONFIG as in episode_pipe.py
python evaluation/evaluate_episodes.py --penalties none 3 5 7 10 15   # penalty sweep
```

Useful options:

| Option | Default | Use |
|---|---|---|
| `--penalties` | `config` | `config`, `none` (adaptive log n) or numbers; one column per value in the report |
| `--variants` | from CONFIG | Pipeline variants as `ENCODING:KERNEL`, e.g. `--variants ordinal:rbf onehot:rbf onehot:l2`; each runs with every penalty, one report column each (e.g. `pen_logn_onehot_l2`) |
| `--dev-frac`, `--split-seed`, `--select-metric` | off | Choose the penalty on a development part of the patients and report it on the rest (see below) |
| `--require-dose / --no-require-dose` | from CONFIG (off) | The pipeline drops rows whose `dose` has no number followed by a unit (mg, g, ...), unless `source_table` starts with `supplementary`. The script warns if this drops more than half the rows |
| `--route-suffix` | off | Split oral and LAI forms using `Depot`; the suffix is removed again before comparing with the gold labels |
| `--keep-status ... / --keep-tense ...` | keep all | e.g. `--keep-status positive`. The run prints the values found |
| `--gold-dayfirst / --no-gold-dayfirst` | on | Reads ambiguous gold dates as DD/MM/YYYY. The run prints raw → parsed examples, so check them |
| `--baseline-gaps` | `90` | Gap baseline(s) scored next to the pipeline, e.g. `--baseline-gaps 30 90 180`; give no value to skip (see below) |
| `--baseline-min-mentions` | 2 | Gap baseline: episodes need at least this many mentions |
| `--followup-end-col COL` | — | Annotation column with the date annotated follow-up ended (e.g. `month_24_cap`); see below |
| `--followup-start-col COL --followup-months N` | — | Alternatively: follow-up ends N months after the date in COL (e.g. `accepted_date`, 24) |
| `--null-stop` | `next_start` | How a NULL `STOP_DATE` is filled for overlap metrics (see below) |
| `--drug-map map.csv` | — | Overrides name mapping (`raw_name,normalised`), e.g. for anything flagged `UNMAPPED` |
| `--tolerances` | `30 90` | Date tolerances (start and end), in days |
| `--gold-lastdoc-col` | `DRUG_LASTDOCUMENTDATE` | Annotation column with each drug's last document date; pipeline ends are also compared with it. Skipped if the file has no such column |
| `--plot-sample N`, `--sample-seed` | off | Patients in the viewer: a random sample of N scored patients (for clinician review) |
| `--plot-n`, `--plot-ids`, `--plot-all` | 50 | Patients in the viewer: the N with the lowest episode F1, plus any brcids you name, or every scored patient |
| `--no-snippets`, `--snippet-col`, `--snippet-chars` | `snippet`, 1500 | Snippet text in the viewer |
| `--structured-sources` | `supplementary` | `source_table` values (prefixes) shown as structured records in the viewer |
| `--date-from / --date-to` | from CONFIG | Passed to the pipeline's date window |

## What comes from the pipeline

The evaluation does not reimplement any pipeline step. It calls `episode_pipe.py`:

| Step | Pipeline function |
|---|---|
| Record date parsing | `episode_pipe.parse_dates` |
| Date window | `episode_pipe.filter_dates` |
| Dose filter, route suffix, >5 records rule (single-drug patients kept), sorting | `episode_pipe.load_data` (given a DataFrame) |
| PELT segmentation, boundary correction, polypharmacy | `episode_pipe.run_detection` |
| Removing `_Oral` / `_LAI` before comparing names | `episode_pipe.strip_route_suffix` |
| Defaults for penalty, min_size, kernel and filters | `episode_pipe.CONFIG` |

A change to any of these is picked up by the next evaluation run without editing
`evaluate_episodes.py`. The evaluation adds only what the pipeline doesn't have:

- reading the annotation file and its dates
- normalising drug names on both sides
- the comparison scopes
- matching and scoring
- the gold-vs-pipeline viewer (`viewer.py`)

## How the comparison is set up

1. **Patients.** Only brcids present in both files are kept. If a common patient has five or
   fewer records after the pipeline's filters, the pipeline makes no episodes for them, so all
   their gold episodes count as missed. Every metric is also reported in `summary.csv` for the
   subset `with_prediction`.
2. **Drug names.** Gold `DRUG` and the predicted medication go through the same normaliser,
   built from the repository's `antipsychotics_lookup.json`. It handles brand names, case and
   extra text such as "Olanzapine 10mg". Review `results/drug_name_mapping.csv` for `UNMAPPED`
   and `MULTIPLE` rows. The pipeline itself still runs on the raw `drug_same_name`.
3. **NULL dates.** A gold episode with a NULL `START_DATE` counts only in the sequence metrics.
   A NULL `STOP_DATE` is filled only for the overlap metrics. With `next_start`, it becomes the
   day before the next annotated episode starts, if a later one exists. Otherwise it becomes
   the patient's last medication record, as an ongoing episode censored at the end of the data.
   With `censor`, it always becomes the last record. End-date errors use known stops only.
4. **Scopes.** The two files were selected differently, so they can cover different years.
   - `common_window` (the headline): each patient's episodes are clipped to the period that
     both sources cover: from the later of the first record and the first gold start, to the
     earlier of the last record and the last gold end.
   - `all`: no clipping.

## Gap baseline

A simple method to compare the pipeline against: for each patient and drug, consecutive
mentions belong to one episode until there is no mention of that drug for more than G
days. Episodes with fewer than `--baseline-min-mentions` mentions are dropped. It runs on
the same preprocessed records as the pipeline (after the dose filter and the >5 records
rule) and is scored the same way. It appears as `baseline_gapG` columns in the report,
with its own CSVs. Drugs are treated independently, so its episodes of different drugs
can overlap; PELT's cannot. If the pipeline doesn't clearly beat the baseline, the
change-point step isn't adding much.

## Choosing the penalty on development patients

Picking the best column of the report and quoting its scores overstates how well it does:
the penalty was chosen on the same patients. Use `--dev-frac 0.5` to split the scored
patients into a fixed development half and a test half (the same split every run with the
same `--split-seed`):

```bash
python evaluation/evaluate_episodes.py --penalties none 2 3 4 6 8 \
    --variants ordinal:rbf onehot:rbf onehot:l2 --dev-frac 0.5
```

For each variant, the report picks the penalty with the best `--select-metric` (episode F1
by default) on the development patients. It then shows that system's scores on the test
patients, with a bootstrap 95% CI, and marks the best variant overall; the baselines appear
for comparison. Report the test-part numbers. `summary.csv` holds every metric for the
`dev` and `test` subsets.

## Annotation follow-up cap

If annotators only recorded episodes up to a point, for example 24 months after
acceptance, any pipeline episode after that point counts as a false positive. Tell the
script where follow-up ended:

```bash
python evaluation/evaluate_episodes.py --followup-end-col month_24_cap
# or
python evaluation/evaluate_episodes.py --followup-start-col accepted_date --followup-months 24
```

The date is read like the other annotation dates (Excel serial numbers and `UTC`
suffixes are handled), and the run prints examples to check. The script refuses a column
that isn't dates, such as a 0/1 flag. With a cap:

- the `common_window` scope ends at the cap
- an episode with a NULL `STOP_DATE` that is still ongoing is filled in up to the cap,
  not up to the last record
- the `all` scope is still not clipped, so pipeline episodes after the cap count there

## Metrics

| Group | Metric | Meaning |
|---|---|---|
| Counts | exact, ±1, MAE, bias, Spearman | Number of episodes per patient, predicted against gold |
| First episode | first drug accuracy; start difference | The first-line antipsychotic and when it started |
| Sequence | exact match; normalised edit distance | Ordered drug sequence after merging consecutive repeats |
| Episodes | P / R / F1 | One-to-one matching (Hungarian algorithm) of gold and predicted episodes **of the same drug** under each criterion: any overlap, IoU ≥ 0.5, start within ±30 / ±90 days. Pooled over all patients |
| Dates | start differences | Predicted minus gold, in days, for overlap-matched pairs (median, IQR) |
| End of episode | see below | How well the pipeline finds when a drug was stopped |
| Days | day-level F1; drug-set agreement | Each patient-day × drug is scored as true positive, false positive or false negative. Agreement is the share of days where both sources name exactly the same drugs |

The 95% confidence intervals come from a patient-level bootstrap (`--bootstrap 1000`).

### End of episode

Start dates are usually easy: the first mention of a drug is close to when it was started.
The end is harder, because notes stop mentioning a drug some time after it was stopped, or the
stop is written down late. This section uses only annotated episodes with a recorded `STOP_DATE`
(filled-in NULL stops are left out). All differences are pipeline minus annotation, in days, so a
positive number means the pipeline ends the episode later.

| Report line | Meaning |
|---|---|
| Matched episodes with a recorded stop | Overlap-matched pairs (as for episode F1) whose annotation has a stop date |
| \|end diff\| median, IQR; signed median | Size and direction of the end error |
| pipeline ends later / earlier | Share of pairs where the pipeline's end is after / before the annotated stop |
| end within 30 / 90 / 180 days | Share of pairs with \|end diff\| up to that many days |
| Annotation ended at a switch / at a stop | The same errors split by how the annotated episode ended. *Switch*: another drug's episode starts within 30 days of the stop. *Stop*: no such switch (a real stop, a gap or the end of follow-up) |
| Compared with DRUG_LASTDOCUMENTDATE | The same errors measured against the annotation's last document date for the drug. If these are much smaller, the end error comes mostly from definition (the pipeline ends at the last mention, the annotator at the clinical stop) rather than from detection |
| Annotated stops found, end within ±30 / ±90 days | Recall of stops: annotated episodes with a recorded stop matched one-to-one by a pipeline episode of the same drug ending within the tolerance. Bootstrap 95% CI for the larger tolerance |
| Annotated episodes found, start and end within ±T | As above, but the start must be within ±T days too |
| First antipsychotic duration | For patients whose first drug is right and whose first annotated episode has a stop: difference in how long the first drug was taken (median, signed median, within 30 / 90 days, Spearman correlation) |

`episode_pairs_<pen>_<scope>.csv` has `gold_end_kind` (`switch` / `stop` / `not_recorded`),
`end_diff_days` and `end_diff_lastdoc_days` for each pair, and `per_patient_*.csv` has
`first_dur_gold`, `first_dur_pred` and `first_end_diff_days`, for looking at individual errors.

## Outputs (`results/`)

| File | Content |
|---|---|
| `report.txt` | The printed summary table, one column per penalty |
| `summary.csv` | Every metric × penalty × scope × patient subset |
| `per_patient_<pen>_<scope>.csv` | Per-patient counts, sequences and scores; sort by `ep_f1_overlap` for error analysis |
| `episode_pairs_<pen>_<scope>.csv` | Every gold and predicted episode: `matched` / `missed` / `spurious` / `gold_undated` |
| `per_drug_<pen>.csv` | Episode precision, recall and F1 per drug |
| `first_drug_confusion_<pen>.csv` | Gold first drug against predicted first drug |
| `predicted_episodes_<pen>.csv` | Raw pipeline output for the common patients |
| `drug_name_mapping.csv` | Every raw name and how it was normalised |
| `timelines_<pen>.html` | The viewer (see below). It holds snippet text, so keep it inside the secure environment |

## Viewer (`timelines_<pen>.html`)

One page per penalty that opens in any browser and works offline. It shows one
patient at a time, lowest episode F1 first (or a random sample with `--plot-sample`).
Pick a patient from the menu or use Prev / Next; after a refresh the page reopens at
the patient last viewed.

- **Timeline.** One row per drug.
  - Red bars are the human-annotated episodes: left edge = start, right edge = end;
    dashed when the annotation has no stop date. They can be corrected (see Clinician review).
  - Tick **show algorithm episodes** for the pipeline's episodes as thin grey bars under
    the dots. Hover one for its mentions, purity and max gap; a dotted line marks the
    largest mention gap inside it when it is longer than 365 days.
  - Each record is a marker: a **dot** for a mention in clinical text, a **square** for a
    structured record. Hover for source, dose and depot; click to find it in the list.
- **Episodes.** The human-annotated episodes with their dates (editable, with an
  **end unknown** option), and the pipeline's episodes when shown.
- **Mentions.** Every record in date order with its snippet (drug name highlighted),
  dose, a **depot** tag, and its source: *structured* or *clinical text*, followed by the
  `source_table` value. Filter by drug and by source (structured records only / clinical
  text only). Zoom or pan the timeline to list only the period shown; double-click the
  plot or press **show all dates** to list everything again.

A record counts as structured when its `source_table` starts with one of
`--structured-sources` (default `supplementary`, as in the pipeline; any case). When the
page is built, the script prints how many records each `source_table` value has and how
it was classified, so check that list and pass your own values if needed, e.g.
`--structured-sources supplementary prescriptions`.

## Clinician review

The viewer page doubles as a review tool for the human annotation, so clinicians can
correct it directly on the timeline by dragging the red bars. The corrected annotation can then be used as `--gold`.

1. **Build a review package** from a random sample of patients:
   ```bash
   python evaluation/evaluate_episodes.py --plot-sample 100 --sample-seed 1 --review-package
   ```
   This writes `evaluation/results/review_package_<system>_<time>/` and a zip of it. The
   folder contains:
   - the page
   - `HOW_TO_REVIEW.txt`, the instructions for reviewers
   - `patients.csv`, a record of the patients in this sample
   - an empty `returned/` folder for the reviewers' exports

   Put the folder in the shared folder. Every reviewer should use the same page, so that
   their reviews of the same patients can be compared.
2. **Review on the timeline.** Each annotated episode is a red bar above its drug's row:
   the left edge is the start and the right edge is the end. A dashed outline means the
   annotation has no stop date. After a change, a faint dotted outline shows the episode's
   original position. The algorithm's episodes are hidden at first, so they don't steer
   the review. *show algorithm episodes* shows them as thin grey bars under the dots, for
   comparison.
   - Change dates: drag a bar's left edge (start) or right edge (end), or its middle to
     move it.
   - Add an episode: press *Add episode* and drag along the row from start to end.
   - Split an episode (it stopped and a new one started): in *Add episode* mode, click
     inside the bar where the new episode starts.
   - Remove an episode: *remove* in the list under the plot.
   - Exact dates: type them in the list.
   - *I have reviewed this patient* records the patient as checked, including "no change".
3. **Saving.** Work is saved in the browser automatically. *Export CSV* writes
   `episode_review_<initials>_<time>.csv`. Each export is a complete record of everything
   reviewed in that browser, on any page: original and corrected dates, which page, and
   when the page was built. Reviews made on different samples or pages therefore all
   carry over. *Import CSV* continues from an export, for example on another computer.
4. **Merge.** Put the returned files in `evaluation/reviews/` and run:
   ```bash
   python evaluation/collect_reviews.py
   ```
   For each reviewer and patient, it uses the latest saved version. It prints how many
   original episodes were kept, moved or removed, how many were added, how far boundaries
   moved, and agreement between reviewers. It also writes `corrected_annotation.csv` in
   the annotation's format (one reviewer per patient), which you can score against:
   `--gold evaluation/reviews/corrected_annotation.csv`.

**Sharing.** The page is one self-contained file (plotly.js included) that works with no
server and no network, so reviewers don't need access to your notebook or its password.
It contains patient identifiers and clinical text, so share it only inside the secure
environment, through a folder that the reviewers are approved to use, and return the
exported CSVs the same way. Don't put it on a public website or send it by ordinary email.
