# Evaluation against human-annotated episodes

Only the code is tracked here: `evaluate_episodes.py`, `viewer.py`, this README and `.gitignore`.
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
| `--require-dose / --no-require-dose` | from CONFIG (on) | The pipeline drops rows whose `dose` has no number followed by a unit (mg, g, ...), unless `source_table` starts with `supplementary`. The script warns if this drops more than half the rows |
| `--route-suffix` | off | Split oral and LAI forms using `Depot`; the suffix is removed again before comparing with the gold labels |
| `--keep-status ... / --keep-tense ...` | keep all | e.g. `--keep-status positive`. The run prints the values found |
| `--gold-dayfirst / --no-gold-dayfirst` | on | Reads ambiguous gold dates as DD/MM/YYYY. The run prints raw → parsed examples, so check them |
| `--null-stop` | `next_start` | How a NULL `STOP_DATE` is filled for overlap metrics (see below) |
| `--drug-map map.csv` | — | Overrides name mapping (`raw_name,normalised`), e.g. for anything flagged `UNMAPPED` |
| `--tolerances` | `30 90` | Start-date tolerances, in days |
| `--plot-n`, `--plot-ids`, `--plot-all` | 50 | Patients in the viewer: the N with the lowest episode F1, plus any brcids you name, or every scored patient |
| `--no-snippets`, `--snippet-col`, `--snippet-chars` | `snippet`, 1500 | Snippet text in the viewer |
| `--date-from / --date-to` | from CONFIG | Passed to the pipeline's date window |

## What comes from the pipeline

The evaluation does not reimplement any pipeline step. It calls `episode_pipe.py`:

| Step | Pipeline function |
|---|---|
| Record date parsing | `episode_pipe.parse_dates` |
| Date window | `episode_pipe.filter_dates` |
| Dose filter, route suffix, >5 records rule, sorting | `episode_pipe.load_data` (given a DataFrame) |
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

## Metrics

| Group | Metric | Meaning |
|---|---|---|
| Counts | exact, ±1, MAE, bias, Spearman | Number of episodes per patient, predicted against gold |
| First episode | first drug accuracy; start difference | The first-line antipsychotic and when it started |
| Sequence | exact match; normalised edit distance | Ordered drug sequence after merging consecutive repeats |
| Episodes | P / R / F1 | One-to-one matching (Hungarian algorithm) of gold and predicted episodes **of the same drug** under each criterion: any overlap, IoU ≥ 0.5, start within ±30 / ±90 days. Pooled over all patients |
| Dates | start and end differences | Predicted minus gold, in days, for overlap-matched pairs (median, IQR) |
| Days | day-level F1; drug-set agreement | Each patient-day × drug is scored as true positive, false positive or false negative. Agreement is the share of days where both sources name exactly the same drugs |

The 95% confidence intervals come from a patient-level bootstrap (`--bootstrap 1000`).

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
patient at a time, worst episode F1 first.

- **Patient bar.** Use the menu or arrow buttons, or the keys <kbd>n</kbd>/<kbd>p</kbd>. *Show* filters the
  patients: first drug differs, gold episodes missed, pipeline episodes with no gold match,
  number of episodes differs, or no pipeline episodes.
- **Summary.** Episode F1, the first drug in each source, and both drug sequences.
- **Timeline.** One row per drug.
  - Dots are mentions: ✕ for status `stop`, ▲ for `start`, hollow if the pipeline never
    used the row (dose filter or the >5 records rule).
  - Boxes are pipeline episodes; a dashed border means no gold match.
  - Red bars under the row are gold episodes; a dotted bar means the STOP_DATE was NULL
    and the end was filled in.
  - The shaded band is the scored period, and dotted lines mark the first and last record.
  - Click a dot to open its snippet.
- **Drug table.** Mentions, gold and pipeline episodes, and how many are matched, missed or
  spurious. Click a row, or press <kbd>j</kbd>/<kbd>k</kbd>, to change drug.
- **Compare panel.** The drug's gold and pipeline episodes side by side: match, IoU,
  Δstart and Δend (pipeline minus gold, in days), and how each gold end was set.
- **Snippets.** Every mention of the drug in date order, with the pipeline and gold
  boundaries drawn between them. Silences of 180 days or more are called out, and the drug
  and stop/start words are highlighted.
