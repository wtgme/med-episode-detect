"""
Gold-vs-pipeline timeline viewer, written by evaluate_episodes.py.

One self-contained HTML page (plotly.js is embedded, so it works offline) with
a patient dropdown and Prev / Next navigation.  Per patient:

  timeline  one row per drug (first appearance order)
              1. red bars            human-annotated episodes, above the drug's
                                     row: left edge = start, right edge = end
                                     (dashed = no STOP_DATE); editable for review
              2. thin faint bars     algorithm episodes, below the dots, hidden
                                     unless "show algorithm" is ticked; hover
                                     shows mentions, purity and max gap, with
                                     values worth a second look flagged
              3. red dotted bar      the largest mention gap inside a pipeline
                                     episode, when it exceeds GAP_FLAG_DAYS
              4. dots                mentions (colour per drug); click one to
                                     open its snippet
  episodes  pipeline and human-annotated episodes, listed
  mentions  every mention in date order with its snippet, filterable by drug;
            only the period shown in the plot when zoomed in

The page holds clinical text: it is written to evaluation/results/, which git
ignores, and should not be shared outside the secure environment.
"""
import html as html_mod
import json
import re

import pandas as pd
import plotly.colors
import plotly.graph_objects as go

PALETTE = plotly.colors.qualitative.Plotly   # 10 distinct colours

# Thresholds used only for highlighting -- they flag an episode for a human to
# look at, they do not filter anything (see episode_pipe.episode_metrics()).
PURITY_FLAG = 0.6       # dominant drug holds less than this share of the window
MENTIONS_FLAG = 3       # fewer mentions than this is thin evidence
GAP_FLAG_DAYS = 365     # a hole this long suggests two episodes, not one
FLAG_COLOR = '#c0392b'


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _iso(d):
    return None if d is None or pd.isna(d) else pd.Timestamp(d).strftime('%Y-%m-%d')


def _clean_col(c):
    return str(c).replace('\ufeff', '').strip()


# Marker shape per source_table value, most frequent first (same on every patient of a page)
SOURCE_SYMBOLS = ['circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'star', 'triangle-down', 'pentagon',
                  'hexagon']
NO_SOURCE = '(no source_table)'


def _depot(v):
    return str(v).strip().lower() in {'1', '1.0', 'true', 'yes', 'y', 't'}


def _text(v):
    return v.strip() if isinstance(v, str) and v.strip() else ''


def _fmt_med(med):
    return str(med).title()


def _hex_to_rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


def _metrics_text(row, html=False):
    """n_mentions / purity / max_gap_days as one line, flagging values worth a second look."""
    def flag(text, bad):
        if not bad:
            return text
        return f"<b style='color:{FLAG_COLOR}'>{text}</b>" if html else f"⚠ {text}"

    parts = []
    if pd.notna(row.get('n_mentions')):
        n = int(row['n_mentions'])
        parts.append(flag(f"{n} mentions", n < MENTIONS_FLAG))
    if pd.notna(row.get('purity')):
        parts.append(flag(f"purity {row['purity']:.2f}", row['purity'] < PURITY_FLAG))
    if pd.notna(row.get('max_gap_days')):
        g = int(row['max_gap_days'])
        parts.append(flag(f"max gap {g}d", g > GAP_FLAG_DAYS))
    return ' · '.join(parts)


def _largest_gap(dates):
    """(gap_days, gap_start, gap_end) of the widest hole between consecutive dates."""
    if len(dates) < 2:
        return None
    d = dates.sort_values().reset_index(drop=True)
    diffs = d.diff()
    i = diffs.idxmax()
    return int(diffs.loc[i].days), d.loc[i - 1], d.loc[i]


def read_snippets(path, rows, col='snippet', max_chars=1500):
    """{file row number: text} for the given rows, streaming the file once."""
    head = [_clean_col(c) for c in pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns]
    if col not in head:
        print(f"  viewer: no `{col}` column in {path}; snippets not shown (see --snippet-col)")
        return {}
    want, out = set(rows), {}
    for ch in pd.read_csv(path, usecols=lambda c: _clean_col(c) == col, dtype=str,
                          chunksize=250_000, encoding='utf-8-sig'):
        hit = ch.index.intersection(list(want))
        for i, t in ch.loc[hit].iloc[:, 0].items():
            if isinstance(t, str):
                t = re.sub(r'\s+', ' ', t).strip()
                out[i] = t[:max_chars] + ' [… truncated]' if len(t) > max_chars else t
    print(f"  viewer: {len(out):,} snippets read")
    return out


# ---------------------------------------------------------------------------
# Per-patient figure and episode list
# ---------------------------------------------------------------------------
def make_patient_figure(pid, rec, gold, pred, symbol_of=None):
    """
    rec   the patient's mentions: date, drug (normalised), row_id, used
    gold  the patient's human-annotated episodes: drug, start, stop, order, drug_raw
    pred  the patient's pipeline episodes: drug, start, end, order, n_mentions, purity, max_gap_days
    Returns (figure dict, episode panel html, drug -> colour).
    """
    rec = rec.sort_values('date')
    med_order = rec.drop_duplicates('drug')['drug'].dropna().tolist()
    for d in list(pred['drug']) + list(gold['drug']):
        if pd.notna(d) and d not in med_order:
            med_order.append(d)
    y_of = {m: i for i, m in enumerate(med_order)}
    colour = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(med_order)}
    shapes, traces = [], []

    # 1. human-annotated boundaries: drawn (and edited) by the page itself, from
    #    the episode list returned below, so they can be moved during review.

    # 2. pipeline episodes, and 3. their largest mention gap
    used = rec[rec['used']]
    gap_flagged = False
    for p in pred.to_dict('records'):
        if pd.isna(p['start']):
            continue
        y = y_of[p['drug']]
        s = p['start']
        e = p['end'] if pd.notna(p['end']) else rec['date'].max()
        hover = (f"<b>{html_mod.escape(_fmt_med(p['drug']))}</b> ep.{int(p['order']) + 1}<br>"
                 f"{s:%Y-%m-%d} → {pd.Timestamp(e):%Y-%m-%d}")
        metrics = _metrics_text(p)
        if metrics:
            hover += f"<br>{metrics}"
        traces.append(go.Scatter(      # algorithm episode: a thin, faint bar below the dots
            x=[s, e, e, s, s], y=[y - 0.32, y - 0.32, y - 0.14, y - 0.14, y - 0.32],
            mode='lines', fill='toself', fillcolor='rgba(80,95,125,0.20)',   # one neutral colour: red means human
            line=dict(width=1, color='rgba(80,95,125,0.6)'), hoveron='fills',
            text=hover, hoverinfo='text', showlegend=False, meta='pipeline'))

        if pd.isna(p.get('max_gap_days')) or p['max_gap_days'] <= GAP_FLAG_DAYS:
            continue
        dates = used.loc[(used['drug'] == p['drug']) & (used['date'] >= s) & (used['date'] <= e), 'date']
        gap = _largest_gap(dates)
        if gap is None:
            continue
        g_days, g_start, g_end = gap
        gap_flagged = True
        traces.append(go.Scatter(
            x=[g_start, g_end], y=[y - 0.23, y - 0.23], mode='lines', meta='pipeline',
            line=dict(color='#555', width=2, dash='dot'),
            text=(f"<b>{html_mod.escape(_fmt_med(p['drug']))}</b> — {g_days} day gap<br>"
                  f"{g_start:%Y-%m-%d} → {g_end:%Y-%m-%d}<br>no mention of this drug in between"),
            hoverinfo='text', showlegend=False))

    # 4. mentions: one marker shape per source_table value
    symbol_of = symbol_of or {}
    src_of = [(_text(v) or NO_SOURCE) for v in rec.get('source_table', pd.Series('', index=rec.index))]
    src_of = pd.Series(src_of, index=rec.index)
    for m in med_order:
        md = rec[rec['drug'] == m]
        if md.empty:
            continue
        srcs = src_of.loc[md.index].tolist()
        info = [' · '.join(x for x in (src, _text(dz), 'depot' if _depot(dp) else '') if x)
                for src, dz, dp in zip(srcs, md.get('dose', [''] * len(md)), md.get('Depot', [''] * len(md)))]
        traces.append(go.Scatter(
            x=md['date'], y=[y_of[m]] * len(md), mode='markers',
            marker=dict(size=8, color=colour[m], opacity=0.9,
                        symbol=[symbol_of.get(x, 'circle') for x in srcs], line=dict(color='white', width=0.8)),
            customdata=md['row_id'].astype(int).tolist(), name=_fmt_med(m), legendgroup=m, showlegend=False,
            text=[html_mod.escape(t) for t in info],
            hovertemplate=f"<b>{html_mod.escape(_fmt_med(m))}</b><br>Date: %{{x|%Y-%m-%d}}"
                          "<br>%{text}<br>click to see it in the list<extra></extra>"))
        traces.append(go.Scatter(      # legend entry for the drug: its colour, plain dot whatever the sources
            x=[None], y=[None], mode='markers', name=_fmt_med(m), legendgroup=m,
            marker=dict(size=8, color=colour[m], symbol='circle')))
    if len(symbol_of) > 1:                     # a legend entry per source in this patient
        for src in [x for x in symbol_of if x in set(src_of)]:
            traces.append(go.Scatter(x=[None], y=[None], mode='markers', name=src,
                                     marker=dict(size=9, color='#888', symbol=symbol_of[src])))

    traces.append(go.Scatter(x=[None], y=[None], mode='markers', name='Algorithm episode (thin bar)', meta='pipeline',
                             marker=dict(size=9, color='rgba(120,120,120,0.35)', symbol='square')))
    traces.append(go.Scatter(x=[None], y=[None], mode='markers', name='Human annotation (red bar)',
                             marker=dict(size=13, color='rgba(220,30,30,0.35)', symbol='square',
                                         line=dict(color='red', width=2))))
    if gap_flagged:
        traces.append(go.Scatter(x=[None], y=[None], mode='lines', name=f'Mention gap > {GAP_FLAG_DAYS} days',
                                 meta='pipeline', line=dict(color='#555', width=2, dash='dot')))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=f"Patient {html_mod.escape(str(pid))}", font=dict(size=14, color='#333')),
        xaxis=dict(title='Date', showgrid=True, gridcolor='rgba(0,0,0,0.08)', type='date'),
        yaxis=dict(title='Drug', tickmode='array', tickvals=list(range(len(med_order))),
                   ticktext=[_fmt_med(m) for m in med_order], showgrid=True, gridcolor='rgba(0,0,0,0.08)'),
        shapes=shapes, height=max(400, 80 + len(med_order) * 55), template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1, font=dict(size=11)),
        margin=dict(l=190, r=20, t=80, b=60), hovermode='closest')
    return json.loads(fig.to_json()), _episode_items(pred, gold, rec), colour


def _episode_items(pred, gold, rec):
    """
    Pipeline and human-annotated episodes as data, for the episode panel and the
    review.  A human episode without a recorded STOP_DATE gets a provisional end
    (the last mention of its drug before its next episode of that drug), drawn
    dashed and flagged as not recorded ('ek': False), so it can be edited.
    """
    items = []
    for p in pred.sort_values('order').to_dict('records'):
        n = int(p['order']) + 1
        items.append({'src': 'pipeline', 'n': n, 'g': _fmt_med(p['drug']), 's': _iso(p['start']),
                      'e': _iso(p['end']), 'm': _metrics_text(p, html=True)})
    gold = gold.sort_values(['order', 'start'], na_position='last')
    for g in gold.to_dict('records'):
        raw = g.get('drug_raw')
        end, known = g['stop'], pd.notna(g['stop'])
        if not known and pd.notna(g['start']):
            later = gold.loc[(gold['drug'] == g['drug']) & (gold['start'] > g['start']), 'start']
            until = later.min() if len(later) else pd.Timestamp.max
            dates = rec.loc[(rec['drug'] == g['drug']) & (rec['date'] >= g['start']) & (rec['date'] < until), 'date']
            end = dates.max() if len(dates) else g['start']
        items.append({'src': 'human', 'n': None if pd.isna(g['order']) else float(g['order']),
                      'g': _fmt_med(g['drug']) if pd.notna(g['drug']) else '?',
                      's': _iso(g['start']), 'e': _iso(end), 'ek': bool(known),
                      'raw': raw if isinstance(raw, str) and raw.strip().lower() != str(g['drug']).lower() else ''})
    for it in items:   # stable id of an episode on this page, used by the review
        num = '' if it['n'] is None else f"{it['n']:g}"
        it['k'] = '|'.join([it['src'], num, it['g'], it['s'] or ''])
    return items


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def build_payload(ids, records, gold, pred, snippets):
    """
    ids      patients to include, in page order
    records  common-patient records: patient_id, row_id, date (parsed), drug, drug_name, used
    gold     human-annotated episodes: patient_id, drug, start, stop, order, drug_raw
    pred     pipeline episodes: patient_id, drug, start, end, order, n_mentions, purity, max_gap_days
    """
    keep = set(ids)
    rec_by = dict(tuple(records[records['patient_id'].isin(keep)].groupby('patient_id')))
    gold_by = dict(tuple(gold[gold['patient_id'].isin(keep)].groupby('patient_id')))
    pred_by = dict(tuple(pred[pred['patient_id'].isin(keep)].groupby('patient_id')))
    empty_r, empty_g, empty_p = records.iloc[0:0], gold.iloc[0:0], pred.iloc[0:0]

    figs, episodes, mentions = {}, {}, {}
    shown = records[records['patient_id'].isin(keep)]
    srcs = (shown['source_table'] if 'source_table' in shown else pd.Series('', index=shown.index))
    srcs = srcs.map(lambda v: _text(v) or NO_SOURCE).value_counts().index.tolist()
    symbol_of = {x: SOURCE_SYMBOLS[i % len(SOURCE_SYMBOLS)] for i, x in enumerate(srcs)}
    for k, pid in enumerate(ids):
        print(f"  viewer: patient {k + 1}/{len(ids)} ...", end='\r')
        r = rec_by.get(pid, empty_r)
        fig, items, colour = make_patient_figure(pid, r, gold_by.get(pid, empty_g), pred_by.get(pid, empty_p),
                                                symbol_of)
        figs[pid] = fig
        episodes[pid] = items
        mentions[pid] = [{'i': int(x['row_id']), 'd': _iso(x['date']), 'g': _fmt_med(x['drug']),
                          'raw': _text(x['drug_name']),
                          'c': colour.get(x['drug'], '#888'), 'tx': snippets.get(int(x['row_id'])),
                          'src': _text(x.get('source_table')) or NO_SOURCE,
                          'dz': _text(x.get('dose')), 'dp': _depot(x.get('Depot'))}
                         for x in r.sort_values(['date', 'row_id']).to_dict('records')
                         if pd.notna(x['date']) and pd.notna(x['drug'])]
    print()
    return {'figs': figs, 'episodes': episodes, 'mentions': mentions}


def write_viewer(path, payload, ids, meta):
    from plotly.offline import get_plotlyjs

    data = json.dumps({'ids': list(ids), **payload, 'meta': meta}, ensure_ascii=False,
                      separators=(',', ':')).replace('</', '<\\/')   # '</' in a snippet would end the block
    parts = {'__SUB__': meta['sub'], '__DATA__': data, '__PLOTLY__': get_plotlyjs(),
             '__GAP__': str(GAP_FLAG_DAYS)}
    html = re.sub('|'.join(parts), lambda mo: parts[mo.group(0)], HTML_TEMPLATE)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"  viewer: {path} ({len(ids)} patients, {len(html) / 2**20:.1f} MB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>Episode Timeline Viewer</title>
  <script>__PLOTLY__</script>
  <style>
    body { font-family: Arial, sans-serif; margin: 20px; background: #f4f6f9; }
    h1   { color: #2c3e50; margin-bottom: 4px; }
    p.sub { color: #555; margin-bottom: 16px; font-size: 13px; }
    .legend-row, .controls {
      display: flex; gap: 22px; align-items: center; flex-wrap: wrap;
      background: white; padding: 12px 18px; border-radius: 8px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.1); margin-bottom: 14px;
    }
    .controls { gap: 12px; }
    .li { display: flex; align-items: center; gap: 7px; font-size: 12px; color: #333; }
    .sw { width: 20px; height: 14px; border-radius: 3px; }
    .vl { width: 4px; height: 18px; border-radius: 2px; }
    .controls label { font-weight: bold; color: #444; font-size: 13px; }
    select { padding: 7px 11px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; min-width: 220px; cursor: pointer; }
    button { padding: 7px 15px; background: #3a7bd5; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 13px; }
    button:hover { background: #2d62ae; }
    button.ghost { background: #eef2f8; color: #2d62ae; }
    button.ghost:hover { background: #dde6f3; }
    button.on { background: #c0392b; color: #fff; }
    button.small { padding: 2px 8px; font-size: 12px; }
    .badge { background: #3a7bd5; color: white; border-radius: 12px; padding: 2px 10px; font-size: 12px; margin-left: 4px; }
    input[type=text], input[type=date] { padding: 4px 7px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; }
    #rv-status { font-size: 12px; padding: 3px 9px; border-radius: 10px; background: #eee; color: #555; }
    #rv-status.ok { background: #e3f4ea; color: #176d3b; } #rv-status.err { background: #fde8e6; color: #9b2c22; }
    #plot-container { background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); padding: 10px; }
    .tool { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; font-size: 13px; padding: 2px 6px 6px; }
    #hint { color: #2d62ae; font-size: 12px; }
    /* The red bars are moved and resized by this page's own mouse handling (see
       barAt), so Plotly's shapes never take the mouse. */
    #main-plot .shapelayer path { pointer-events: none !important; }
    #episode-panel, #mention-panel { background: white; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1);
      padding: 14px 20px; margin-top: 14px; font-size: 13px; color: #333; }
    .eps-h { margin: 12px 0 4px; } .eps-h:first-child { margin-top: 0; }
    .ep { border-left: 4px solid #e6a0a0; padding: 5px 10px; margin: 5px 0; background: #fafbfc; border-radius: 4px;
          display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    .ep.changed { border-left-color: #b9770e; } .ep.added { border-left-color: #1e8a4c; }
    .ep.removed { border-left-color: #999; color: #888; }
    .ep.pipe { border-left-color: #b8bff5; display: block; line-height: 1.6; }
    .unk { font-size: 12px; color: #555; white-space: nowrap; }
    .ep input[type=date]:disabled { color: #999; font-style: italic; }
    .chip { font-size: 11px; padding: 1px 7px; border-radius: 9px; background: #eee; color: #555; }
    .chip.changed { background: #fff1d6; color: #8a5a00; } .chip.added { background: #e3f4ea; color: #176d3b; }
    .done-row { margin-top: 12px; padding-top: 10px; border-top: 1px solid #eee; display: flex; gap: 12px; align-items: center; }
    .mhead { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
    .mhead select { min-width: 180px; }
    .mn { border-left: 4px solid #ccc; padding: 6px 10px; margin: 6px 0; background: #fafbfc; border-radius: 4px; }
    .mn.flash { box-shadow: 0 0 0 3px #f7d774; }
    .mn .d { font-weight: bold; margin-right: 8px; }
    .mn .dose { color: #333; margin-left: 4px; }
    .mn .tag { font-size: 11px; padding: 1px 7px; border-radius: 9px; margin-left: 6px; white-space: nowrap; }
    .mn .tag.src { background: #e4ecf7; color: #234a7a; }
    .mn .tag.depot { background: #f3e6f7; color: #6a2a80; }
    .mn .tx { margin-top: 4px; font: 12.5px/1.55 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; word-wrap: break-word; color: #2c2c2a; }
    mark { background: #fdf1ba; padding: 0 1px; }
    .muted { color: #888; }
    dialog { max-width: 660px; border: none; border-radius: 10px; box-shadow: 0 8px 40px rgba(0,0,0,.3); padding: 18px 24px; font-size: 14px; line-height: 1.5; }
  </style>
</head>
<body>
<h1>Episode Timeline Viewer</h1>
<p class="sub">
  __SUB__
  <span class="badge">Interactive — zoom · pan · hover</span>
  <br><span style="font-size:12px;color:#777">
    Red bars are the human annotation; tick "show algorithm episodes" to compare with the algorithm. Click a mention to open its snippet below; zoom into the plot to list only the mentions of that period.
    To correct the human annotation, enter your initials and see "How to review".
  </span>
</p>

<div class="legend-row">
  <strong style="font-size:13px">Legend:</strong>
  <div class="li"><div class="sw" style="background:rgba(220,30,30,0.28);border:2px solid red;"></div>Human annotation (dashed: no stop date)</div>
  <div class="li"><div class="sw" style="border:1.5px dashed rgba(220,30,30,0.45);"></div>Its original position, before your change</div>
  <div class="li"><div style="width:10px;height:10px;border-radius:50%;background:#636efa;opacity:0.85;"></div>Mentions (marker shape = source_table)</div>
  <div class="li"><div style="width:20px;height:6px;border-radius:2px;background:rgba(80,95,125,0.20);border:1px solid rgba(80,95,125,0.6);"></div>
    Algorithm episode (only with "show algorithm episodes"; dotted: mention gap &gt; __GAP__ days)</div>
</div>

<div class="controls">
  <label for="who">Reviewer:</label>
  <input type="text" id="who" placeholder="your initials" size="10">
  <span id="rv-status">enter your initials to correct the annotation</span>
  <span id="rv-progress" style="color:#666;font-size:13px;"></span>
  <span style="flex:1"></span>
  <button class="ghost" id="rv-help">How to review</button>
  <button class="ghost" id="rv-import-btn">Import CSV</button>
  <input type="file" id="rv-import" accept=".csv" hidden>
  <button id="rv-export">Export CSV</button>
</div>

<dialog id="help">
  <h3 style="margin-top:0">How to review</h3>
  <p>Each <b style="color:red">red bar</b> is one episode in the human annotation, above its drug's row: the
     <b>left edge is the start</b> and the <b>right edge is the end</b>. A dashed outline means the annotation has
     no stop date. After you change or remove an episode, a faint dashed outline shows where it was.
     The algorithm's episodes are hidden so they do not steer the review; tick <b>show algorithm episodes</b> to compare
     (thin faint bars under the dots). Each marker is one record; its shape shows its source_table.
     Click one to find it in the list under the plot, where you can also show one source only.</p>
  <ul>
    <li><b>Change the dates</b>: drag a red bar's left edge (start) or right edge (end); drag its middle to move it.</li>
    <li><b>Add an episode</b>: press <b>Add episode</b>, then drag along the drug's row from the start to the end.</li>
    <li><b>Split an episode</b> (it stopped and a new one started): press <b>Add episode</b>, then click inside the bar
        where the new episode starts.</li>
    <li><b>Remove an episode</b>: <b>remove</b> in the list under the plot.</li>
    <li><b>Exact dates</b>: type them in the list under the plot.</li>
    <li><b>End not known</b> (the notes do not say when it stopped): tick <b>end unknown</b> next to the episode in the
        list. Its bar turns dashed; the bar's length then only shows it, it is not saved as a stop date.</li>
  </ul>
  <p>Leave correct episodes as they are. When a patient is finished, tick <b>I have reviewed this patient</b>
     (this also records "no change"). Your work is saved in this browser; use <b>Export CSV</b> regularly and
     return the file. <b>Import CSV</b> continues from an exported file, for example on another computer.</p>
  <p><button id="help-close">Close</button></p>
</dialog>

<div class="controls">
  <label for="ptSel">Patient:</label>
  <select id="ptSel"></select>
  <button id="prev">&#8592; Prev</button>
  <button id="next">Next &#8594;</button>
  <span id="pt-counter" style="color:#666;font-size:13px;"></span>
</div>

<div id="plot-container">
  <div class="tool">
    <button class="ghost small" id="m-move">Move / zoom</button>
    <button class="ghost small" id="m-add">Add episode</button>
    <span id="hint"></span>
    <span style="flex:1"></span>
    <label style="font-size:13px" title="Hidden by default so the review is not steered by the algorithm">
      <input type="checkbox" id="show-pipe"> show algorithm episodes</label>
    <span style="flex:1"></span>
    <button class="ghost small" id="pt-reset">undo all changes for this patient</button>
  </div>
  <div id="main-plot"></div>
</div>
<div id="episode-panel"></div>
<div id="mention-panel">
  <div class="mhead">
    <b>Mentions</b>
    <select id="drugSel"></select>
    <select id="srcSel"></select>
    <span id="m-count" class="muted"></span>
  </div>
  <div id="mentions"></div>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
var D = JSON.parse(document.getElementById('payload').textContent);
var ids = D.ids, cur = null, limit = 400;

function $(s) { return document.querySelector(s); }
function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
  return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]; }); }
function reEsc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
function hl(t, names) {
  var alt = names.filter(Boolean).map(function (n) { return reEsc(esc(n)); }).join('|');
  return alt ? esc(t).replace(new RegExp('(' + alt + ')', 'gi'), '<mark>$1</mark>') : esc(t);
}
function iso(x) { return String(x).slice(0, 10); }
function days(a, b) { return Math.round((Date.parse(iso(b)) - Date.parse(iso(a))) / 864e5); }
function nowIso() { return new Date().toISOString(); }

// ------------------------------------------------------------------ review state
// S.patients[brcid] = {done, at, eps: [{id, g, s, e, ek, ok, on, os, oe, oek}], removed: [...]}
//   s/e/ek       current start, end, end recorded?
//   ok/on/os/oe/oek  the original annotated episode (absent for an added one)
var KEY = 'epreview:v2:' + (D.meta.tag || 'page');
var S = (function () { try { var t = localStorage.getItem(KEY); if (t) return JSON.parse(t); } catch (e) {} return {reviewer: '', patients: {}}; })();
var MODE = 'move', NAMES = [], wired = false, busy = false, seq = 0;

function setStatus(msg, cls) { var el = $('#rv-status'); el.textContent = msg; el.className = cls || ''; }
function save() {
  S.updated = nowIso();
  var ok = false;
  try { localStorage.setItem(KEY, JSON.stringify(S)); ok = true; } catch (e) {}
  if (!ok) setStatus('NOT saved in this browser — use Export CSV now', 'err');
  renderProgress();
}
function needWho() { if (S.reviewer) return false; $('#who').focus(); setStatus('enter your initials first', 'err'); return true; }
function ticks(pid) { return (D.figs[pid].layout.yaxis || {}).ticktext || []; }
function newId() { seq += 1; return 'n' + Date.now().toString(36) + seq; }
function origEps(pid) {
  return (D.episodes[pid] || []).filter(function (it) { return it.src === 'human' && it.s && it.g !== '?'; })
    .map(function (it, i) {
      var e = it.e || it.s, ek = it.ek !== false;
      return {id: 'o' + i, g: it.g, s: it.s, e: e, ek: ek, ok: it.k, on: it.n, os: it.s, oe: e, oek: ek};
    });
}
function epsOf(pid) { return S.patients[pid] ? S.patients[pid].eps : origEps(pid); }
function edit(pid) {
  if (needWho()) return null;
  var st = S.patients[pid] || (S.patients[pid] = {done: false, eps: origEps(pid), removed: []});
  st.at = nowIso();
  return st;
}
function changeOf(ep) {
  if (!ep.ok) return 'added';
  return ep.s === ep.os && ep.e === ep.oe && ep.ek === ep.oek ? 'unchanged' : 'changed';
}
function findEp(st, id) { return st.eps.filter(function (e) { return e.id === id; })[0]; }
function removeEp(st, ep) {
  st.eps.splice(st.eps.indexOf(ep), 1);
  if (ep.ok) st.removed.push({g: ep.g, ok: ep.ok, on: ep.on, os: ep.os, oe: ep.oe, oek: ep.oek});
}
function after(msg) { if (msg) setStatus(msg, 'ok'); save(); drawPlot(); renderEpisodes(); }

// ------------------------------------------------------------------ timeline
function drawPlot() {
  var f = D.figs[cur], tt = ticks(cur), shapes = [], st = S.patients[cur];
  // Faint dashed outline where an original annotated episode was before it was changed or removed.
  if (st) st.eps.filter(function (ep) { return changeOf(ep) === 'changed'; }).concat(st.removed).forEach(function (o) {
    var y = tt.indexOf(o.g); if (y < 0 || !o.os) return;
    shapes.push({type: 'rect', x0: o.os, x1: o.oe > o.os ? o.oe : plusDay(o.os), y0: y + 0.08, y1: y + 0.42, layer: 'below',
                 fillcolor: 'rgba(0,0,0,0)', line: {color: 'rgba(220,30,30,0.45)', width: 1.5, dash: 'dot'}, name: 'ghost'});
  });
  // One bar per annotated episode, above the drug's dots: left edge = start,
  // right edge = end; dashed outline = no stop date recorded.
  epsOf(cur).forEach(function (ep) {
    var y = tt.indexOf(ep.g); if (y < 0) return;
    var x1 = ep.e > ep.s ? ep.e : new Date(Date.parse(ep.s) + 864e5).toISOString().slice(0, 10);
    shapes.push({type: 'rect', x0: ep.s, x1: x1, y0: y + 0.08, y1: y + 0.42, layer: 'above',
                 fillcolor: 'rgba(220,30,30,0.28)', line: {color: 'red', width: 2, dash: ep.ek ? 'solid' : 'dash'},
                 name: 'ep:' + ep.id});
  });
  NAMES = shapes.map(function (s) { return s.name; });
  var layout = JSON.parse(JSON.stringify(f.layout));
  layout.shapes = shapes;
  layout.dragmode = MODE === 'add' ? 'drawrect' : 'zoom';
  layout.uirevision = cur;
  layout.newshape = {line: {color: 'red', width: 2}, fillcolor: 'rgba(220,30,30,0.28)', opacity: 1};
  busy = true;
  var data = f.data.map(function (t) {      // the algorithm's traces only with "show algorithm episodes"
    return t.meta === 'pipeline' ? Object.assign({}, t, {visible: S.showPipe ? true : false}) : t; });
  Plotly.react('main-plot', data, layout, {responsive: true, displayModeBar: true})
    .then(function () { busy = false; });
  if (!wired) {
    wired = true;
    var el = $('#main-plot');
    el.on('plotly_click', function (ev) {
      var pt = ev.points && ev.points[0]; if (!pt || pt.customdata == null || MODE === 'add') return;
      jumpTo(pt.customdata);
    });
    el.on('plotly_relayout', onRelayout);
  }
}
function onRelayout(ev) {
  if (!ev) return;
  if (setWindow(ev)) return;                         // zoom / pan / double-click: only the time window changed
  if (busy) return;
  if (ev.shapes) {                                   // a line was drawn, or one was erased
    var fresh = ev.shapes.filter(function (s) { return !s.name; });
    if (fresh.length) return onDraw(fresh[fresh.length - 1]);
    var now = ev.shapes.map(function (s) { return s.name; });
    var gone = NAMES.filter(function (n) { return n && n.indexOf('ep:') === 0 && now.indexOf(n) < 0; });
    if (gone.length) return onErase(gone[0]);
    return;
  }
  var moved = {};                                     // a red bar was moved or resized
  Object.keys(ev).forEach(function (k) {
    var m = k.match(/^shapes\[(\d+)\]\.(x0|x1)$/); if (!m) return;
    var nm = NAMES[+m[1]]; if (!nm || nm.indexOf('ep:') !== 0) return;
    (moved[nm] = moved[nm] || {})[m[2]] = iso(ev[k]);
  });
  var names = Object.keys(moved); if (!names.length) return;
  var st = edit(cur); if (!st) return drawPlot();
  names.forEach(function (nm) {
    var ep = findEp(st, nm.split(':')[1]), mv = moved[nm]; if (!ep) return;
    if (mv.x0) ep.s = mv.x0;                 // left edge (or the whole bar) moved
    if (mv.x1) ep.e = mv.x1;
    if (mv.x1 && !mv.x0) ep.ek = true;       // the end itself was set
    if (ep.e < ep.s) { var t = ep.s; ep.s = ep.e; ep.e = t; }
  });
  after('episode dates changed');
}
function onDraw(sh) {
  var L = $('#main-plot')._fullLayout;
  if (Math.abs(L.xaxis.d2p(sh.x1) - L.xaxis.d2p(sh.x0)) < 8) return drawPlot();   // a click: see onAddClick
  var st = edit(cur); if (!st) return drawPlot();
  var tt = ticks(cur), y = Math.round((sh.y0 + sh.y1) / 2);
  if (y < 0 || y >= tt.length) { setStatus('draw on a drug\'s row', 'err'); return drawPlot(); }
  var g = tt[y], a = iso(sh.x0), b = iso(sh.x1);
  if (a > b) { var t = a; a = b; b = t; }
  st.eps.push({id: newId(), g: g, s: a, e: b, ek: true});
  after('episode added: ' + g + ' ' + a + ' → ' + b);
}
// In "Add episode" mode a plain click on a bar splits that episode: a new
// episode starts at that date.  Plotly reports drags, not clicks, so the click
// is read here and turned into a date and a drug row.
var downAt = null;
function onAddClick(ev) {
  var el = $('#main-plot'), L = el._fullLayout, box = el.querySelector('.nsewdrag');
  if (!box) return;
  var r = box.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  if (px < 0 || py < 0 || px > r.width || py > r.height) return;
  var st = edit(cur); if (!st) return;
  var tt = ticks(cur), y = Math.round(L.yaxis.p2d(py)), d = iso(new Date(L.xaxis.p2d(px)).toISOString());
  if (y < 0 || y >= tt.length) return;
  var g = tt[y], ep = st.eps.filter(function (e) { return e.g === g && e.s < d && d < e.e; })[0];
  if (!ep) { setStatus('click inside an episode to split it, or drag along a row to add one', 'err'); return; }
  st.eps.push({id: newId(), g: g, s: d, e: ep.e, ek: ep.ek});
  ep.e = d; ep.ek = true;
  after('episode split at ' + d);
}
$('#main-plot').addEventListener('mousedown', function (ev) { downAt = [ev.clientX, ev.clientY]; }, true);

// Move mode: the red bar under the mouse, and which part of it -- near the left
// edge 's' (start), near the right edge 'e' (end), otherwise 'm' (the whole bar).
var EDGE_PX = 7, bar = null;
function plusDay(d) { return new Date(Date.parse(d) + 864e5).toISOString().slice(0, 10); }
function barAt(ev) {
  var el = $('#main-plot'), L = el._fullLayout, box = el.querySelector('.nsewdrag');
  if (!box || !L) return null;
  var r = box.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  if (mx < -EDGE_PX || my < 0 || mx > r.width + EDGE_PX || my > r.height) return null;
  var v = L.yaxis.p2d(my), tt = ticks(cur), hit = null;
  epsOf(cur).forEach(function (ep) {
    var row = tt.indexOf(ep.g); if (row < 0 || v < row + 0.04 || v > row + 0.46) return;
    var x0 = L.xaxis.d2p(ep.s), x1 = L.xaxis.d2p(ep.e > ep.s ? ep.e : plusDay(ep.s));
    if (mx < x0 - EDGE_PX || mx > x1 + EDGE_PX) return;
    var ds = Math.abs(mx - x0), de = Math.abs(mx - x1);
    var part = ds <= EDGE_PX || de <= EDGE_PX ? (ds <= de ? 's' : 'e') : 'm';
    hit = {id: ep.id, part: part, s: ep.s, e: ep.e, x0: x0, x1: x1, cx: ev.clientX};
  });
  return hit;
}
function pxToDate(px) { return iso(new Date($('#main-plot')._fullLayout.xaxis.p2d(px)).toISOString()); }
function barDates(b, ev) {
  var dx = ev.clientX - b.cx, s = b.s, e = b.e;
  if (b.part !== 'e') s = pxToDate(b.x0 + dx);
  if (b.part !== 's') e = pxToDate(b.x1 + dx);
  return s <= e ? [s, e] : [e, s];
}
$('#main-plot').addEventListener('mousedown', function (ev) {
  if (MODE !== 'move' || ev.button !== 0) return;
  var hit = barAt(ev); if (!hit) return;               // not on a bar: Plotly zooms / pans as usual
  ev.stopPropagation(); ev.preventDefault();
  if (needWho()) return;
  bar = hit; bar.idx = NAMES.indexOf('ep:' + hit.id); busy = true;
}, true);
document.addEventListener('mousemove', function (ev) {
  var box = $('#main-plot .nsewdrag');
  if (bar) {                                           // live preview while dragging
    var d = barDates(bar, ev), upd = {};
    upd['shapes[' + bar.idx + '].x0'] = d[0]; upd['shapes[' + bar.idx + '].x1'] = d[1] > d[0] ? d[1] : plusDay(d[0]);
    Plotly.relayout('main-plot', upd);
    $('#hint').textContent = (bar.part === 's' ? 'start ' + d[0] : bar.part === 'e' ? 'end ' + d[1] : d[0] + ' → ' + d[1]);
    return;
  }
  if (MODE !== 'move' || !box || !cur) return;
  var hit = barAt(ev);
  box.style.cursor = hit ? (hit.part === 'm' ? 'grab' : 'ew-resize') : '';
});
document.addEventListener('mouseup', function (ev) {
  if (!bar) return;
  var b = bar, d = barDates(b, ev); bar = null;
  var st = edit(cur); if (!st) { busy = false; return drawPlot(); }
  var ep = findEp(st, b.id); if (!ep) { busy = false; return drawPlot(); }
  if (d[0] === ep.s && d[1] === ep.e) { busy = false; setMode('move'); return; }
  ep.s = d[0]; ep.e = d[1];
  if (b.part === 'e') ep.ek = true;                    // the end itself was set
  busy = false;
  after(b.part === 's' ? 'start moved to ' + ep.s : b.part === 'e' ? 'end moved to ' + ep.e : 'episode moved');
  setMode('move');
});
$('#main-plot').addEventListener('click', function (ev) {   // Plotly keeps mouseup for itself during a drag
  if (MODE !== 'add' || !downAt) return;
  var moved = Math.abs(ev.clientX - downAt[0]) + Math.abs(ev.clientY - downAt[1]);
  downAt = null;
  if (moved < 6) onAddClick(ev);
}, true);
function onErase(nm) {
  var st = edit(cur); if (!st) return drawPlot();
  var ep = findEp(st, nm.split(':')[1]); if (!ep) return drawPlot();
  removeEp(st, ep);
  after('episode removed');
}
function setMode(m) {
  MODE = m;
  $('#m-move').classList.toggle('on', m === 'move'); $('#m-add').classList.toggle('on', m === 'add');
  $('#main-plot').classList.toggle('mode-move', m === 'move'); $('#main-plot').classList.toggle('mode-add', m === 'add');
  $('#hint').textContent = m === 'add' ? 'drag along a drug\'s row from start to end to add an episode; click inside a red bar to split it' :
                          'drag a red bar\'s left edge (start) or right edge (end), or its middle to move it';
  if (cur) drawPlot();
}

// ------------------------------------------------------------------ episode panel
function renderEpisodes() {
  var st = S.patients[cur], eps = epsOf(cur).slice().sort(function (a, b) {
    return a.g < b.g ? -1 : a.g > b.g ? 1 : (a.s < b.s ? -1 : 1); });
  var h = '<div class="eps-h"><b>Human-annotated episodes</b> <span class="muted" style="font-size:12px">' +
          'edit on the timeline, or type exact dates here</span></div>';
  h += eps.length ? eps.map(function (ep) {
    var c = changeOf(ep);
    return '<div class="ep ' + c + '"><b style="min-width:120px">' + esc(ep.g) + '</b>' +
      '<input type="date" data-id="' + ep.id + '" data-f="s" value="' + esc(ep.s) + '"> &rarr; ' +
      '<input type="date" data-id="' + ep.id + '" data-f="e" value="' + esc(ep.e) + '"' +
        (ep.ek ? '' : ' disabled title="end unknown: the dashed bar is drawn to this date only to show it"') + '>' +
      '<label class="unk"><input type="checkbox" data-id="' + ep.id + '" data-f="unk"' + (ep.ek ? '' : ' checked') +
        '> end unknown</label>' +
      '<span class="chip ' + c + '">' + c + '</span>' +
      (c === 'changed' ? '<span class="muted" style="font-size:12px">was ' + esc(ep.os) + ' → ' + (ep.oek ? esc(ep.oe) : 'end unknown') + '</span>' : '') +
      '<span style="flex:1"></span><button class="ghost small" data-rm="' + ep.id + '">remove</button></div>';
  }).join('') : '<span class="muted">No human-annotated episodes.</span>';
  ((st && st.removed) || []).forEach(function (r, i) {
    h += '<div class="ep removed"><s>' + esc(r.g) + ' ' + esc(r.os) + ' → ' + esc(r.oe) + '</s> removed' +
         '<span style="flex:1"></span><button class="ghost small" data-restore="' + i + '">restore</button></div>';
  });
  var pipe = S.showPipe ? (D.episodes[cur] || []).filter(function (it) { return it.src === 'pipeline'; }) : null;
  if (pipe) h += '<div class="eps-h"><b>Algorithm episodes</b> <span class="muted" style="font-size:12px">for reference · ' +
       'mentions = records of this drug in the window · purity = share of the window\'s records that are this drug · ' +
       'max gap = longest stretch with no mention</span></div>';
  if (pipe) h += pipe.length ? pipe.map(function (it) {
    return '<div class="ep pipe"><b>' + esc(it.g) + '</b> ep.' + esc(it.n) + ': ' + esc(it.s || '?') + ' &rarr; ' +
           esc(it.e || 'ongoing') + (it.m ? '<br><span style="color:#666;font-size:12px">' + it.m + '</span>' : '') + '</div>';
  }).join('') : '<span class="muted">No predicted episodes.</span>';
  h += '<div class="done-row"><label><input type="checkbox" id="pt-done"' + (st && st.done ? ' checked' : '') +
       '> <b>I have reviewed this patient</b></label><button id="next2">Next patient &#8594;</button></div>';
  $('#episode-panel').innerHTML = h;
}
$('#episode-panel').addEventListener('click', function (e) {
  var t = e.target, st;
  if (t.id === 'next2') { navigate(1); window.scrollTo(0, 0); return; }
  if (t.dataset.rm) {
    st = edit(cur); if (!st) return;
    var ep = findEp(st, t.dataset.rm); if (ep) { removeEp(st, ep); after('episode removed'); }
  } else if (t.dataset.restore != null) {
    st = edit(cur); if (!st) return;
    var r = st.removed.splice(+t.dataset.restore, 1)[0];
    st.eps.push({id: newId(), g: r.g, s: r.os, e: r.oe, ek: r.oek, ok: r.ok, on: r.on, os: r.os, oe: r.oe, oek: r.oek});
    after('episode restored');
  }
});
$('#episode-panel').addEventListener('change', function (e) {
  var t = e.target, st;
  if (t.id === 'pt-done') {
    st = edit(cur); if (!st) { t.checked = false; return; }
    st.done = t.checked; save(); return;
  }
  if (!t.dataset.id) return;
  if (t.dataset.f === 's' && !t.value) return renderEpisodes();     // a start date is required
  st = edit(cur); if (!st) return renderEpisodes();
  var ep = findEp(st, t.dataset.id); if (!ep) return;
  if (t.dataset.f === 'unk') {                     // end unknown: keep the bar's length, mark the end as not recorded
    ep.ek = !t.checked;
    return after(t.checked ? 'end set to unknown' : 'end set to ' + ep.e);
  }
  if (t.dataset.f === 'e' && !t.value) { ep.ek = false; return after('end set to unknown'); }   // cleared = unknown
  if (t.dataset.f === 's') ep.s = t.value; else { ep.e = t.value; ep.ek = true; }
  if (ep.e < ep.s) { var x = ep.s; ep.s = ep.e; ep.e = x; }
  after('dates updated');
});

// ------------------------------------------------------------------ progress, export, import
function renderProgress() {
  var done = ids.filter(function (b) { return S.patients[b] && S.patients[b].done; }).length;
  $('#rv-progress').textContent = done + ' of ' + ids.length + ' patients reviewed';
  var sel = $('#ptSel');
  for (var i = 0; i < sel.options.length; i++) {
    var b = sel.options[i].value;
    sel.options[i].textContent = 'Patient ' + b + (S.patients[b] && S.patients[b].done ? '  ✓' : '');
  }
}
var COLS = ['reviewer', 'brcid', 'drug', 'start', 'end', 'end_recorded', 'change', 'original_episode',
            'original_start', 'original_end', 'original_end_recorded', 'patient_reviewed', 'saved_at', 'page', 'page_built'];
function csvCell(v) { v = v == null ? '' : String(v); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function yn(b) { return b ? 'yes' : 'no'; }
function exportCsv() {
  if (needWho()) return;
  var rows = [COLS.join(',')], n = 0;
  // every patient reviewed in this browser, whichever page it was on
  Object.keys(S.patients).sort().forEach(function (pid) {
    var st = S.patients[pid], tail = [yn(st.done), st.at, D.meta.tag, D.meta.built];
    function push(r) { rows.push([S.reviewer, pid].concat(r, tail).map(csvCell).join(',')); }
    st.eps.forEach(function (ep) {
      push([ep.g, ep.s, ep.e, yn(ep.ek), changeOf(ep), ep.ok ? ep.on : '', ep.ok ? ep.os : '', ep.ok ? ep.oe : '', ep.ok ? yn(ep.oek) : '']);
    });
    st.removed.forEach(function (r) { push([r.g, '', '', '', 'removed', r.on, r.os, r.oe, yn(r.oek)]); });
    if (!st.eps.length && !st.removed.length) push(['', '', '', '', 'none', '', '', '', '']);
    n += 1;
  });
  var a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], {type: 'text/csv'}));
  a.download = 'episode_review_' + S.reviewer.replace(/[^A-Za-z0-9_-]/g, '_') + '_' +
               new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-') + '.csv';
  document.body.appendChild(a); a.click();
  setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  setStatus('exported ' + n + ' patients', 'ok');
}
function parseCsv(text) {
  var rows = [], row = [], f = '', q = false;
  for (var i = 0; i < text.length; i++) {
    var c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(f); f = ''; }
    else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(f); rows.push(row); row = []; f = ''; }
    else f += c;
  }
  if (f !== '' || row.length) { row.push(f); rows.push(row); }
  return rows;
}
function importCsv(text) {
  var rows = parseCsv(text.replace(/^\ufeff/, '')), head = rows.shift() || [], ix = {}, got = {};
  head.forEach(function (h, i) { ix[h.trim()] = i; });
  if (ix.brcid == null || ix.change == null) { setStatus('not an export from this page', 'err'); return; }
  rows.forEach(function (r) {
    if (r.length < head.length) return;
    var g = function (c) { return ix[c] == null ? '' : r[ix[c]]; };
    var pid = g('brcid'), st = got[pid] || (got[pid] = {done: false, eps: [], removed: [], at: g('saved_at')});
    if (!S.reviewer && g('reviewer')) S.reviewer = g('reviewer');
    st.done = st.done || g('patient_reviewed') === 'yes';
    var on = g('original_episode'), orig = on !== '' ? {ok: ['human', on, g('drug'), g('original_start')].join('|'),
      on: isNaN(+on) ? on : +on, os: g('original_start'), oe: g('original_end'), oek: g('original_end_recorded') === 'yes'} : {};
    if (g('change') === 'removed') st.removed.push(Object.assign({g: g('drug')}, orig));
    else if (g('change') !== 'none') st.eps.push(Object.assign({id: newId(), g: g('drug'), s: g('start'), e: g('end'),
                                                               ek: g('end_recorded') === 'yes'}, orig));
  });
  Object.keys(got).forEach(function (pid) { S.patients[pid] = got[pid]; });
  $('#who').value = S.reviewer; save(); drawPlot(); renderEpisodes();
  setStatus('imported ' + Object.keys(got).length + ' patients', 'ok');
}

// ------------------------------------------------------------------ navigation and mentions
// The mention list follows the time window shown in the plot: zoom or pan to read the
// snippets of that period only; double-click the plot (or "show all dates") to see all.
var WIN = null;
function setWindow(ev) {
  var a = ev['xaxis.range[0]'], b = ev['xaxis.range[1]'];
  if (a == null && ev['xaxis.range']) { a = ev['xaxis.range'][0]; b = ev['xaxis.range'][1]; }
  if (a != null && b != null) { WIN = [iso(a), iso(b)]; }
  else if (ev['xaxis.autorange']) { WIN = null; }
  else return false;
  limit = 400; renderMentions();
  return true;
}
function showPatient(id) {
  id = String(id); if (!D.figs[id]) return;
  cur = id; limit = 400; WIN = null;
  if (S.last !== id) { S.last = id; try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} }
  drawPlot();
  $('#ptSel').value = id;
  $('#pt-counter').textContent = 'Patient ' + (ids.indexOf(id) + 1) + ' of ' + ids.length;
  renderEpisodes();
  var drugs = [];
  (D.mentions[id] || []).forEach(function (m) { if (drugs.indexOf(m.g) < 0) drugs.push(m.g); });
  $('#drugSel').innerHTML = '<option value="">all drugs</option>' +
    drugs.map(function (g) { return '<option value="' + esc(g) + '">' + esc(g) + '</option>'; }).join('');
  var srcs = {};                                   // source_table values of this patient, with counts
  (D.mentions[id] || []).forEach(function (m) { srcs[m.src] = (srcs[m.src] || 0) + 1; });
  $('#srcSel').innerHTML = '<option value="">all sources</option>' +
    Object.keys(srcs).sort(function (a, b) { return srcs[b] - srcs[a]; }).map(function (x) {
      return '<option value="' + esc(x) + '">' + esc(x) + ' (' + srcs[x] + ')</option>'; }).join('');
  renderMentions();
}
function renderMentions() {
  var all = D.mentions[cur] || [], g = $('#drugSel').value, src = $('#srcSel').value;
  var shown = all.filter(function (m) {
    return (!g || m.g === g) && (!src || m.src === src) && (!WIN || (m.d >= WIN[0] && m.d <= WIN[1]));
  });
  $('#m-count').innerHTML = esc(shown.length + ' of ' + all.length + ' mentions') +
    (WIN ? ' · ' + esc(WIN[0] + ' to ' + WIN[1]) + ' (the period shown in the plot) ' +
           '<button class="ghost small" id="all-dates">show all dates</button>'
         : ' · all dates (zoom into the plot to list only that period)') +
    (D.meta.snippets ? '' : ' · snippet text not included in this page');
  var h = shown.slice(0, limit).map(function (m) {
    return '<div class="mn" id="mn-' + m.i + '" style="border-left-color:' + m.c + '">' +
      '<span class="d">' + esc(m.d) + '</span><b style="color:' + m.c + '">' + esc(m.g) + '</b>' +
      (m.raw && m.raw.toLowerCase() !== m.g.toLowerCase() ? ' <span class="muted">(' + esc(m.raw) + ')</span>' : '') +
      (m.dz ? ' <span class="dose">' + esc(m.dz) + '</span>' : '') +
      (m.dp ? ' <span class="tag depot">depot</span>' : '') +
      ' <span class="tag src">' + esc(m.src) + '</span>' +
      (m.tx ? '<div class="tx">' + hl(m.tx, [m.g, m.raw]) + '</div>' : '') + '</div>';
  }).join('');
  if (shown.length > limit) h += '<p><button id="more">show ' + (shown.length - limit) + ' more</button></p>';
  $('#mentions').innerHTML = h || '<p class="muted">No mentions.</p>';
}
function jumpTo(i) {
  var el = document.getElementById('mn-' + i);
  if (!el) { $('#drugSel').value = ''; $('#srcSel').value = ''; limit = 1e9; renderMentions(); el = document.getElementById('mn-' + i); }
  if (!el) { WIN = null; renderMentions(); el = document.getElementById('mn-' + i); }
  if (el) { el.scrollIntoView({behavior: 'smooth', block: 'center'}); el.classList.add('flash');
            setTimeout(function () { el.classList.remove('flash'); }, 1600); }
}
function navigate(dir) {
  var i = ids.indexOf(cur);
  showPatient(ids[((i + dir) % ids.length + ids.length) % ids.length]);
}

$('#ptSel').innerHTML = ids.map(function (b) { return '<option value="' + esc(b) + '">Patient ' + esc(b) + '</option>'; }).join('');
$('#ptSel').addEventListener('change', function () { showPatient(this.value); });
$('#prev').onclick = function () { navigate(-1); };
$('#next').onclick = function () { navigate(1); };
$('#drugSel').addEventListener('change', function () { limit = 400; renderMentions(); });
$('#srcSel').addEventListener('change', function () { limit = 400; renderMentions(); });
$('#mentions').addEventListener('click', function (e) { if (e.target.id === 'more') { limit += 400; renderMentions(); } });
$('#m-count').addEventListener('click', function (e) {
  if (e.target.id === 'all-dates') Plotly.relayout('main-plot', {'xaxis.autorange': true});
});
$('#m-move').onclick = function () { setMode('move'); };
$('#m-add').onclick = function () { if (!needWho()) setMode('add'); };
$('#pt-reset').onclick = function () {
  if (!S.patients[cur] || !confirm('Undo all your changes for patient ' + cur + '?')) return;
  delete S.patients[cur]; after('changes for this patient undone');
};
$('#show-pipe').checked = !!S.showPipe;
$('#show-pipe').addEventListener('change', function () { S.showPipe = this.checked; save(); drawPlot(); renderEpisodes(); });
$('#who').addEventListener('change', function () {
  S.reviewer = this.value.trim(); save(); drawPlot();
  if (S.reviewer) setStatus('saved in this browser · Export CSV to send it back', 'ok');
});
$('#rv-export').onclick = exportCsv;
$('#rv-import-btn').onclick = function () { $('#rv-import').click(); };
$('#rv-import').addEventListener('change', function () { var f = this.files[0]; if (f) f.text().then(importCsv); this.value = ''; });
$('#rv-help').onclick = function () { $('#help').showModal(); };
$('#help-close').onclick = function () { $('#help').close(); };
$('#who').value = S.reviewer || '';
if (S.reviewer) setStatus('saved in this browser · Export CSV to send it back', 'ok');
setMode('move');
if (ids.length) showPatient(ids.indexOf(String(S.last)) >= 0 ? S.last : ids[0]);   // reopen where the reviewer left off
renderProgress();
</script>
</body>
</html>
"""
