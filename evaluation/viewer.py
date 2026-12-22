"""
Gold-vs-pipeline timeline viewer, written by evaluate_episodes.py.

One self-contained HTML page (plotly.js is embedded, so it works offline) with
a patient dropdown and Prev / Next navigation.  Per patient:

  timeline  one row per drug (first appearance order)
              1. red vertical lines  human-annotated episode boundaries, on the
                                     row of the episode's drug (an end line only
                                     where STOP_DATE was recorded)
              2. coloured boxes      pipeline episodes (colour per drug); hover
                                     shows mentions, purity and max gap, with
                                     values worth a second look flagged
              3. red dotted bar      the largest mention gap inside a pipeline
                                     episode, when it exceeds GAP_FLAG_DAYS
              4. dots                mentions (colour per drug); click one to
                                     open its snippet
  episodes  pipeline and human-annotated episodes, listed
  mentions  every mention in date order with its snippet, filterable by drug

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
def make_patient_figure(pid, rec, gold, pred):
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

    # 1. human-annotated boundaries, on the episode's own drug row
    for g in gold.itertuples(index=False):
        if pd.isna(g.drug):
            continue
        y = y_of[g.drug]
        for d in (g.start, g.stop):
            if pd.notna(d):
                shapes.append(dict(type='line', x0=d, x1=d, y0=y - 0.45, y1=y + 0.45,
                                   line=dict(color='red', width=2), layer='above'))

    # 2. pipeline episodes, and 3. their largest mention gap
    used = rec[rec['used']]
    gap_flagged = False
    for p in pred.to_dict('records'):
        if pd.isna(p['start']):
            continue
        y = y_of[p['drug']]
        base = PALETTE[y % len(PALETTE)]
        s = p['start']
        e = p['end'] if pd.notna(p['end']) else rec['date'].max()
        hover = (f"<b>{html_mod.escape(_fmt_med(p['drug']))}</b> ep.{int(p['order']) + 1}<br>"
                 f"{s:%Y-%m-%d} → {pd.Timestamp(e):%Y-%m-%d}")
        metrics = _metrics_text(p)
        if metrics:
            hover += f"<br>{metrics}"
        traces.append(go.Scatter(
            x=[s, e, e, s, s], y=[y - 0.38, y - 0.38, y + 0.38, y + 0.38, y - 0.38],
            mode='lines', fill='toself', fillcolor=_hex_to_rgba(base, 0.30),
            line=dict(width=1.5, color=_hex_to_rgba(base, 0.85)), hoveron='fills',
            text=hover, hoverinfo='text', showlegend=False))

        if pd.isna(p.get('max_gap_days')) or p['max_gap_days'] <= GAP_FLAG_DAYS:
            continue
        dates = used.loc[(used['drug'] == p['drug']) & (used['date'] >= s) & (used['date'] <= e), 'date']
        gap = _largest_gap(dates)
        if gap is None:
            continue
        g_days, g_start, g_end = gap
        gap_flagged = True
        traces.append(go.Scatter(
            x=[g_start, g_end], y=[y, y], mode='lines', line=dict(color=FLAG_COLOR, width=3, dash='dot'),
            text=(f"<b>{html_mod.escape(_fmt_med(p['drug']))}</b> — {g_days} day gap<br>"
                  f"{g_start:%Y-%m-%d} → {g_end:%Y-%m-%d}<br>no mention of this drug in between"),
            hoverinfo='text', showlegend=False))

    # 4. mentions
    for m in med_order:
        md = rec[rec['drug'] == m]
        if md.empty:
            continue
        traces.append(go.Scatter(
            x=md['date'], y=[y_of[m]] * len(md), mode='markers',
            marker=dict(size=8, color=colour[m], opacity=0.9, line=dict(color='white', width=0.8)),
            customdata=md['row_id'].astype(int).tolist(), name=_fmt_med(m), legendgroup=m,
            hovertemplate=f"<b>{html_mod.escape(_fmt_med(m))}</b><br>Date: %{{x|%Y-%m-%d}}"
                          "<br>click for the snippet<extra></extra>"))

    traces.append(go.Scatter(x=[None], y=[None], mode='markers', name='Predicted Episode (box)',
                             marker=dict(size=13, color='rgba(120,120,120,0.4)', symbol='square')))
    traces.append(go.Scatter(x=[None], y=[None], mode='lines', name='Human-Annotated Episode Boundary',
                             line=dict(color='red', width=2)))
    if gap_flagged:
        traces.append(go.Scatter(x=[None], y=[None], mode='lines', name=f'Mention Gap > {GAP_FLAG_DAYS} days',
                                 line=dict(color=FLAG_COLOR, width=3, dash='dot')))

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=dict(text=f"Patient {html_mod.escape(str(pid))}", font=dict(size=14, color='#333')),
        xaxis=dict(title='Date', showgrid=True, gridcolor='rgba(0,0,0,0.08)', type='date'),
        yaxis=dict(title='Drug', tickmode='array', tickvals=list(range(len(med_order))),
                   ticktext=[_fmt_med(m) for m in med_order], showgrid=True, gridcolor='rgba(0,0,0,0.08)'),
        shapes=shapes, height=max(400, 80 + len(med_order) * 55), template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1, font=dict(size=11)),
        margin=dict(l=190, r=20, t=80, b=60), hovermode='closest')
    return json.loads(fig.to_json()), _episode_items(pred, gold), colour


def _episode_items(pred, gold):
    """Pipeline and human-annotated episodes as data, for the episode panel and the review."""
    items = []
    for p in pred.sort_values('order').to_dict('records'):
        n = int(p['order']) + 1
        items.append({'src': 'pipeline', 'n': n, 'g': _fmt_med(p['drug']), 's': _iso(p['start']),
                      'e': _iso(p['end']), 'm': _metrics_text(p, html=True)})
    for g in gold.sort_values(['order', 'start'], na_position='last').to_dict('records'):
        raw = g.get('drug_raw')
        items.append({'src': 'human', 'n': None if pd.isna(g['order']) else float(g['order']),
                      'g': _fmt_med(g['drug']) if pd.notna(g['drug']) else '?',
                      's': _iso(g['start']), 'e': _iso(g['stop']),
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
    for k, pid in enumerate(ids):
        print(f"  viewer: patient {k + 1}/{len(ids)} ...", end='\r')
        r = rec_by.get(pid, empty_r)
        fig, items, colour = make_patient_figure(pid, r, gold_by.get(pid, empty_g), pred_by.get(pid, empty_p))
        figs[pid] = fig
        episodes[pid] = items
        mentions[pid] = [{'i': int(x.row_id), 'd': _iso(x.date), 'g': _fmt_med(x.drug),
                          'raw': x.drug_name if isinstance(x.drug_name, str) else '',
                          'c': colour.get(x.drug, '#888'), 'tx': snippets.get(int(x.row_id))}
                         for x in r.sort_values(['date', 'row_id']).itertuples(index=False)
                         if pd.notna(x.date) and pd.notna(x.drug)]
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
    .badge { background: #3a7bd5; color: white; border-radius: 12px; padding: 2px 10px; font-size: 12px; margin-left: 4px; }
    #plot-container { background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); padding: 10px; }
    #episode-panel, #mention-panel { background: white; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.1);
      padding: 14px 20px; margin-top: 14px; font-size: 13px; color: #333; }
    #episode-panel { line-height: 1.7; }
    #episode-panel ul { margin: 4px 0 0 18px; padding: 0; }
    .mhead { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
    .mhead select { min-width: 180px; }
    .mn { border-left: 4px solid #ccc; padding: 6px 10px; margin: 6px 0; background: #fafbfc; border-radius: 4px; }
    .mn.flash { box-shadow: 0 0 0 3px #f7d774; }
    .mn .d { font-weight: bold; margin-right: 8px; }
    .mn .tx { margin-top: 4px; font: 12.5px/1.55 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; word-wrap: break-word; color: #2c2c2a; }
    mark { background: #fdf1ba; padding: 0 1px; }
    .muted { color: #888; }
    button.ghost { background: #eef2f8; color: #2d62ae; }
    button.ghost:hover { background: #dde6f3; }
    input[type=text], input[type=date] { padding: 5px 8px; border: 1px solid #ccc; border-radius: 6px; font-size: 13px; }
    #rv-status { font-size: 12px; padding: 3px 9px; border-radius: 10px; background: #eee; color: #555; }
    #rv-status.ok { background: #e3f4ea; color: #176d3b; } #rv-status.err { background: #fde8e6; color: #9b2c22; }
    .eps-h { margin: 10px 0 4px; } .eps-h:first-child { margin-top: 0; }
    .ep { border-left: 4px solid #dfe5ec; padding: 6px 10px; margin: 6px 0; background: #fafbfc; border-radius: 4px; }
    .ep.v-correct { border-left-color: #1e8a4c; } .ep.v-dates { border-left-color: #b9770e; }
    .ep.v-wrong { border-left-color: #c0392b; } .ep.v-unsure { border-left-color: #7f8c8d; }
    .rv { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin-top: 5px; }
    .rv button { padding: 3px 9px; font-size: 12px; background: #eef2f8; color: #34495e; }
    .rv button.on { color: #fff; }
    .rv input[type=text] { flex: 1; min-width: 180px; font-size: 12px; padding: 3px 7px; }
    .rv input[type=date] { font-size: 12px; padding: 2px 5px; }
    .done-row { margin-top: 12px; padding-top: 10px; border-top: 1px solid #eee; display: flex; gap: 12px; align-items: center; }
    dialog { max-width: 640px; border: none; border-radius: 10px; box-shadow: 0 8px 40px rgba(0,0,0,.3); padding: 18px 24px; font-size: 14px; line-height: 1.5; }
  </style>
</head>
<body>
<h1>Episode Timeline Viewer</h1>
<p class="sub">
  __SUB__
  <span class="badge">Interactive — zoom · pan · hover</span>
  <br><span style="font-size:12px;color:#777">
    Hover a predicted episode box for its confidence metrics — mentions, purity and largest gap.
    Flagged values are shown in red. Click a mention to open its snippet below.
    To review episodes, enter your initials above and see "How to review".
  </span>
</p>

<div class="legend-row">
  <strong style="font-size:13px">Legend:</strong>
  <div class="li"><div class="sw" style="background:rgba(100,100,210,0.3);border:2px solid rgba(100,100,210,0.85);"></div>
    Predicted Episode (box colour = drug)</div>
  <div class="li"><div class="vl" style="background:red;"></div>Human-Annotated Episode Boundary</div>
  <div class="li"><div style="width:10px;height:10px;border-radius:50%;background:#636efa;opacity:0.85;"></div>Mentions</div>
  <div class="li"><div style="width:20px;height:0;border-top:3px dotted #c0392b;"></div>Mention Gap &gt; __GAP__ days (inside an episode)</div>
</div>

<div class="controls">
  <label for="who">Reviewer:</label>
  <input type="text" id="who" placeholder="your initials" size="10">
  <span id="rv-status">enter your initials to start</span>
  <span id="rv-progress" style="color:#666;font-size:13px;"></span>
  <span style="flex:1"></span>
  <button class="ghost" id="rv-help">How to review</button>
  <button class="ghost" id="rv-import-btn">Import CSV</button>
  <input type="file" id="rv-import" accept=".csv" hidden>
  <button id="rv-export">Export CSV</button>
</div>

<dialog id="help">
  <h3 style="margin-top:0">How to review</h3>
  <p>For each episode, in both lists, check the timeline and the mentions below, then choose:</p>
  <ul>
    <li><b>✓ correct</b>: the patient was on this drug for about this period.</li>
    <li><b>dates off</b>: right drug, wrong period. Enter the start and end dates the notes support.</li>
    <li><b>✗ wrong</b>: the patient was not on this drug then, or this is not a separate episode.</li>
    <li><b>? unsure</b>: the notes do not settle it. Add a note if you can.</li>
  </ul>
  <p>If the patient had an episode that neither list shows, add it under <b>Missing episodes</b>.
     When you have finished a patient, tick <b>I have reviewed this patient</b>.</p>
  <p>Your work is saved in this browser only. Use <b>Export CSV</b> regularly and send the file back;
     <b>Import CSV</b> continues from an exported file, for example on another computer.</p>
  <p><button id="help-close">Close</button></p>
</dialog>

<div class="controls">
  <label for="ptSel">Patient:</label>
  <select id="ptSel"></select>
  <button id="prev">&#8592; Prev</button>
  <button id="next">Next &#8594;</button>
  <span id="pt-counter" style="color:#666;font-size:13px;"></span>
</div>

<div id="plot-container"><div id="main-plot"></div></div>
<div id="episode-panel"></div>
<div id="mention-panel">
  <div class="mhead">
    <b>Mentions</b>
    <select id="drugSel"></select>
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

// ------------------------------------------------------------------ review
var KEY = 'epreview:v1:' + (D.meta.tag || 'page');
var VERDICTS = [['correct', '✓ correct', '#1e8a4c'], ['dates', 'dates off', '#b9770e'],
                ['wrong', '✗ wrong', '#c0392b'], ['unsure', '? unsure', '#7f8c8d']];
var S = (function () { try { var t = localStorage.getItem(KEY); if (t) return JSON.parse(t); } catch (e) {} return {reviewer: '', patients: {}}; })();
function nowIso() { return new Date().toISOString(); }
function setStatus(msg, cls) { var el = $('#rv-status'); el.textContent = msg; el.className = cls || ''; }
function rec(pid) { return S.patients[pid] || (S.patients[pid] = {done: false, items: {}, missing: []}); }
function save() {
  S.updated = nowIso();
  var ok = false;
  try { localStorage.setItem(KEY, JSON.stringify(S)); ok = true; } catch (e) {}
  setStatus(ok ? 'saved in this browser · export to send it back' : 'NOT saved in this browser — use Export CSV now', ok ? 'ok' : 'err');
  renderProgress();
}
function needWho() { if (S.reviewer) return false; $('#who').focus(); setStatus('enter your initials first', 'err'); return true; }
function renderProgress() {
  var done = ids.filter(function (b) { return S.patients[b] && S.patients[b].done; }).length;
  $('#rv-progress').textContent = done + ' of ' + ids.length + ' patients reviewed';
  var sel = $('#ptSel');
  for (var i = 0; i < sel.options.length; i++) {
    var b = sel.options[i].value;
    sel.options[i].textContent = 'Patient ' + b + (S.patients[b] && S.patients[b].done ? '  ✓' : '');
  }
}
function drugsOf(pid) {
  var out = [];
  (D.episodes[pid] || []).concat(D.mentions[pid] || []).forEach(function (x) { if (x.g && out.indexOf(x.g) < 0) out.push(x.g); });
  return out.sort();
}
function epHTML(it, r) {
  var v = r.v || '', d = it.s || '?', e = it.e || (it.src === 'pipeline' ? 'ongoing' : 'NULL');
  var h = '<div class="ep' + (v ? ' v-' + v : '') + '"><b>' + esc(it.g) + '</b>' + (it.n != null ? ' ep.' + esc(it.n) : '') +
          ': ' + esc(d) + ' &rarr; ' + esc(e) + (it.raw ? ' <span class="muted">(' + esc(it.raw) + ')</span>' : '') +
          (it.m ? '<br><span style="color:#666;font-size:12px">' + it.m + '</span>' : '') + '<div class="rv">';
  VERDICTS.forEach(function (x) {
    h += '<button data-k="' + esc(it.k) + '" data-v="' + x[0] + '" class="' + (v === x[0] ? 'on' : '') + '"' +
         (v === x[0] ? ' style="background:' + x[2] + '"' : '') + '>' + x[1] + '</button>';
  });
  if (v === 'dates') {
    h += '<span class="muted">should be</span><input type="date" data-k="' + esc(it.k) + '" data-f="cs" value="' + esc(r.cs || it.s || '') + '">' +
         '&rarr;<input type="date" data-k="' + esc(it.k) + '" data-f="ce" value="' + esc(r.ce || it.e || '') + '">';
  }
  h += '<input type="text" data-k="' + esc(it.k) + '" data-f="note" placeholder="note (optional)" value="' + esc(r.note || '') + '">';
  return h + '</div></div>';
}
function renderEpisodes() {
  var eps = D.episodes[cur] || [], st = S.patients[cur] || {items: {}, missing: []}, h = '';
  [['pipeline', 'Predicted episodes', ' <span style="color:#888;font-size:12px">mentions = records of this drug in the window · ' +
     'purity = share of the window\'s records that are this drug · max gap = longest stretch with no mention</span>'],
   ['human', 'Human-annotated episodes', '']].forEach(function (sec) {
    var list = eps.filter(function (it) { return it.src === sec[0]; });
    h += '<div class="eps-h"><b>' + sec[1] + ':</b>' + sec[2] + '</div>';
    h += list.length ? list.map(function (it) { return epHTML(it, st.items[it.k] || {}); }).join('')
                     : '<span class="muted">No ' + sec[1].toLowerCase() + '.</span>';
  });
  h += '<div class="eps-h"><b>Missing episodes</b> <span class="muted" style="font-size:12px">episodes neither list shows</span></div>';
  (st.missing || []).forEach(function (m, i) {
    h += '<div class="ep v-dates"><b>' + esc(m.drug) + '</b>: ' + esc(m.s || '?') + ' &rarr; ' + esc(m.e || '?') +
         (m.note ? ' <span class="muted">— ' + esc(m.note) + '</span>' : '') +
         ' <button class="ghost" data-del="' + i + '" style="padding:2px 8px;font-size:12px">remove</button></div>';
  });
  h += '<div class="rv"><select id="ms-drug" style="min-width:160px">' +
       drugsOf(cur).map(function (g) { return '<option>' + esc(g) + '</option>'; }).join('') + '</select>' +
       '<input type="date" id="ms-s"> &rarr; <input type="date" id="ms-e">' +
       '<input type="text" id="ms-note" placeholder="note (optional)"><button class="ghost" id="ms-add">add</button></div>';
  h += '<div class="done-row"><label><input type="checkbox" id="pt-done"' + (st.done ? ' checked' : '') +
       '> <b>I have reviewed this patient</b></label><button id="next2">Next patient &#8594;</button></div>';
  $('#episode-panel').innerHTML = h;
}
$('#episode-panel').addEventListener('click', function (e) {
  var t = e.target;
  if (t.id === 'next2') { navigate(1); window.scrollTo(0, 0); return; }
  if (t.dataset.v || t.dataset.del != null || t.id === 'ms-add') { if (needWho()) return; }
  var st = rec(cur);
  if (t.dataset.v) {
    var r = st.items[t.dataset.k] || (st.items[t.dataset.k] = {});
    r.v = r.v === t.dataset.v ? '' : t.dataset.v; r.at = nowIso();
    save(); renderEpisodes();
  } else if (t.dataset.del != null) {
    st.missing.splice(+t.dataset.del, 1); save(); renderEpisodes();
  } else if (t.id === 'ms-add') {
    var m = {drug: $('#ms-drug').value, s: $('#ms-s').value, e: $('#ms-e').value, note: $('#ms-note').value, at: nowIso()};
    if (!m.s && !m.e) { setStatus('give at least a start or an end date', 'err'); return; }
    st.missing.push(m); save(); renderEpisodes();
  }
});
$('#episode-panel').addEventListener('change', function (e) {
  var t = e.target;
  if (t.id === 'pt-done') { if (needWho()) { t.checked = false; return; } rec(cur).done = t.checked; save(); return; }
  if (!t.dataset.f) return;
  if (needWho()) return;
  var r = rec(cur).items[t.dataset.k] || (rec(cur).items[t.dataset.k] = {});
  r[t.dataset.f] = t.value; r.at = nowIso(); save();
});
$('#who').addEventListener('change', function () { S.reviewer = this.value.trim(); save(); });

var COLS = ['reviewer', 'brcid', 'source', 'drug', 'episode', 'start', 'end', 'verdict',
            'corrected_start', 'corrected_end', 'note', 'patient_reviewed', 'saved_at'];
function csvCell(v) { v = v == null ? '' : String(v); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function exportCsv() {
  if (needWho()) return;
  var rows = [COLS.join(',')];
  ids.forEach(function (pid) {
    var st = S.patients[pid]; if (!st) return;
    var done = st.done ? 'yes' : 'no';
    (D.episodes[pid] || []).forEach(function (it) {
      var r = st.items[it.k] || {};
      rows.push([S.reviewer, pid, it.src, it.g, it.n, it.s, it.e, r.v, r.v === 'dates' ? (r.cs || it.s) : '', r.v === 'dates' ? (r.ce || it.e) : '',
                 r.note, done, r.at].map(csvCell).join(','));
    });
    (st.missing || []).forEach(function (m) {
      rows.push([S.reviewer, pid, 'missing', m.drug, '', m.s, m.e, 'missing', '', '', m.note, done, m.at].map(csvCell).join(','));
    });
  });
  var a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\n') + '\n'], {type: 'text/csv'}));
  a.download = 'episode_review_' + S.reviewer.replace(/[^A-Za-z0-9_-]/g, '_') + '_' + (D.meta.tag || 'page') + '_' +
               new Date().toISOString().slice(0, 10) + '.csv';
  document.body.appendChild(a); a.click();
  setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  setStatus('exported ' + (rows.length - 1) + ' rows', 'ok');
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
  var rows = parseCsv(text.replace(/^\ufeff/, '')), head = rows.shift() || [], n = 0;
  var ix = {}; head.forEach(function (h, i) { ix[h.trim()] = i; });
  if (ix.brcid == null || ix.source == null) { setStatus('not an export from this page', 'err'); return; }
  rows.forEach(function (r) {
    if (r.length < head.length) return;
    var g = function (c) { return ix[c] == null ? '' : r[ix[c]]; };
    var pid = g('brcid'); if (!D.figs[pid]) return;
    var st = rec(pid);
    if (!S.reviewer && g('reviewer')) S.reviewer = g('reviewer');
    if (g('patient_reviewed') === 'yes') st.done = true;
    if (g('source') === 'missing') {
      st.missing.push({drug: g('drug'), s: g('start'), e: g('end'), note: g('note'), at: g('saved_at')}); n++;
    } else if (g('verdict') || g('note')) {
      var k = [g('source'), g('episode'), g('drug'), g('start')].join('|');
      st.items[k] = {v: g('verdict'), cs: g('corrected_start'), ce: g('corrected_end'), note: g('note'), at: g('saved_at')}; n++;
    }
  });
  $('#who').value = S.reviewer; save(); renderEpisodes();
  setStatus('imported ' + n + ' reviewed items', 'ok');
}
$('#rv-export').onclick = exportCsv;
$('#rv-import-btn').onclick = function () { $('#rv-import').click(); };
$('#rv-import').addEventListener('change', function () {
  var f = this.files[0]; if (f) f.text().then(importCsv); this.value = '';
});
$('#rv-help').onclick = function () { $('#help').showModal(); };
$('#help-close').onclick = function () { $('#help').close(); };
$('#who').value = S.reviewer || '';
if (S.reviewer) setStatus('saved in this browser · export to send it back', 'ok');

$('#ptSel').innerHTML = ids.map(function (b) { return '<option value="' + esc(b) + '">Patient ' + esc(b) + '</option>'; }).join('');

function showPatient(id) {
  id = String(id); var f = D.figs[id]; if (!f) return;
  cur = id; limit = 400;
  Plotly.newPlot('main-plot', f.data, f.layout, {responsive: true, displayModeBar: true});
  var el = $('#main-plot');
  if (el.removeAllListeners) el.removeAllListeners('plotly_click');
  el.on('plotly_click', function (ev) {
    var pt = ev.points && ev.points[0]; if (!pt || pt.customdata == null) return;
    jumpTo(pt.customdata);
  });
  $('#ptSel').value = id;
  $('#pt-counter').textContent = 'Patient ' + (ids.indexOf(id) + 1) + ' of ' + ids.length;
  renderEpisodes();
  var drugs = [];
  (D.mentions[id] || []).forEach(function (m) { if (drugs.indexOf(m.g) < 0) drugs.push(m.g); });
  $('#drugSel').innerHTML = '<option value="">all drugs</option>' +
    drugs.map(function (g) { return '<option value="' + esc(g) + '">' + esc(g) + '</option>'; }).join('');
  renderMentions();
}
function renderMentions() {
  var all = D.mentions[cur] || [], g = $('#drugSel').value;
  var shown = all.filter(function (m) { return !g || m.g === g; });
  $('#m-count').textContent = shown.length + ' of ' + all.length + ' mentions' +
    (D.meta.snippets ? '' : ' · snippet text not included in this page');
  var h = shown.slice(0, limit).map(function (m) {
    return '<div class="mn" id="mn-' + m.i + '" style="border-left-color:' + m.c + '">' +
      '<span class="d">' + esc(m.d) + '</span><b style="color:' + m.c + '">' + esc(m.g) + '</b>' +
      (m.raw && m.raw.toLowerCase() !== m.g.toLowerCase() ? ' <span class="muted">(' + esc(m.raw) + ')</span>' : '') +
      (m.tx ? '<div class="tx">' + hl(m.tx, [m.g, m.raw]) + '</div>' : '') + '</div>';
  }).join('');
  if (shown.length > limit) h += '<p><button id="more">show ' + (shown.length - limit) + ' more</button></p>';
  $('#mentions').innerHTML = h || '<p class="muted">No mentions.</p>';
}
function jumpTo(i) {
  var el = document.getElementById('mn-' + i);
  if (!el) { $('#drugSel').value = ''; limit = 1e9; renderMentions(); el = document.getElementById('mn-' + i); }
  if (el) { el.scrollIntoView({behavior: 'smooth', block: 'center'}); el.classList.add('flash');
            setTimeout(function () { el.classList.remove('flash'); }, 1600); }
}
function navigate(dir) {
  var i = ids.indexOf(cur);
  showPatient(ids[((i + dir) % ids.length + ids.length) % ids.length]);
}
$('#ptSel').addEventListener('change', function () { showPatient(this.value); });
$('#prev').onclick = function () { navigate(-1); };
$('#next').onclick = function () { navigate(1); };
$('#drugSel').addEventListener('change', function () { limit = 400; renderMentions(); });
$('#mentions').addEventListener('click', function (e) { if (e.target.id === 'more') { limit += 400; renderMentions(); } });
if (ids.length) showPatient(ids[0]);
renderProgress();
</script>
</body>
</html>
"""
