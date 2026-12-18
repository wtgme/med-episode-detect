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
    return json.loads(fig.to_json()), _episode_html(pred, gold), colour


def _episode_html(pred, gold):
    """Pipeline and human-annotated episodes, listed."""
    esc = html_mod.escape
    parts = []
    if pred.empty:
        parts.append("<span style='color:#888'>No predicted episodes.</span>")
    else:
        rows = []
        for p in pred.sort_values('order').to_dict('records'):
            s = _iso(p['start']) or '?'
            e = _iso(p['end']) or 'ongoing'
            metrics = _metrics_text(p, html=True)
            rows.append(f"<li><b>{esc(_fmt_med(p['drug']))}</b> ep.{int(p['order']) + 1}: {s} &rarr; {e}"
                        + (f"<br><span style='color:#666;font-size:12px'>{metrics}</span>" if metrics else '')
                        + "</li>")
        parts.append("<b>Predicted episodes:</b> <span style='color:#888;font-size:12px'>"
                     "mentions = records of this drug in the window · purity = share of the window's records "
                     "that are this drug · max gap = longest stretch with no mention</span>"
                     "<ul>" + ''.join(rows) + "</ul>")
    parts.append('<br>')
    if gold.empty:
        parts.append("<span style='color:#888'>No human-annotated episodes.</span>")
    else:
        rows = []
        for g in gold.sort_values(['order', 'start'], na_position='last').to_dict('records'):
            s = _iso(g['start']) or '?'
            e = _iso(g['stop']) or 'NULL'
            name = _fmt_med(g['drug']) if pd.notna(g['drug']) else '?'
            raw = g.get('drug_raw')
            raw_txt = (f" <span style='color:#888'>({esc(str(raw))})</span>"
                       if isinstance(raw, str) and raw.strip().lower() != str(g['drug']).lower() else '')
            order = '' if pd.isna(g['order']) else f" ep.{g['order']:g}"
            rows.append(f"<li><b>{esc(name)}</b>{order}: {s} &rarr; {e}{raw_txt}</li>")
        parts.append("<b>Human-annotated episodes:</b><ul>" + ''.join(rows) + "</ul>")
    return '\n'.join(parts)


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
        fig, ep_html, colour = make_patient_figure(pid, r, gold_by.get(pid, empty_g), pred_by.get(pid, empty_p))
        figs[pid] = fig
        episodes[pid] = ep_html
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
  $('#episode-panel').innerHTML = D.episodes[id] || '<span style="color:#888">No episode data.</span>';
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
</script>
</body>
</html>
"""
