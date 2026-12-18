"""
Gold-vs-pipeline timeline viewer, written by evaluate_episodes.py.

One self-contained HTML page (plotly.js is embedded, so it works offline),
one patient at a time:

  timeline   one row per drug, the selected drug highlighted.  Dots are
             mentions (x = status 'stop', triangle = 'start'; hollow = the
             pipeline never used the row: dose filter or <= 5 records).
             Pipeline episodes are boxes (dashed border = no gold match),
             gold episodes red bars under the row (dotted = the STOP_DATE was
             NULL and the end was filled in).  The shaded band is the period
             that is scored (common window); dotted lines are the first and
             last record.  Click a dot to open its snippet.
  drug table one row per drug: mentions, pipeline and gold episodes, matched,
             missed, spurious.
  compare    the selected drug's gold and pipeline episodes side by side, with
             IoU and start / end differences (pipeline minus gold).
  snippets   every mention of the drug in date order, with the pipeline and
             gold boundaries drawn between them, long silences called out and
             the drug and stop / start words highlighted.

The page holds clinical text: it is written to evaluation/results/, which git
ignores, and should not be shared outside the secure environment.
"""
import json
import re

import numpy as np
import pandas as pd


def _iso(d):
    return None if d is None or pd.isna(d) else pd.Timestamp(d).strftime('%Y-%m-%d')


def _num(v, nd=3):
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        return None
    v = float(v)
    return int(v) if v.is_integer() else round(v, nd)


def _plus1(v):
    """Pipeline order is 0-based in the CSVs; the page numbers episodes from 1, like the gold."""
    v = _num(v)
    return None if v is None else v + 1


END_RULE_TEXT = {
    'stop_date': 'STOP_DATE',
    'next_start': 'NULL → day before the next episode',
    'censored_last_record': 'NULL → last record',
    'stop_before_start': 'STOP_DATE before START → start',
}


def _str(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else str(v)


def _clean_col(c):
    return str(c).replace('\ufeff', '').strip()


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


def _status_maps(pairs):
    """Match status of every gold and predicted episode in the scored scope."""
    g_info, p_info = {}, {}
    for r in pairs.itertuples(index=False):
        if r.status in ('matched', 'missed'):
            g_info[(r.patient_id, _num(r.gold_order), _iso(r.gold_start))] = {
                'st': r.status, 'iou': _num(r.iou), 'ds': _num(r.start_diff_days),
                'de': _num(r.end_diff_days), 'mp': _plus1(r.pred_order)}
        if r.status in ('matched', 'spurious'):
            p_info[(r.patient_id, _num(r.pred_order))] = {
                'st': r.status, 'iou': _num(r.iou), 'mo': _num(r.gold_order)}
    return g_info, p_info


def build_payload(ids, records, gold, pred, pairs, pp, windows, snippets):
    """
    ids      patients to include, in page order
    records  common-patient records: patient_id, row_id, date (parsed), drug,
             drug_name (raw), used, status, tense, dose, source_table
    gold     gold episodes incl. drug, start, end, end_rule, drug_raw, stop_raw
    pred     pipeline episodes incl. drug, start, end, medication, order, ...
    pairs    episode pair table of the headline scope
    pp       per-patient table of the headline scope
    windows  common windows (lo, hi) per patient
    """
    ids = list(ids)
    keep = set(ids)
    rec_by = dict(tuple(records[records['patient_id'].isin(keep)].groupby('patient_id')))
    gold_by = dict(tuple(gold[gold['patient_id'].isin(keep)].groupby('patient_id')))
    pred_by = dict(tuple(pred[pred['patient_id'].isin(keep)].groupby('patient_id')))
    pp_by = pp.set_index('patient_id') if len(pp) else pp
    g_info, p_info = _status_maps(pairs[pairs['patient_id'].isin(keep)])
    empty = pd.DataFrame()

    P = {}
    for pid in ids:
        r = rec_by.get(pid, empty)
        g = gold_by.get(pid, empty)
        p = pred_by.get(pid, empty)

        m = []
        if len(r):
            r = r.sort_values(["date", "row_id"], kind='stable')
            for x in r.itertuples(index=False):
                m.append({'i': int(x.row_id), 'd': _iso(x.date), 'g': x.drug, 'r': _str(x.drug_name),
                          'u': bool(x.used), 's': _str(getattr(x, 'status', None)),
                          't': _str(getattr(x, 'tense', None)), 'dose': _str(x.dose),
                          'src': _str(x.source_table), 'tx': snippets.get(int(x.row_id))})
        gl = []
        if len(g):
            for x in g.sort_values(['order', 'start'], na_position='last').itertuples(index=False):
                info = g_info.get((pid, _num(x.order), _iso(x.start)),
                                  {'st': 'outside' if pd.notna(x.start) else 'undated'})
                gl.append({'o': _num(x.order), 'g': x.drug, 'raw': _str(x.drug_raw), 's': _iso(x.start),
                           'e': _iso(x.end), 'rule': _str(x.end_rule),
                           'how': END_RULE_TEXT.get(_str(x.end_rule), _str(x.end_rule)), **info})
        pl = []
        if len(p):
            for x in p.sort_values('order').itertuples(index=False):
                info = p_info.get((pid, _num(x.order)), {'st': 'outside'})
                pl.append({'o': _plus1(x.order), 'g': x.drug, 'raw': _str(x.medication), 's': _iso(x.start),
                           'e': _iso(x.end), 'n': _num(x.n_mentions), 'pur': _num(x.purity, 2),
                           'gap': _num(x.max_gap_days), **info})

        # drug rows in order of first appearance in any source
        first = {}
        for d, drug in [(x['d'], x['g']) for x in m] + [(e['s'], e['g']) for e in gl + pl]:
            if drug is None:
                continue
            if drug not in first or (d and (first[drug] is None or d < first[drug])):
                first[drug] = d
        drugs = sorted(first, key=lambda k: (first[k] or '9999', k))

        met = None
        if len(pp_by) and pid in pp_by.index:
            q = pp_by.loc[pid]
            met = {'f1': _num(q['ep_f1_overlap'], 3), 'n_gold': _num(q['n_gold']), 'n_pred': _num(q['n_pred']),
                   'tp': _num(q['tp_overlap']), 'first_gold': _str(q['first_drug_gold']),
                   'first_pred': _str(q['first_drug_pred']), 'first_match': bool(q['first_drug_match']),
                   'first_diff': _num(q['first_start_diff_days']),
                   'seq_gold': _str(q['seq_gold']), 'seq_pred': _str(q['seq_pred'])}
        win = None
        if pid in windows.index:
            win = [_iso(windows.at[pid, 'lo']), _iso(windows.at[pid, 'hi'])]
        dates = [x['d'] for x in m if x['d']]
        P[pid] = {'first': min(dates) if dates else None, 'last': max(dates) if dates else None,
                  'win': win, 'drugs': drugs, 'm': m, 'gold': gl, 'pred': pl, 'met': met}
    return P


def write_viewer(path, P, ids, meta):
    from plotly.offline import get_plotlyjs

    payload = {'ids': list(ids), 'P': P, 'meta': meta}
    # '</' inside a snippet would end the data block early
    data = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    parts = {'__SUB__': meta['sub'], '__DATA__': data, '__PLOTLY__': get_plotlyjs()}
    html = re.sub('|'.join(parts), lambda mo: parts[mo.group(0)], HTML_TEMPLATE)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"  viewer: {path} ({len(ids)} patients, {len(html) / 2**20:.1f} MB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Pipeline vs human episodes</title>
<script>__PLOTLY__</script>
<style>
 body{font-family:Arial,sans-serif;margin:0;background:#f4f6f9;color:#2c3e50}
 .wrap{padding:14px 20px;max-width:1560px;margin:0 auto}
 h1{margin:0 0 4px;font-size:21px} p.sub{color:#555;margin:0 0 12px;font-size:13px}
 .card{background:#fff;border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,.1);padding:10px 16px;margin-bottom:12px}
 .bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 .bar label{font-weight:bold;color:#444;font-size:13px}
 select{font:13px Arial,sans-serif;padding:5px 8px;border:1px solid #ccc;border-radius:6px;background:#fff;max-width:420px}
 button{padding:6px 12px;background:#3a7bd5;color:#fff;border:none;border-radius:6px;cursor:pointer;font-size:13px}
 button:hover{background:#2d62ae}
 button.ghost{background:#eef2f8;color:#2d62ae} button.ghost:hover{background:#dde6f3}
 .muted{color:#888} .nw{white-space:nowrap} kbd{font:11px monospace;background:#f0f0f0;border:1px solid #ddd;border-radius:3px;padding:0 4px;color:#666}
 .legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;color:#444;align-items:center;margin-top:4px}
 .legend span{display:inline-flex;gap:6px;align-items:center}
 .tool{display:flex;gap:6px;align-items:center;flex-wrap:wrap;font-size:13px;margin-bottom:4px}
 .summary{font-size:13px;line-height:1.7}
 .summary b.k{display:inline-block;min-width:92px;color:#555;font-weight:normal}
 .pill{display:inline-block;font-size:12px;padding:1px 8px;border-radius:10px;margin-right:4px}
 .good{background:#e3f4ea;color:#176d3b} .bad{background:#fde8e6;color:#9b2c22} .meh{background:#fff1d6;color:#8a5a00}
 table.lanes{border-collapse:collapse;width:100%;font-size:13px}
 table.lanes th{text-align:left;color:#777;font-weight:normal;font-size:12px;border-bottom:1px solid #e5e5e5;padding:4px 6px}
 table.lanes td{padding:5px 6px;border-bottom:1px solid #f0f0f0;vertical-align:top}
 table.lanes tr[data-g]{cursor:pointer} table.lanes tr[data-g]:hover td{background:#f6f8fb}
 table.lanes tr.on td{background:#e8f0fc}
 .review{display:grid;grid-template-columns:minmax(0,1fr) 440px;gap:12px;align-items:start}
 aside.side{position:sticky;top:8px;max-height:calc(100vh - 16px);overflow:auto}
 .side h3{margin:0 0 3px;font-size:15px} .why{font-size:12px;color:#666;margin:0 0 8px}
 .side h4{margin:12px 0 4px;font-size:13px}
 table.cmp{width:100%;border-collapse:collapse;font-size:12px}
 table.cmp th{text-align:left;color:#777;font-weight:normal;border-bottom:1px solid #e5e5e5;padding:3px 4px}
 table.cmp td{padding:3px 4px;border-bottom:1px solid #f0f0f0;vertical-align:top}
 .help{font-size:11px;color:#888;margin-top:8px;line-height:1.7}
 .snbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:13px;margin-bottom:8px}
 .sn{border:1px solid #e9e9e5;border-left:4px solid #c9d3e3;border-radius:6px;padding:7px 10px;margin:6px 0;background:#fff}
 .sn.oth{border-left-color:#e3e3e3;background:#fafafa} .sn.unused{border-left-style:dashed}
 .sn.flash{box-shadow:0 0 0 3px #f7d774}
 .sh{display:flex;gap:7px;align-items:center;flex-wrap:wrap;font-size:12px}
 .sh .sg{font-weight:bold;color:#2d62ae} .sh .sx{color:#777;background:#f3f3f3;border-radius:3px;padding:0 5px}
 .sh .warnc{color:#8a5a00;background:#fff1d6;border-radius:3px;padding:0 5px}
 .sh .stop{color:#9b2c22;background:#fde8e6;border-radius:3px;padding:0 5px}
 .sh .start{color:#176d3b;background:#e3f4ea;border-radius:3px;padding:0 5px}
 .tx{margin:5px 0 0;font:12.5px/1.55 ui-monospace,Menlo,Consolas,monospace;color:#2c2c2a;white-space:pre-wrap;word-wrap:break-word}
 mark{background:#fdf1ba;padding:0 1px}
 em.cue{font-style:normal;text-decoration:underline;text-decoration-color:#d23b3a;text-decoration-thickness:2px}
 .bm{font-size:12px;font-weight:bold;margin:8px 0;display:flex;align-items:center;gap:8px}
 .bm:before,.bm:after{content:"";flex:1;border-top:2px solid}
 .bm.p{color:#2d62ae} .bm.h{color:#d23b3a} .bm.w{color:#2e86c1} .bm.r{color:#888}
 .gap{font-size:12px;color:#8a5a00;text-align:center;margin:6px 0;font-style:italic}
 .empty{color:#888;font-size:13px;padding:8px 0}
</style>
</head>
<body><div class="wrap">
<h1>Pipeline vs human-annotated episodes</h1>
<p class="sub">__SUB__</p>

<div class="card bar">
  <label for="ptSel">Patient:</label>
  <select id="ptSel"></select>
  <button class="ghost" id="pt-prev" title="p">&#8592;</button><button class="ghost" id="pt-next" title="n">&#8594;</button>
  <span id="pt-counter" class="muted" style="font-size:13px"></span>
  <span style="flex:1"></span>
  <label for="filt">Show:</label>
  <select id="filt"></select>
</div>

<div class="card summary" id="summary"></div>

<div class="card">
  <div class="tool">
    <b id="plot-title"></b>
    <span style="flex:1"></span>
    <button class="ghost" id="z-lane">zoom to this drug</button>
    <button class="ghost" id="z-all">whole record</button>
  </div>
  <div id="main-plot"></div>
  <div class="legend">
    <span><svg width="22" height="12"><rect x="1" y="1" width="20" height="10" fill="rgba(99,110,250,.25)" stroke="rgba(99,110,250,.8)"/></svg>pipeline episode</span>
    <span><svg width="22" height="12"><rect x="1" y="1" width="20" height="10" fill="rgba(99,110,250,.25)" stroke="rgba(99,110,250,.8)" stroke-dasharray="3,2"/></svg>pipeline, no gold match</span>
    <span><svg width="22" height="12"><rect x="1" y="4" width="20" height="5" fill="#d23b3a"/></svg>gold episode</span>
    <span><svg width="22" height="12"><line x1="1" y1="6" x2="21" y2="6" stroke="#d23b3a" stroke-width="5" stroke-dasharray="2,2"/></svg>gold, end filled in (NULL stop)</span>
    <span><svg width="12" height="12"><circle cx="6" cy="6" r="4" fill="#636efa"/></svg>mention</span>
    <span><svg width="12" height="12"><circle cx="6" cy="6" r="4" fill="#fff" stroke="#636efa" stroke-width="1.5"/></svg>not used by the pipeline</span>
    <span>✕ status stop · ▲ status start</span>
    <span><svg width="22" height="12"><rect x="1" y="1" width="20" height="10" fill="rgba(46,134,193,.10)"/></svg>scored period</span>
    <span><svg width="14" height="12"><line x1="7" y1="0" x2="7" y2="12" stroke="#999" stroke-dasharray="2,2"/></svg>first / last record</span>
  </div>
</div>

<div class="card"><div id="lane-list"></div></div>

<div class="review">
  <div class="card">
    <div class="snbar">
      <b id="sn-title">Snippets</b>
      <label><input type="checkbox" id="others"> other drugs around it too</label>
      <span class="muted" id="sn-count"></span>
    </div>
    <div id="snips"></div>
  </div>
  <aside class="card side" id="side"></aside>
</div>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
"use strict";
var D = JSON.parse(document.getElementById('payload').textContent);
var P = D.P, ALL = D.ids, META = D.meta;
var curPt = null, curDrug = null, wired = false, ui = {others: false, limit: 400};
var PALETTE = ['#636efa', '#EF553B', '#00cc96', '#ab63fa', '#FFA15A', '#19d3f3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52'];
var DAY = 864e5;

function $(s) { return document.querySelector(s); }
function esc(s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
  return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]; }); }
function ms(d) { return d ? Date.parse(String(d).slice(0, 10) + 'T00:00:00Z') : NaN; }
function isoOf(t) { return new Date(t).toISOString().slice(0, 10); }
function days(a, b) { return (a && b) ? Math.round((ms(b) - ms(a)) / DAY) : null; }
function cap(s) { s = String(s || ''); return s.charAt(0).toUpperCase() + s.slice(1); }
function rgba(hex, a) { var h = hex.replace('#', ''); return 'rgba(' + parseInt(h.substr(0, 2), 16) + ',' + parseInt(h.substr(2, 2), 16) + ',' + parseInt(h.substr(4, 2), 16) + ',' + a + ')'; }
function reEsc(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }
function minmax(a) { var lo = Infinity, hi = -Infinity; a.forEach(function (x) { if (isFinite(x)) { if (x < lo) lo = x; if (x > hi) hi = x; } }); return lo <= hi ? [lo, hi] : null; }
function sgn(v) { return v == null ? '' : (v > 0 ? '+' : '') + v; }
function f3(v) { return v == null ? '–' : Number(v).toFixed(2); }

var FILTERS = [
  ['all', 'every patient on this page', function () { return true; }],
  ['first', 'first drug differs', function (p) { return p.met && !p.met.first_match; }],
  ['missed', 'gold episodes the pipeline missed', function (p) { return p.gold.some(function (e) { return e.st === 'missed'; }); }],
  ['spurious', 'pipeline episodes with no gold match', function (p) { return p.pred.some(function (e) { return e.st === 'spurious'; }); }],
  ['count', 'number of episodes differs', function (p) { return p.met && p.met.n_gold !== p.met.n_pred; }],
  ['nopred', 'no pipeline episodes', function (p) { return !p.pred.length; }]];
function visibleIds() {
  var f = FILTERS.filter(function (x) { return x[0] === $('#filt').value; })[0] || FILTERS[0];
  return ALL.filter(function (b) { return f[2](P[b]); });
}

// ------------------------------------------------------------------ drugs
function eps(kind, g) { return P[curPt][kind].filter(function (e) { return e.g === g; }); }
function laneCounts(p, g) {
  var gl = p.gold.filter(function (e) { return e.g === g; }), pl = p.pred.filter(function (e) { return e.g === g; });
  var mm = p.m.filter(function (m) { return m.g === g; });
  return {m: mm.length, mu: mm.filter(function (m) { return m.u; }).length, gold: gl.length, pred: pl.length,
          matched: gl.filter(function (e) { return e.st === 'matched'; }).length,
          missed: gl.filter(function (e) { return e.st === 'missed'; }).length,
          spurious: pl.filter(function (e) { return e.st === 'spurious'; }).length};
}
function laneRange(g) {
  var p = P[curPt], t = [];
  p.m.forEach(function (m) { if (m.g === g) t.push(ms(m.d)); });
  p.gold.concat(p.pred).forEach(function (e) { if (e.g === g) t.push(ms(e.s), ms(e.e)); });
  return minmax(t);
}
function firstProblemDrug(p) {
  for (var i = 0; i < p.drugs.length; i++) { var c = laneCounts(p, p.drugs[i]); if (c.missed || c.spurious) return p.drugs[i]; }
  return p.drugs[0] || null;
}

// ------------------------------------------------------------------ navigation
function fillPatients() {
  var ids = visibleIds(), sel = $('#ptSel');
  sel.innerHTML = ids.map(function (b) {
    var m = P[b].met;
    return '<option value="' + esc(b) + '">Patient ' + esc(b) + (m && m.f1 != null ? '  ·  episode F1 ' + f3(m.f1) : '') + '</option>';
  }).join('');
  if (!ids.length) { curPt = null; $('#pt-counter').textContent = 'no patient matches'; return; }
  showPatient(ids.indexOf(curPt) >= 0 ? curPt : ids[0]);
}
function showPatient(b, g) {
  curPt = String(b);
  var ids = visibleIds();
  $('#ptSel').value = curPt;
  $('#pt-counter').textContent = 'patient ' + (ids.indexOf(curPt) + 1) + ' of ' + ids.length +
                                 (ids.length < ALL.length ? ' (of ' + ALL.length + ' on this page)' : '');
  curDrug = g || firstProblemDrug(P[curPt]);
  ui.limit = 400;
  refresh();
  zoomLane(false);
}
function stepPatient(d) {
  var ids = visibleIds(); if (!ids.length) return;
  var i = ids.indexOf(curPt);
  showPatient(ids[((i + d) % ids.length + ids.length) % ids.length]);
}
function stepDrug(d) {
  var ds = P[curPt].drugs, i = ds.indexOf(curDrug);
  if (!ds.length) return;
  curDrug = ds[((i + d) % ds.length + ds.length) % ds.length]; refresh();
}
function selectDrug(g) { if (g !== curDrug) { curDrug = g; ui.limit = 400; refresh(); } }
function zoomLane(on) {
  var el = $('#main-plot'); if (!window.Plotly || !el.layout) return;
  var rg = on && curDrug ? laneRange(curDrug) : null;
  if (!rg) { Plotly.relayout(el, {'xaxis.autorange': true}); return; }
  var pad = Math.max(90 * DAY, (rg[1] - rg[0]) * 0.08);
  Plotly.relayout(el, {'xaxis.range': [isoOf(rg[0] - pad), isoOf(rg[1] + pad)]});
}

// ------------------------------------------------------------------ summary
function renderSummary() {
  var p = P[curPt], m = p.met, el = $('#summary');
  if (!m) { el.innerHTML = '<span class="muted">Patient ' + esc(curPt) + ' is not in the scored scope (no period covered by both sources).</span>'; return; }
  var f1c = m.f1 == null ? 'meh' : m.f1 >= 0.8 ? 'good' : m.f1 >= 0.5 ? 'meh' : 'bad';
  el.innerHTML =
    '<b class="k">Episodes</b><span class="pill ' + f1c + '">F1 ' + f3(m.f1) + '</span>' +
    m.tp + ' matched · gold ' + m.n_gold + ' · pipeline ' + m.n_pred +
    (p.win ? ' · <span class="muted">scored ' + p.win[0] + ' – ' + p.win[1] + '</span>' : '') + '<br>' +
    '<b class="k">First drug</b><span class="pill ' + (m.first_match ? 'good' : 'bad') + '">' + (m.first_match ? 'same' : 'differs') + '</span>' +
    'gold <b>' + esc(cap(m.first_gold || '–')) + '</b> · pipeline <b>' + esc(cap(m.first_pred || '–')) + '</b>' +
    (m.first_diff != null ? ' · start ' + sgn(m.first_diff) + ' days' : '') + '<br>' +
    '<b class="k">Sequence</b>gold: ' + esc(m.seq_gold || '–') + '<br><b class="k"></b>pipeline: ' + esc(m.seq_pred || '–');
}

// ------------------------------------------------------------------ timeline
function symOf(m) { var s = String(m.s || '').toLowerCase(); return s === 'stop' ? 'x' : s === 'start' ? 'triangle-up' : 'circle'; }
function buildFigure() {
  var p = P[curPt], drugs = p.drugs, yOf = {}, data = [], shapes = [];
  drugs.forEach(function (g, i) { yOf[g] = i; });

  p.pred.forEach(function (e) {
    if (!e.s) return;
    var y = yOf[e.g], c = PALETTE[y % 10], x1 = e.e || e.s;
    if (x1 === e.s) x1 = isoOf(ms(e.s) + DAY);
    var met = [e.n != null ? e.n + ' mentions' : '', e.pur != null ? 'purity ' + e.pur : '', e.gap != null ? 'max gap ' + e.gap + 'd' : ''].filter(Boolean).join(' · ');
    var st = e.st === 'matched' ? 'matched gold #' + e.mo + ' (IoU ' + f3(e.iou) + ')' : e.st === 'spurious' ? 'NO GOLD MATCH' : 'outside scored period';
    data.push({type: 'scatter', x: [e.s, x1, x1, e.s, e.s], y: [y - .38, y - .38, y + .02, y + .02, y - .38], mode: 'lines',
      fill: 'toself', fillcolor: rgba(c, .22), line: {width: e.st === 'spurious' ? 2 : 1, color: rgba(c, .85), dash: e.st === 'spurious' ? 'dash' : 'solid'},
      hoveron: 'fills', hoverinfo: 'text', showlegend: false,
      text: '<b>pipeline #' + e.o + '</b> ' + esc(cap(e.g)) + '<br>' + e.s + ' → ' + (e.e || '?') + '<br>' + st + (met ? '<br>' + met : '')});
  });
  p.gold.forEach(function (e) {
    if (!e.s) return;
    var y = yOf[e.g], filled = e.rule && e.rule !== 'stop_date';
    var st = e.st === 'matched' ? 'matched pipeline #' + e.mp + ' (IoU ' + f3(e.iou) + ')' : e.st === 'missed' ? 'MISSED by the pipeline' : 'outside scored period';
    data.push({type: 'scatter', x: [e.s, e.e || e.s], y: [y - .44, y - .44], mode: 'lines', showlegend: false,
      line: {color: '#d23b3a', width: 5, dash: filled ? 'dot' : 'solid'}, hoverinfo: 'text',
      text: '<b>gold #' + e.o + '</b> ' + esc(e.raw || e.g) + '<br>' + e.s + ' → ' + (e.e || '?') +
            '<br>end from: ' + esc(e.how || '?') + '<br>' + st});
  });
  drugs.forEach(function (g, i) {
    var mm = p.m.filter(function (m) { return m.g === g && m.d; }); if (!mm.length) return;
    var c = PALETTE[i % 10];
    data.push({type: 'scatter', mode: 'markers', x: mm.map(function (m) { return m.d; }), y: mm.map(function () { return i - .18; }),
      customdata: mm.map(function (m) { return m.i; }),
      text: mm.map(function (m) { return [m.s && m.s !== 'na' ? 'status ' + m.s : '', m.t ? m.t : '', m.dose ? m.dose : '',
                                          m.u ? '' : 'not used by the pipeline', 'click for the snippet'].filter(Boolean).join(' · '); }),
      marker: {size: 8, symbol: mm.map(symOf), color: mm.map(function (m) { return m.u ? c : '#fff'; }),
               line: {width: 1.3, color: mm.map(function (m) { return m.u ? '#fff' : c; })}},
      hovertemplate: '<b>' + esc(cap(g)) + '</b> %{x|%Y-%m-%d}<br>%{text}<extra></extra>', showlegend: false});
  });

  if (p.win) shapes.push({type: 'rect', x0: p.win[0], x1: p.win[1], yref: 'paper', y0: 0, y1: 1,
                          fillcolor: 'rgba(46,134,193,0.07)', line: {width: 0}, layer: 'below'});
  if (curDrug != null && yOf[curDrug] != null) {
    var y = yOf[curDrug];
    shapes.push({type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: y - .5, y1: y + .5, fillcolor: 'rgba(255,214,90,0.17)', line: {width: 0}, layer: 'below'});
  }
  [p.first, p.last].forEach(function (d) { if (d) shapes.push({type: 'line', x0: d, x1: d, yref: 'paper', y0: 0, y1: 1, line: {color: '#999', width: 1, dash: 'dot'}}); });

  var layout = {
    height: Math.max(260, 100 + drugs.length * 50), margin: {l: 150, r: 20, t: 10, b: 40}, hovermode: 'closest',
    plot_bgcolor: '#fff', paper_bgcolor: '#fff', showlegend: false, dragmode: 'zoom', uirevision: curPt,
    xaxis: {type: 'date', showgrid: true, gridcolor: 'rgba(0,0,0,0.08)'},
    yaxis: {tickvals: drugs.map(function (g, i) { return i; }),
            ticktext: drugs.map(function (g) { return (g === curDrug ? '▶ ' : '') + cap(g); }),
            range: [-.6, drugs.length - .4], fixedrange: true, showgrid: false, zeroline: false},
    shapes: shapes
  };
  return {data: data, layout: layout};
}
function renderPlot() {
  var el = $('#main-plot');
  $('#plot-title').textContent = 'Patient ' + curPt;
  var f = buildFigure();
  Plotly.react(el, f.data, f.layout, {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d']});
  if (!wired) {
    wired = true;
    el.on('plotly_click', function (ev) {
      var pt = ev.points && ev.points[0]; if (!pt || pt.customdata == null) return;
      var m = P[curPt].m.filter(function (x) { return x.i === pt.customdata; })[0]; if (!m) return;
      selectDrug(m.g); jumpToSnippet(m.i);
    });
  }
}

// ------------------------------------------------------------------ drug table
function renderLanes() {
  var p = P[curPt], el = $('#lane-list');
  if (!p.drugs.length) { el.innerHTML = '<p class="empty">No drugs for this patient.</p>'; return; }
  var h = '<table class="lanes"><tr><th>drug</th><th>mentions (used)</th><th>gold episodes</th><th>pipeline episodes</th><th>matched</th><th>missed</th><th>spurious</th></tr>';
  p.drugs.forEach(function (g) {
    var c = laneCounts(p, g);
    h += '<tr data-g="' + esc(g) + '" class="' + (g === curDrug ? 'on' : '') + '"><td><b>' + esc(cap(g)) + '</b></td>' +
      '<td>' + c.m + (c.mu !== c.m ? ' <span class="muted">(' + c.mu + ')</span>' : '') + '</td>' +
      '<td>' + (c.gold || '—') + '</td><td>' + (c.pred || '—') + '</td><td>' + (c.matched || '—') + '</td>' +
      '<td>' + (c.missed ? '<span class="pill bad">' + c.missed + '</span>' : '—') + '</td>' +
      '<td>' + (c.spurious ? '<span class="pill bad">' + c.spurious + '</span>' : '—') + '</td></tr>';
  });
  el.innerHTML = h + '</table>';
}

// ------------------------------------------------------------------ compare panel
function stPill(st) {
  var cls = st === 'matched' ? 'good' : (st === 'missed' || st === 'spurious') ? 'bad' : 'meh';
  return '<span class="pill ' + cls + '">' + esc(st) + '</span>';
}
function renderSide() {
  var el = $('#side'), p = P[curPt], g = curDrug;
  if (g == null) { el.innerHTML = '<p class="empty">Pick a drug.</p>'; return; }
  var gl = eps('gold', g), pl = eps('pred', g), rg = laneRange(g), c = laneCounts(p, g);
  var h = '<h3>' + esc(cap(g)) + ' · patient ' + esc(curPt) + '</h3><p class="why">' + c.m + ' mentions' +
          (c.mu !== c.m ? ' (' + c.mu + ' used by the pipeline)' : '') + (rg ? ', ' + isoOf(rg[0]) + ' – ' + isoOf(rg[1]) : '') +
          ' · record ' + (p.first || '?') + ' – ' + (p.last || '?') + '</p>';
  h += '<h4 style="color:#d23b3a">Gold episodes</h4>';
  h += gl.length ? '<table class="cmp"><tr><th>#</th><th>dates</th><th>end from</th><th></th><th>pipeline</th><th>IoU</th><th>Δstart</th><th>Δend</th></tr>' +
    gl.map(function (e) {
      return '<tr><td>' + e.o + '</td><td class="nw">' + (e.s || '?') + '<br>' + (e.e || '?') + '</td><td>' + (e.rule === 'stop_date' ? 'STOP_DATE' : '<span class="muted">' + esc(e.how || '?') + '</span>') + '</td>' +
        '<td>' + stPill(e.st) + '</td><td>' + (e.mp != null ? '#' + e.mp : '') + '</td><td>' + (e.iou != null ? f3(e.iou) : '') + '</td>' +
        '<td>' + sgn(e.ds) + '</td><td>' + sgn(e.de) + '</td></tr>';
    }).join('') + '</table>' : '<p class="why">No gold episode of this drug.</p>';
  h += '<h4 style="color:#2d62ae">Pipeline episodes</h4>';
  h += pl.length ? '<table class="cmp"><tr><th>#</th><th>dates</th><th>mentions</th><th>purity</th><th>max gap</th><th></th><th>gold</th></tr>' +
    pl.map(function (e) {
      return '<tr><td>' + e.o + '</td><td class="nw">' + (e.s || '?') + '<br>' + (e.e || '?') + '</td><td>' + (e.n != null ? e.n : '') +
        '</td><td>' + (e.pur != null ? e.pur : '') + '</td><td>' + (e.gap != null ? e.gap + 'd' : '') + '</td><td>' + stPill(e.st) +
        '</td><td>' + (e.mo != null ? '#' + e.mo : '') + '</td></tr>';
    }).join('') + '</table>' : '<p class="why">No pipeline episode of this drug.</p>';
  h += '<div class="help">Δ = pipeline minus gold, in days (Δend only where STOP_DATE is known). ' +
       'Matching is one-to-one, same drug, by overlap within the scored period. Pipeline episodes are numbered from 1 here (order + 1 in the CSVs). ' +
       '<kbd>j</kbd>/<kbd>k</kbd> next/previous drug · <kbd>n</kbd>/<kbd>p</kbd> next/previous patient.</div>';
  el.innerHTML = h;
}

// ------------------------------------------------------------------ snippets
var CUE = 'stop(?:s|ped|ping)?|discontinu\\w*|cease[sd]?|ceasing|withdr[ae]wn?|withdrawal|' +
  'switch(?:ed|ing)?|chang(?:e|ed|ing) (?:to|over)|start(?:s|ed|ing)?|commenc\\w*|initiat\\w*|' +
  're-?start\\w*|re-?introduc\\w*|re-?challeng\\w*|titrat\\w*|taper\\w*|cross[- ]?(?:titrat|taper)\\w*|' +
  'wean\\w*|reduc\\w*|increas\\w*|declin\\w*|refus\\w*|non[- ]?complian\\w*|non[- ]?adheren\\w*|' +
  'no longer|came off|come off|not taking|previously|history of|in the past|years ago|died|deceased';
function hl(t, names) {
  var alt = names.filter(Boolean).map(function (n) { return reEsc(esc(n)); }).join('|');
  var re = new RegExp((alt ? '(' + alt + ')|' : '()') + '\\b(' + CUE + ')\\b', 'gi');
  return esc(t).replace(re, function (all, d) { return d ? '<mark>' + all + '</mark>' : '<em class="cue">' + all + '</em>'; });
}
function snipHTML(m, names) {
  var target = m.g === curDrug, chips = '', s = String(m.s || '').toLowerCase();
  if (m.s && s !== 'na') chips += '<span class="' + (s === 'stop' ? 'stop' : s === 'start' ? 'start' : 'sx') + '">' + esc(m.s) + '</span>';
  if (m.t) chips += '<span class="sx">' + esc(m.t) + '</span>';
  if (m.dose) chips += '<span class="sx">' + esc(m.dose) + '</span>';
  if (m.src) chips += '<span class="sx">' + esc(m.src) + '</span>';
  if (!m.u) chips += '<span class="warnc" title="dropped by the pipeline\'s dose filter or the >5 records rule">not used by pipeline</span>';
  return '<div class="sn' + (target ? '' : ' oth') + (m.u ? '' : ' unused') + '" id="sn-' + m.i + '"><div class="sh"><b>' + esc(m.d) +
    '</b><span class="sg">' + esc(m.r || m.g) + '</span>' + chips + '</div>' +
    (m.tx ? '<div class="tx">' + hl(m.tx, names.concat([m.r])) + '</div>' : '') + '</div>';
}
function renderSnips() {
  var p = P[curPt], g = curDrug, el = $('#snips');
  if (g == null) { el.innerHTML = ''; return; }
  var rg = laneRange(g);
  $('#sn-title').textContent = 'Snippets · ' + cap(g);
  var shown = p.m.filter(function (m) {
    if (!m.d) return false;
    if (m.g === g) return true;
    var t = ms(m.d);
    return ui.others && rg && t >= rg[0] - 180 * DAY && t <= rg[1] + 180 * DAY;
  });
  var nT = shown.filter(function (m) { return m.g === g; }).length;
  $('#sn-count').textContent = nT + ' mentions of ' + g + (ui.others ? ', ' + (shown.length - nT) + ' of other drugs' : '');

  var marks = [];
  function mk(d, lab, cls, o) { if (d) marks.push({t: ms(d), o: o, d: d, lab: lab, cls: cls}); }
  mk(p.first, 'first record', 'r', 0); mk(p.last, 'last record', 'r', 2);
  if (p.win) { mk(p.win[0], 'scored period starts', 'w', 0); mk(p.win[1], 'scored period ends', 'w', 2); }
  eps('pred', g).forEach(function (e) { mk(e.s, 'pipeline #' + e.o + ' start', 'p', 0); mk(e.e, 'pipeline #' + e.o + ' end', 'p', 2); });
  eps('gold', g).forEach(function (e) { mk(e.s, 'gold #' + e.o + ' start', 'h', 0);
    mk(e.e, 'gold #' + e.o + ' end' + (e.rule && e.rule !== 'stop_date' ? ' (filled in)' : ''), 'h', 2); });
  var rows = shown.map(function (m) { return {t: ms(m.d), o: 1, m: m}; }).concat(marks);
  rows.sort(function (a, b) { return a.t - b.t || a.o - b.o; });

  var names = [g], h = '', lastT = null, n = 0, pend = [];
  function flush() {
    if (!pend.length) return;
    h += '<div class="bm ' + pend[0].cls + '">' + esc(pend.map(function (k) { return k.lab; }).join(' · ')) + ' · ' + pend[0].d + '</div>';
    pend = [];
  }
  rows.forEach(function (row) {
    if (!row.m) { if (pend.length && (pend[0].d !== row.d || pend[0].cls !== row.cls)) flush(); pend.push(row); return; }
    flush();
    if (n >= ui.limit) return;
    if (row.m.g === g) {
      if (lastT !== null) { var gap = Math.round((row.t - lastT) / DAY);
        if (gap >= 180) h += '<div class="gap">— ' + gap + ' days with no mention of ' + esc(g) + ' —</div>'; }
      lastT = row.t;
    }
    h += snipHTML(row.m, names); n++;
  });
  flush();
  if (shown.length > ui.limit) h += '<p><button class="ghost" id="more">show ' + (shown.length - ui.limit) + ' more</button></p>';
  if (!META.snippets) h = '<p class="muted" style="font-size:12px">Snippet text was not included in this page (built with --no-snippets or no snippet column).</p>' + h;
  el.innerHTML = h || '<p class="empty">No mentions to show.</p>';
}
function jumpToSnippet(i) {
  var el = document.getElementById('sn-' + i);
  if (!el) { ui.limit = 1e6; renderSnips(); el = document.getElementById('sn-' + i); }
  if (!el) { ui.others = true; $('#others').checked = true; renderSnips(); el = document.getElementById('sn-' + i); }
  if (el) { el.scrollIntoView({behavior: 'smooth', block: 'center'}); el.classList.add('flash');
            setTimeout(function () { el.classList.remove('flash'); }, 1600); }
}

// ------------------------------------------------------------------ wiring
function refresh() { renderSummary(); renderPlot(); renderLanes(); renderSide(); renderSnips(); }
$('#filt').innerHTML = FILTERS.map(function (f) {
  var n = ALL.filter(function (b) { return f[2](P[b]); }).length;
  return '<option value="' + f[0] + '">' + f[1] + ' (' + n + ')</option>'; }).join('');
$('#filt').addEventListener('change', function () { this.blur(); fillPatients(); });
$('#ptSel').addEventListener('change', function () { showPatient(this.value); this.blur(); });
$('#pt-prev').onclick = function () { stepPatient(-1); };
$('#pt-next').onclick = function () { stepPatient(1); };
$('#z-lane').onclick = function () { zoomLane(true); };
$('#z-all').onclick = function () { zoomLane(false); };
$('#others').addEventListener('change', function () { ui.others = this.checked; renderSnips(); });
$('#lane-list').addEventListener('click', function (e) { var tr = e.target.closest('tr[data-g]'); if (tr) selectDrug(tr.dataset.g); });
$('#snips').addEventListener('click', function (e) { if (e.target.id === 'more') { ui.limit += 400; renderSnips(); } });
document.addEventListener('keydown', function (e) {
  var tag = e.target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === 'j') stepDrug(1); else if (e.key === 'k') stepDrug(-1);
  else if (e.key === 'n') stepPatient(1); else if (e.key === 'p') stepPatient(-1);
});
fillPatients();
</script>
</body>
</html>
"""
