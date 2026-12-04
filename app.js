/* Bean Classification Lab · the interface.  Models run in worker.js (ml.js); the virtual camera in cvs.js. */
'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const COLS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#8c564b', '#17becf', '#7f7f7f', '#bcbd22', '#1f3b73'];
const MAR = '#8C1D40', GOLD = '#FFC627', INK = '#18151a', MUT = '#5c5660';
const fmt3 = v => v == null || !isFinite(v) ? '–' : v.toFixed(3), pct = (v, d = 1) => (v * 100).toFixed(d) + '%', pts = v => (v >= 0 ? '+' : '−') + Math.abs(v * 100).toFixed(1) + ' pts';
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const BEAN16 = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation', 'Eccentricity', 'ConvexArea', 'EquivDiameter', 'Extent', 'Solidity', 'roundness', 'Compactness', 'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4'];
const DIRECT = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'ConvexArea'], SIZE = DIRECT.concat(['EquivDiameter']);
/* scikit-learn values of the course project (same frozen split), shown beside the live numbers */
const SK = { sel: { name: 'One-vs-one logistic, C = 100', val: 0.9351, test: 0.9360, correct: 1874, n: 2032 }, softmax: { val: 0.9323, test: 0.9359 }, lda: { val: 0.9197, test: 0.9198 }, nb: { val: 0.9076, test: 0.9043 }, qda: { val: 0.9280 },
  mc: [['Softmax (C = 100)', 5, 6, 1.0], ['LDA (shrinkage 0.6)', 64, 28, 2.2e-4], ['Naive Bayes', 88, 30, 8.6e-8]] };
const CGRID = [0.01, 0.1, 1, 10, 100, 1000], SGRID = [0, 0.2, 0.4, 0.6, 0.8, 1];
const FAM = { lda: 'LDA', softmax: 'Softmax', ovr: 'One-vs-rest', ovo: 'One-vs-one', nb: 'Naive Bayes', qda: 'QDA', majority: 'Majority' };
const cfgName = c => FAM[c.family] + (c.family === 'lda' ? ` (shrinkage ${c.s})` : c.C != null && ['softmax', 'ovr', 'ovo'].includes(c.family) ? ` (C = ${fmtC(c.C)})` : '');
const fmtC = c => c >= 1 ? String(+c.toFixed(c < 10 ? 2 : 0)) : String(+c.toPrecision(2));
const cfgKey = c => c.family + (c.family === 'lda' ? ':' + c.s : ['softmax', 'ovr', 'ovo'].includes(c.family) ? ':' + c.C : '');

/* ---------------- workers ---------------- */
function mkWorker() { const w = new Worker('worker.js'); w.cb = new Map(); w.n = 0;
  w.onmessage = e => { const h = w.cb.get(e.data.id); if (!h) return; if (e.data.partial) { h.part && h.part(e.data); return; } w.cb.delete(e.data.id); e.data.out && e.data.out.error ? h.rej(e.data.out.error) : h.res(e.data.out); };
  return w; }
function call(w, op, payload = {}, part) { return new Promise((res, rej) => { const id = ++w.n; w.cb.set(id, { res, rej, part }); w.postMessage(Object.assign({ id, op }, payload)); }); }
let W1 = mkWorker(), W2 = mkWorker();

/* ---------------- state ---------------- */
const ST = { D: null, cfg: null, S: null, fit: null, grid: null, gridKey: '', test: {}, sel: { cell: null }, probe: null, camCls: 'SIRA', view: 'board', med: null };
const baseCfg = () => ({ family: 'ovo', C: 100 });
const baseS = () => ({ features: ST.D.features.map((_, j) => j), scaling: 'standard', zoom: 0, noise: 0, trainFrac: 1, seed: 0 });
const sKey = S => JSON.stringify([S.features, S.scaling, S.zoom, S.noise, S.trainFrac]);

/* ---------------- data ---------------- */
async function loadProject() {
  $('#vsub').textContent = 'Loading the UCI Dry Bean data (frozen project split)…';
  const files = ['DryBean_Train.csv', 'DryBean_Validation.csv', 'DryBean_Test.csv'];
  const texts = await Promise.all(files.map(f => fetch('project/data/' + f).then(r => { if (!r.ok) throw new Error(f); return r.text(); })));
  const tabs = texts.map(ML.parseTable), tg = tabs[0].header.indexOf('Class');
  const classes = [...new Set(tabs[0].rows.map(r => r[tg]))].sort(), features = tabs[0].header.filter((_, j) => j !== tg);
  const X = [], y = [], part = [];
  tabs.forEach((t, p) => t.rows.forEach(r => { X.push(r.filter((_, j) => j !== tg).map(Number)); y.push(classes.indexOf(r[tg])); part.push(p); }));
  setData({ name: 'UCI Dry Bean · the project data', project: true, X, y, part, classes, features, read: 13611, dups: 68, missing: 0 });
}
function setData(D) {
  D.isBean = BEAN16.every(f => D.features.includes(f));
  ST.D = D; ST.fit = null; ST.test = {}; ST.grid = null; ST.scal = null; CAMR = null; ST.gridKey = ''; ST.sel = { cell: null }; ST.probe = null;
  const payload = { data: { X: D.X, y: D.y, part: D.part, classes: D.classes, features: D.features } };
  W2.terminate(); W2 = mkWorker();
  Promise.all([call(W1, 'data', payload), call(W2, 'data', payload)]).then(() => { ST.cfg = baseCfg(); ST.S = baseS(); medians(); buildConsole(); run(); });
  const n = [0, 0, 0]; D.part.forEach(p => n[p]++);
  $('#vsub').innerHTML = `${esc(D.name)} · ${D.X.length.toLocaleString()} ${D.isBean ? 'grains' : 'rows'} · ${D.classes.length} classes · ${D.features.length} features · Training ${n[0].toLocaleString()} / Validation ${n[1].toLocaleString()} / Test ${n[2].toLocaleString()}`;
  $('#tab-cam').disabled = !D.isBean; $('#tab-cam').title = D.isBean ? '' : 'Needs the 16 Dry Bean shape features';
  $('#lev-z').hidden = !D.isBean;
}
function medians() { const D = ST.D; ST.med = D.classes.map((_, k) => D.features.map((_, j) => { const v = []; D.X.forEach((x, i) => { if (D.part[i] === 0 && D.y[i] === k) v.push(x[j]); }); v.sort((a, b) => a - b); return v[v.length >> 1]; })); }

/* ---------------- console ---------------- */
function buildConsole() {
  const D = ST.D;
  $('#fam').innerHTML = [['lda', 'LDA', 'generative · Eq. 6'], ['softmax', 'Softmax', 'one joint model · Eq. 7'], ['ovr', 'One-vs-rest', `${D.classes.length} binary models`], ['ovo', 'One-vs-one', `${D.classes.length * (D.classes.length - 1) / 2} pairwise · Eq. 8`]]
    .map(([f, n, s]) => `<button type="button" data-f="${f}">${n}<small>${s}</small></button>`).join('');
  $('#fam2').innerHTML = [['nb', 'Naive Bayes'], ['qda', 'QDA (curved)'], ['majority', 'Majority']].map(([f, n]) => `<button type="button" data-f="${f}">${n}</button>`).join('');
  $$('#fam button,#fam2 button').forEach(b => b.onclick = () => { const f = b.dataset.f, c = { family: f };
    if (f === 'lda') c.s = ST.cfg.family === 'lda' ? ST.cfg.s : 0.6; else if (['softmax', 'ovr', 'ovo'].includes(f)) c.C = ST.cfg.C != null ? ST.cfg.C : 100;
    ST.cfg = c; run(); });
  $('#feats').innerHTML = D.features.map((f, j) => `<label title="${esc(f)}"><input type="checkbox" data-j="${j}">${esc(f)}</label>`).join('');
  $$('#feats input').forEach(i => i.onchange = () => { const s = $$('#feats input').filter(x => x.checked).map(x => +x.dataset.j); if (s.length < 1) { i.checked = true; return; } ST.S.features = s; $('#fpre').value = 'custom'; run(); });
  $('#fpre').querySelectorAll('option').forEach(o => { if (['direct', 'shape', 'size'].includes(o.value)) o.disabled = !D.isBean; });
  const drifts = [
    ['Baseline', '', 'the project’s model', (c, S) => {}],
    ['Raw pixels', 'd', 'no scaling', (c, S) => { S.scaling = 'none'; }],
    ['C = 0.01', 'd', 'strong penalty', (c, S) => { if (c.C == null) Object.assign(c, { family: 'softmax' }); c.C = 0.01; }],
    ['C = 1000', 'u', 'weak penalty', (c, S) => { if (c.C == null) Object.assign(c, { family: 'softmax' }); c.C = 1000; }],
    ['Softmax', '', 'instead of one-vs-one', (c) => { c.family = 'softmax'; }],
    ['LDA', '', 'shrinkage 0.6', (c) => { c.family = 'lda'; c.s = 0.6; delete c.C; }],
    ['QDA', '', 'curved boundaries', (c) => { c.family = 'qda'; delete c.C; }],
    ['10% of Training', 'd', 'fewer grains', (c, S) => { S.trainFrac = 0.1; }],
    ['Camera 10% closer', 'd', 'new camera', (c, S) => { S.zoom = 0.1; }, true],
    ['Camera 10% farther', 'd', 'new camera', (c, S) => { S.zoom = -0.1; }, true],
    ['Noise 2%', 'd', 'measurement error', (c, S) => { S.noise = 0.02; }],
    ['Shape only', '', 'no size features', (c, S) => { S.features = D.features.map((f, j) => SIZE.includes(f) ? -1 : j).filter(j => j >= 0); }, true],
    ['Size only', '', '6 size features', (c, S) => { S.features = D.features.map((f, j) => SIZE.includes(f) ? j : -1).filter(j => j >= 0); }, true]];
  $('#drifts').innerHTML = drifts.map((d, i) => d[4] && !D.isBean ? '' : `<button type="button" class="chip" data-i="${i}" title="${esc(d[2])}">${d[1] ? `<span class="arr ${d[1]}">${d[1] === 'u' ? '▲' : '▼'}</span>` : ''}${esc(d[0])}</button>`).join('');
  $$('#drifts .chip').forEach(b => b.onclick = () => { const c = baseCfg(), S = baseS(); drifts[+b.dataset.i][3](c, S); ST.cfg = c; ST.S = S; ST.drift = +b.dataset.i; $('#fpre').value = 'all'; run(); });
  ST.drift = 0;
}
$('#r-c').oninput = e => { ST.cfg.C = +Math.pow(10, +e.target.value).toPrecision(3); syncConsole(); runSoon(); };
$('#r-s').oninput = e => { ST.cfg.s = +(+e.target.value).toFixed(1); syncConsole(); runSoon(); };
$$('#scal button').forEach(b => b.onclick = () => { ST.S.scaling = b.dataset.v; run(); });
$('#fpre').onchange = e => { const v = e.target.value, D = ST.D; if (v === 'custom') return;
  ST.S.features = D.features.map((f, j) => (v === 'all' || (v === 'direct' && DIRECT.includes(f)) || (v === 'size' && SIZE.includes(f)) || (v === 'shape' && !SIZE.includes(f))) ? j : -1).filter(j => j >= 0); run(); };
$('#r-tf').oninput = e => { ST.S.trainFrac = +e.target.value; syncConsole(); runSoon(); };
$('#r-z').oninput = e => { ST.S.zoom = +e.target.value; syncConsole(); runSoon(); };
$('#r-n').oninput = e => { ST.S.noise = +e.target.value; syncConsole(); runSoon(); };
$('#b-base').onclick = () => { ST.cfg = baseCfg(); ST.S = baseS(); ST.drift = 0; $('#fpre').value = 'all'; run(); };
$('#t-math').onchange = e => document.body.classList.toggle('showmath', e.target.checked);
function syncConsole() {
  const c = ST.cfg, S = ST.S;
  $$('#fam button,#fam2 button').forEach(b => b.classList.toggle('on', b.dataset.f === c.family));
  $('#lev-c').hidden = !['softmax', 'ovr', 'ovo'].includes(c.family); $('#lev-s').hidden = c.family !== 'lda';
  if (c.C != null) { $('#r-c').value = Math.log10(c.C); $('#o-c').textContent = fmtC(c.C); }
  if (c.s != null) { $('#r-s').value = c.s; $('#o-s').textContent = c.s.toFixed(1); }
  $$('#scal button').forEach(b => b.classList.toggle('on', b.dataset.v === S.scaling));
  $$('#feats input').forEach(i => { i.checked = S.features.includes(+i.dataset.j); }); $('#o-nf').textContent = `${S.features.length} of ${ST.D.features.length}`;
  $('#r-tf').value = S.trainFrac; $('#o-tf').textContent = Math.round(S.trainFrac * 100) + '%';
  $('#r-z').value = S.zoom; $('#o-z').textContent = (S.zoom > 0 ? '+' : '') + Math.round(S.zoom * 100) + '%';
  $('#r-n').value = S.noise; $('#o-n').textContent = (S.noise * 100).toFixed(1) + '%';
  $$('#drifts .chip').forEach(b => b.classList.toggle('on', +b.dataset.i === ST.drift));
  const n = [0, 0, 0]; ST.D.part.forEach(p => n[p]++);
  $('#dinfo').innerHTML = `<span>Rows read</span><b>${ST.D.read.toLocaleString()}</b><span>Duplicates removed</span><b>${ST.D.dups.toLocaleString()}</b><span>Classes</span><b>${ST.D.classes.length}</b><span>Training used</span><b>${Math.round(n[0] * S.trainFrac).toLocaleString()} of ${n[0].toLocaleString()}</b><span>Validation</span><b>${n[1].toLocaleString()}</b><span>Test</span><b>${n[2].toLocaleString()} 🔒</b>`;
}

/* ---------------- run ---------------- */
let tmr = null, runId = 0;
function runSoon() { clearTimeout(tmr); tmr = setTimeout(run, 180); }
async function run() {
  if (!ST.D) return; syncConsole(); const my = ++runId; $('#busy').hidden = false;
  const k = sKey(ST.S); if (k !== ST.gridKey) { ST.gridKey = k; ST.grid = null; ST.test = {}; startGrid(); }
  try { const r = await call(W1, 'fit', { cfg: ST.cfg, S: ST.S }); if (my !== runId) return; ST.fit = r; ST.sel.cell = null; ST.probe = null; renderBoard(); }
  catch (e) { console.error(e); }
  if (my === runId) $('#busy').hidden = true;
}
function gridList() { const L = SGRID.map(s => ({ family: 'lda', s }));
  for (const f of ['softmax', 'ovr', 'ovo']) for (const C of CGRID) L.push({ family: f, C });
  return L.concat([{ family: 'nb' }, { family: 'qda' }, { family: 'majority' }]); }
function startGrid() {
  W2.terminate(); W2 = mkWorker(); const D = ST.D, S = JSON.parse(JSON.stringify(ST.S)), key = ST.gridKey, rows = {};
  ST.gridRows = rows; const list = gridList();
  call(W2, 'data', { data: { X: D.X, y: D.y, part: D.part, classes: D.classes, features: D.features } }).then(() =>
    call(W2, 'grid', { S, list }, p => { if (key !== ST.gridKey) return; rows[p.partial.key] = p.partial; const w = (p.done / p.total * 100) + '%'; $('#g-prog').style.width = w; $('#g-prog2').style.width = w; renderExplorer(); renderPath(); }))
    .then(out => { if (key !== ST.gridKey) return; ST.grid = {}; out.rows.forEach(r => ST.grid[r.key] = r); renderExplorer(); renderPath(); renderBrief(); renderTest(); if (ST.view === 'proj') renderProj(); })
    .catch(e => console.error(e));
}
const gridRows = () => ST.grid || ST.gridRows || {};
function bestOf(fams) { let b = null; Object.values(gridRows()).forEach(r => { if (fams.includes(r.cfg.family) && (!b || r.val > b.val + 1e-12 || (Math.abs(r.val - b.val) < 1e-12 && r.acc > b.acc))) b = r; }); return b; }
const ruleSel = () => bestOf(['lda', 'softmax', 'ovr', 'ovo']);

/* ---------------- canvas helpers ---------------- */
function cv(id) { const c = $(id), r = c.parentElement.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  c.width = Math.max(10, r.width * d); c.height = Math.max(10, r.height * d); const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0); return { x, w: r.width, h: r.height, c }; }
function T(x, s, X, Y, o = {}) { x.font = `${o.w || 500} ${o.px || 12}px Inter,sans-serif`; x.fillStyle = o.c || MUT; x.textAlign = o.a || 'left'; x.textBaseline = o.b || 'middle'; x.fillText(s, X, Y); }
function axes(x, L, R, Tp, B, xt, yt, xl, yl) { /* xt, yt: [[value, px]] */
  x.strokeStyle = '#e8e4e6'; x.lineWidth = 1; yt.forEach(([v, p]) => { x.beginPath(); x.moveTo(L, p); x.lineTo(R, p); x.stroke(); T(x, v, L - 6, p, { a: 'right', px: 11 }); });
  xt.forEach(([v, p]) => { T(x, v, p, B + 12, { a: 'center', px: 11 }); });
  x.strokeStyle = '#9a9498'; x.beginPath(); x.moveTo(L, Tp); x.lineTo(L, B); x.lineTo(R, B); x.stroke();
  if (xl) T(x, xl, (L + R) / 2, B + 28, { a: 'center', px: 12, w: 600, c: INK });
  if (yl) { x.save(); x.translate(L - 40, (Tp + B) / 2); x.rotate(-Math.PI / 2); T(x, yl, 0, 0, { a: 'center', px: 12, w: 600, c: INK }); x.restore(); } }
function nice(a, b, n = 5) { const span = b - a || 1, st = Math.pow(10, Math.floor(Math.log10(span / n))), m = [1, 2, 2.5, 5, 10].find(m => span / (st * m) <= n) * st, out = []; for (let v = Math.ceil(a / m) * m; v <= b + 1e-9; v += m) out.push(+v.toFixed(10)); return out; }
const tip = $('#tip'); function showTip(e, html) { if (!html) { tip.style.display = 'none'; return; } tip.innerHTML = html; tip.style.display = 'block'; tip.style.left = Math.min(innerWidth - 270, e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; }

/* ---------------- KPI gauges ---------------- */
function gauge(f, lo = 0, hi = 1, band) { const a = v => Math.PI * (1 - Math.max(0, Math.min(1, (v - lo) / (hi - lo)))), P = (v, r) => [75 + r * Math.cos(a(v)), 72 - r * Math.sin(a(v))];
  const arc = (v0, v1, c, w) => { const [x0, y0] = P(v0, 52), [x1, y1] = P(v1, 52); return `<path d="M${x0} ${y0} A52 52 0 0 1 ${x1} ${y1}" stroke="${c}" stroke-width="${w}" fill="none"/>`; };
  const [nx, ny] = P(f, 44); return `<svg class="wid" viewBox="0 0 150 82">${arc(lo, hi, '#ece6ea', 11)}${band ? arc(band[0], band[1], '#9fd4b0', 11) : ''}${arc(lo, Math.max(lo, Math.min(hi, f)), 'rgba(140,29,64,.55)', 11)}<line x1="75" y1="72" x2="${nx}" y2="${ny}" stroke="${INK}" stroke-width="3" stroke-linecap="round"/><circle cx="75" cy="72" r="5" fill="${INK}"/><text x="18" y="80" font-size="9" fill="${MUT}">${lo}</text><text x="132" y="80" font-size="9" fill="${MUT}" text-anchor="end">${hi}</text></svg>`; }
function thermo(f, mark) { const W = 126, x0 = 12; return `<svg class="wid" viewBox="0 0 150 82"><rect x="${x0}" y="26" width="${W}" height="22" rx="5" fill="#f1eef0"/><rect x="${x0}" y="26" width="${W * f}" height="22" rx="5" fill="rgba(140,29,64,.65)"/>${mark != null ? `<line x1="${x0 + W * mark}" x2="${x0 + W * mark}" y1="20" y2="54" stroke="${INK}" stroke-width="2"/><text x="${x0 + W * mark}" y="16" font-size="9" fill="${MUT}" text-anchor="middle">project ${Math.round(mark * 100)}%</text>` : ''}<text x="${x0}" y="64" font-size="9" fill="${MUT}">0%</text><text x="${x0 + W}" y="64" font-size="9" fill="${MUT}" text-anchor="end">100% of errors</text></svg>`; }
function bars2(a, b, la, lb) { const W = 110, s = v => Math.max(2, Math.min(W, v * W)); return `<svg class="wid" viewBox="0 0 150 82"><text x="2" y="24" font-size="10" fill="${MUT}">${la}</text><rect x="36" y="14" width="${s(a)}" height="14" rx="3" fill="rgba(140,29,64,.65)"/><text x="2" y="52" font-size="10" fill="${MUT}">${lb}</text><rect x="36" y="42" width="${s(b)}" height="14" rx="3" fill="#b9b3b6"/></svg>`; }
const KPI_INFO = {
  f1: ['Validation macro-F1', 'The mean of the seven per-variety F1 scores on the 2,031 Validation grains. Every variety counts the same, so the small BOMBAY class weighs as much as DERMASON.', 'macro-F1 = (1/K) Σ_k 2P_kR_k/(P_k+R_k)', 'Target ≥ 0.93 (our own band). The project selected on this number.'],
  acc: ['Grains correct', 'The share of Validation grains whose predicted variety is the true one. Balanced accuracy (below) is the mean recall per variety.', 'accuracy = Σ_k n_kk / n', 'For reference only; selection uses macro-F1.'],
  worst: ['Worst variety', 'The variety with the lowest F1. In the project it is SIRA, the variety that shares its shape with DERMASON.', 'min_k F1_k', 'Target ≥ 0.85 (ours).'],
  pair: ['Top confused pair', 'The pair of varieties with the most errors between them (both directions), as a share of all Validation errors.', 'share = (n_ab + n_ba) / Σ_{i≠j} n_ij', 'In the project (scikit-learn) SIRA ↔ DERMASON is 63 of 153 Validation errors (41%) and 83 of 158 Test errors (52.5%).'],
  lin: ['Linear vs curved', 'This model’s macro-F1 minus that of QDA, which draws curved (quadratic) boundaries with one covariance per variety. Positive or near zero: a straight boundary is enough (Topic 8, Q4).', 'Δ = F1(model) − F1(QDA, reg 0.1)', 'Healthy if Δ ≥ −0.005.'],
  gap: ['Overfitting gap', 'Training macro-F1 minus Validation macro-F1. A large gap means the model memorises the Training grains.', 'gap = F1(train) − F1(val)', 'Healthy below 0.02.'] };
function kpi(id, cls, title, wid, big, tg, need) { return `<div class="kpi ${cls}"><div class="hd"><span class="dot"></span>${title}</div><button type="button" class="qbtn" data-info="${id}" aria-label="About ${esc(title)}">?</button>${wid}<div class="fig-n">${big}</div><div class="tg">${tg}</div><div class="need">${need}</div></div>`; }
function renderKPIs() {
  const r = ST.fit, ev = r.ev, D = ST.D, K = D.classes.length, wk = ev.per.reduce((b, p, k) => p.f1 < ev.per[b].f1 ? k : b, 0), top = r.pairs[0];
  const errs = ev.n - ev.correct, dlin = ev.macroF1 - r.qda.macroF1, gap = r.et.macroF1 - ev.macroF1;
  const ref = D.project ? SK.sel.val : null;
  const st = (v, a, b) => v >= a ? 'ok' : v >= b ? 'warn' : 'alert';
  $('#kpis').innerHTML = [
    kpi('f1', st(ev.macroF1, 0.93, 0.9), 'Macro-F1 · Validation', gauge(ev.macroF1, 0.8, 1, [0.93, 1]), fmt3(ev.macroF1), `n = ${ev.n.toLocaleString()} ${D.isBean ? 'grains' : 'rows'}`, ref != null ? `project ${fmt3(ref)} · ${pts(ev.macroF1 - ref)}` : `balanced acc. ${pct(ev.balAcc)}`),
    kpi('acc', st(ev.acc, 0.92, 0.89), 'Grains correct', gauge(ev.acc, 0.8, 1), pct(ev.acc), `${ev.correct.toLocaleString()} of ${ev.n.toLocaleString()}`, `balanced ${pct(ev.balAcc)}`),
    kpi('worst', st(ev.per[wk].f1, 0.85, 0.8), 'Worst variety', gauge(ev.per[wk].f1, 0.5, 1, [0.85, 1]), fmt3(ev.per[wk].f1), esc(D.classes[wk]), `recall ${pct(ev.per[wk].r)}`),
    kpi('pair', 'neu', 'Top confused pair', thermo(top ? top.share : 0, D.project ? 0.41 : null), top ? pct(top.share, 0) : '–', top ? esc(top.pair) : 'no errors', top ? `${top.errors} of ${errs} errors` : ''),
    kpi('lin', dlin >= -0.005 ? 'ok' : dlin >= -0.015 ? 'warn' : 'alert', 'Linear vs curved', bars2(ev.macroF1, r.qda.macroF1, 'model', 'QDA'), (dlin >= 0 ? '+' : '−') + Math.abs(dlin).toFixed(3), `QDA ${fmt3(r.qda.macroF1)}`, dlin >= -0.005 ? 'linear is enough' : 'curves help'),
    kpi('gap', gap < 0.02 ? 'ok' : gap < 0.05 ? 'warn' : 'alert', 'Overfitting gap', bars2(r.et.macroF1, ev.macroF1, 'train', 'val'), (gap >= 0 ? '+' : '−') + Math.abs(gap).toFixed(3), `train ${fmt3(r.et.macroF1)} · val ${fmt3(ev.macroF1)}`, gap < 0.02 ? 'generalises' : (ST.S.zoom || ST.S.noise) ? 'from the drift' : 'memorises Training')].join('');
  $$('#kpis .qbtn').forEach(b => b.onclick = () => { const [t, w, f, g] = KPI_INFO[b.dataset.info]; info(t, `<p>${w}</p><p class="eqn">${f}</p><p>${g}</p>`); });
}
function info(t, html) { $('#mi-t').textContent = t; $('#mi-b').innerHTML = html; $('#mod-info').classList.add('on'); }

/* ---------------- decision map ---------------- */
let MAPX = null;
function renderMap() {
  const r = ST.fit, D = ST.D, K = D.classes.length, { x, w, h } = cv('#cv-map'), g = r.reg;
  const L = 52, R = w - 14, Tp = 12, B = h - 40, sx = v => L + (v - g.x0) / (g.x1 - g.x0) * (R - L), sy = v => B - (v - g.y0) / (g.y1 - g.y0) * (B - Tp);
  /* regions */
  const off = document.createElement('canvas'); off.width = g.W; off.height = g.H; const ox = off.getContext('2d'), im = ox.createImageData(g.W, g.H);
  const rgb = COLS.map(c => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)]);
  for (let i = 0; i < g.lab.length; i++) { const c = rgb[g.lab[i] % 12]; im.data[4 * i] = 255 - (255 - c[0]) * .2; im.data[4 * i + 1] = 255 - (255 - c[1]) * .2; im.data[4 * i + 2] = 255 - (255 - c[2]) * .2; im.data[4 * i + 3] = 255; }
  ox.putImageData(im, 0, 0); x.imageSmoothingEnabled = false; x.drawImage(off, L, Tp, R - L, B - Tp);
  /* boundaries */
  x.strokeStyle = 'rgba(24,21,26,.55)'; x.lineWidth = 1.2; x.beginPath(); const cw = (R - L) / g.W, ch = (B - Tp) / g.H;
  for (let rr = 0; rr < g.H; rr++) for (let c = 0; c < g.W; c++) { const v = g.lab[rr * g.W + c];
    if (c + 1 < g.W && g.lab[rr * g.W + c + 1] !== v) { x.moveTo(L + (c + 1) * cw, Tp + rr * ch); x.lineTo(L + (c + 1) * cw, Tp + (rr + 1) * ch); }
    if (rr + 1 < g.H && g.lab[(rr + 1) * g.W + c] !== v) { x.moveTo(L + c * cw, Tp + (rr + 1) * ch); x.lineTo(L + (c + 1) * cw, Tp + (rr + 1) * ch); } }
  x.stroke();
  /* axes */
  const xt = nice(g.x0, g.x1, 7).map(v => [String(v), sx(v)]), yt = nice(g.y0, g.y1, 6).map(v => [String(v), sy(v)]);
  axes(x, L, R, Tp, B, xt, yt, `Fisher axis LD1 (${pct(r.share[0], 0)} of the between-class variance)`, `LD2 (${pct(r.share[1], 0)})`);
  /* points */
  const n = r.yv.length, P = r.proj, sel = ST.sel.cell; MAPX = { sx, sy, L, R, Tp, B, g, pts: [] };
  for (let i = 0; i < n; i++) { const X = sx(P[2 * i]), Y = sy(P[2 * i + 1]), t = r.yv[i], p = r.pv[i], wrong = t !== p, hit = sel ? (t === sel[0] && p === sel[1]) : true;
    MAPX.pts.push([X, Y, i]); if (wrong) continue;
    x.globalAlpha = hit ? 0.8 : 0.12; x.fillStyle = COLS[t % 12]; x.beginPath(); x.arc(X, Y, 2.2, 0, 7); x.fill(); }
  for (let i = 0; i < n; i++) { const t = r.yv[i], p = r.pv[i]; if (t === p) continue; const X = sx(P[2 * i]), Y = sy(P[2 * i + 1]), hit = sel ? (t === sel[0] && p === sel[1]) : true;
    x.globalAlpha = hit ? 1 : 0.15; x.strokeStyle = '#fff'; x.lineWidth = 4; x.beginPath(); x.moveTo(X - 4, Y - 4); x.lineTo(X + 4, Y + 4); x.moveTo(X + 4, Y - 4); x.lineTo(X - 4, Y + 4); x.stroke();
    x.strokeStyle = COLS[t % 12]; x.lineWidth = 2.2; x.stroke(); }
  x.globalAlpha = 1;
  if (ST.probe) { const [px, py] = ST.probe.xy; x.strokeStyle = INK; x.lineWidth = 2; x.beginPath(); x.arc(px, py, 8, 0, 7); x.stroke(); x.fillStyle = GOLD; x.beginPath(); x.arc(px, py, 4, 0, 7); x.fill(); }
  $('#leg-map').innerHTML = D.classes.map((c, k) => `<span><i style="background:${COLS[k % 12]}"></i>${esc(c)}</span>`).join('') + '<span><b style="color:#c0392b">✕</b> misclassified</span><span><i style="background:#fff;border:1px solid #888;border-radius:2px"></i>shaded region: predicted variety</span>';
  $('#map-t').textContent = `Decision map · ${cfgName(ST.cfg)}`;
  $('#map-note').innerHTML = `Validation grains on the first two Fisher axes. The regions are the same formulation fitted on these two axes (it agrees with the true variety for ${pct(g.acc2d)} of the grains; the 16-feature model: ${pct(r.ev.acc)}). Click a grain to see its scores.`;
}
$('#cv-map').addEventListener('mousemove', e => { if (!MAPX) return; const b = e.target.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top; const q = nearest(mx, my);
  if (q != null) { const r = ST.fit, D = ST.D, t = r.yv[q], p = r.pv[q]; showTip(e, `<b>Validation grain #${q + 1}</b><br>true: ${esc(D.classes[t])}<br>predicted: ${esc(D.classes[p])}${t !== p ? ' ✕' : ''}<br>confidence ${pct(r.conf[q], 0)}`); } else showTip(e, null); });
$('#cv-map').addEventListener('mouseleave', () => showTip({}, null));
$('#cv-map').addEventListener('click', async e => { if (!MAPX) return; const b = e.target.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top, q = nearest(mx, my);
  if (q != null) { const g = await call(W1, 'grain', { i: q }); ST.probe = { xy: [MAPX.sx(ST.fit.proj[2 * q]), MAPX.sy(ST.fit.proj[2 * q + 1])] }; renderGrain(g, q); }
  else if (mx > MAPX.L && mx < MAPX.R && my > MAPX.Tp && my < MAPX.B) { const g = MAPX.g, pt = [g.x0 + (mx - MAPX.L) / (MAPX.R - MAPX.L) * (g.x1 - g.x0), g.y0 + (MAPX.B - my) / (MAPX.B - MAPX.Tp) * (g.y1 - g.y0)];
    const o = await call(W1, 'probe2d', { pt }); ST.probe = { xy: [mx, my] }; renderProbe(o.p, pt); }
  renderMap(); });
function nearest(mx, my) { let best = null, bd = 64; for (const [X, Y, i] of MAPX.pts) { const d = (X - mx) ** 2 + (Y - my) ** 2; if (d < bd) { bd = d; best = i; } } return best; }
function probBars(p, truth) { const D = ST.D, best = p.indexOf(Math.max(...p));
  return D.classes.map((c, k) => `<div class="pbar ${k === best ? 'win' : ''}"><span>${esc(c)}${k === truth ? ' ●' : ''}</span><span class="t"><i style="width:${(p[k] * 100).toFixed(1)}%;background:${COLS[k % 12]}"></i></span><span class="v">${pct(p[k], p[k] < 0.01 ? 2 : 1)}</span></div>`).join(''); }
function renderGrain(g, q) { const D = ST.D, ok = g.truth === g.pred;
  $('#grain').innerHTML = `<p style="margin:0 0 6px"><b>Validation grain #${q + 1}</b> · true <b>${esc(D.classes[g.truth])}</b> · predicted <b style="color:${ok ? '#1d6b38' : '#a3271b'}">${esc(D.classes[g.pred])}</b> ${ok ? '✓' : '✕'}</p>${probBars(g.p, g.truth)}
  <p class="note" style="margin-top:6px">${ST.cfg.family === 'ovo' ? 'One-vs-one votes turned into shares (softmax of votes + confidences).' : 'Probabilities of the 16-feature model.'} ● = true variety.</p>
  <details><summary class="note" style="cursor:pointer">Its ${g.feats.length} features (raw → standardised)</summary><table class="ftab">${g.feats.map((f, j) => `<tr><td>${esc(f)}</td><td>${(+g.raw[j]).toPrecision(5)}</td><td>${g.z[j] >= 0 ? '+' : ''}${g.z[j].toFixed(2)}</td></tr>`).join('')}</table></details>`; }
function renderProbe(p, pt) { $('#grain').innerHTML = `<p style="margin:0 0 6px"><b>Probe at LD1 = ${pt[0].toFixed(2)}, LD2 = ${pt[1].toFixed(2)}</b></p>${probBars(p, -1)}<p class="note" style="margin-top:6px">Scores of the 2-D picture model at this point: g<sub>k</sub>(x) = w<sub>k</sub><sup>T</sup>x + w<sub>k0</sub>, the largest wins. Move the probe across a boundary and the winner changes.</p>`; }

/* ---------------- briefing ---------------- */
function renderBrief() { if (!ST.fit) return;
  const r = ST.fit, ev = r.ev, D = ST.D, S = ST.S, wk = ev.per.reduce((b, p, k) => p.f1 < ev.per[b].f1 ? k : b, 0), top = r.pairs[0], dlin = ev.macroF1 - r.qda.macroF1, gap = r.et.macroF1 - ev.macroF1;
  const L = [];
  L.push(`<b>${esc(cfgName(ST.cfg))}</b> classifies <mark>${ev.correct.toLocaleString()} of ${ev.n.toLocaleString()}</mark> Validation grains correctly: macro-F1 <mark>${fmt3(ev.macroF1)}</mark>.`);
  if (!r.converged) L.push(`<mark class="bad">The optimiser did not converge</mark> in 1,000 iterations${S.scaling === 'none' ? ': with raw pixels the features span 7 orders of magnitude (Q1)' : ''}.`);
  L.push(`Weakest variety: <mark>${esc(D.classes[wk])}</mark> (F1 ${fmt3(ev.per[wk].f1)}).${top ? ` Most errors: <mark>${esc(top.pair)}</mark>, ${top.errors} grains, ${pct(top.share, 0)} of all errors.` : ''}`);
  L.push(dlin >= -0.005 ? `A curved boundary (QDA) does not do better (${fmt3(r.qda.macroF1)}): <mark class="good">a straight boundary is enough</mark>.` : `QDA reaches ${fmt3(r.qda.macroF1)}: <mark class="bad">curved boundaries would help</mark> on this data (Q4).`);
  L.push(gap < 0.02 ? `Training F1 ${fmt3(r.et.macroF1)}: the gap is small, <mark class="good">it generalises</mark>.` : (S.zoom || S.noise) ? `Training F1 ${fmt3(r.et.macroF1)}: the <mark class="bad">gap ${gap.toFixed(3)}</mark> comes from the changed Validation grains, not from memorising.` : `Training F1 ${fmt3(r.et.macroF1)}: <mark class="bad">gap ${gap.toFixed(3)}</mark>, the model memorises the Training grains.`);
  if (S.zoom) L.push(`New camera ${S.zoom > 0 ? 'closer' : 'farther'} by ${Math.abs(S.zoom * 100)}%: every size feature moves, the model still uses the old scale. <mark class="bad">Features measured on another set-up are not comparable</mark>.`);
  if (S.noise) L.push(`Measurement noise ${(S.noise * 100).toFixed(1)}% on every Validation feature.`);
  if (S.trainFrac < 1) L.push(`Trained on ${Math.round(S.trainFrac * 100)}% of the Training grains (${r.nTrain.toLocaleString()}).`);
  let move = '';
  const best = ruleSel(); if (best) { const cur = gridRows()[cfgKey(ST.cfg)], d = best.val - ev.macroF1;
    move = d > 0.0005 ? `<b>Best single move:</b> switch to <b>${esc(cfgName(best.cfg))}</b>, Validation macro-F1 ${fmt3(best.val)} (${pts(d)}). <a href="#" id="mv-go">Load it</a>` : `<b>This is the best linear model</b> on Validation for these settings, the one the project’s rule would choose.`; }
  else move = 'The scenario explorer is still running every formulation…';
  $('#brief').innerHTML = `<h2><span class="stp c3">Q3</span><span class="stp c5">Q5</span>Briefing</h2><ul>${L.map(l => `<li>${l}</li>`).join('')}</ul><div class="move">${move}</div>`;
  const a = $('#mv-go'); if (a) a.onclick = e => { e.preventDefault(); ST.cfg = Object.assign({}, best.cfg); ST.drift = -1; run(); };
}

/* ---------------- confusion matrix, F1, pairs ---------------- */
function renderCM() { const ev = ST.fit.ev, D = ST.D, K = D.classes.length, ab = c => c.length > 6 ? c.slice(0, 4) + '.' : c, mx = Math.max(...ev.cm.flat());
  let h = `<table class="cm"><tr><th></th>${D.classes.map(c => `<th title="${esc(c)}">${esc(ab(c))}</th>`).join('')}</tr>`;
  ev.cm.forEach((row, t) => { h += `<tr><th class="r">${esc(ab(D.classes[t]))}</th>` + row.map((v, p) => { const sel = ST.sel.cell && ST.sel.cell[0] === t && ST.sel.cell[1] === p;
    const bg = t === p ? `rgba(47,125,79,${0.12 + 0.6 * v / mx})` : v ? `rgba(192,57,43,${Math.min(0.75, 0.12 + v / 60)})` : '#fff';
    return `<td class="${v ? '' : 'z'} ${sel ? 'sel' : ''}" data-t="${t}" data-p="${p}" style="background:${bg};color:${t !== p && v > 30 ? '#fff' : INK}">${v}</td>`; }).join('') + '</tr>'; });
  $('#cm').innerHTML = h + '</table><div class="cmax">predicted →</div>';
  $$('#cm td').forEach(td => td.onclick = () => { const c = [+td.dataset.t, +td.dataset.p]; ST.sel.cell = ST.sel.cell && ST.sel.cell[0] === c[0] && ST.sel.cell[1] === c[1] ? null : c; renderCM(); renderMap(); }); }
function renderF1() { const ev = ST.fit.ev, et = ST.fit.et, D = ST.D;
  $('#f1bars').innerHTML = D.classes.map((c, k) => { const v = ev.per[k].f1, tv = et.per[k].f1, X = f => Math.max(0, (f - 0.6) / 0.4) * 100;
    return `<div class="br"><span>${esc(c)}</span><span class="t"><i style="left:0;width:${X(v)}%;background:${COLS[k % 12]}"></i><i style="left:calc(${X(tv)}% - 1px);width:2px;background:${INK}"></i></span><span class="v">${fmt3(v)}</span></div>`; }).join('') + `<div class="hx"><span>0.6</span><span>0.8</span><span>1.0</span></div>`; }
function renderPairs() { const pr = ST.fit.pairs.slice(0, 6), mx = pr.length ? pr[0].errors : 1;
  $('#pairs').innerHTML = pr.length ? pr.map((p, i) => `<div class="br"><span style="font-size:12.5px">${esc(p.pair)}</span><span class="t"><i style="left:0;width:${p.errors / mx * 100}%;background:${i ? '#c9a3b1' : MAR}"></i></span><span class="v">${p.errors} · ${pct(p.share, 0)}</span></div>`).join('') : '<p class="note">No errors.</p>'; }

/* ---------------- regularization path ---------------- */
function renderPath() { if (!ST.fit) return; const fam = ST.cfg.family, rows = gridRows(), { x, w, h } = cv('#cv-path');
  const isC = ['softmax', 'ovr', 'ovo'].includes(fam), isS = fam === 'lda', grid = isC ? CGRID : isS ? SGRID : null;
  if (!grid) { T(x, 'No penalty to tune for this model.', w / 2, h / 2, { a: 'center', px: 13 }); $('#path-note').textContent = ''; return; }
  const pts2 = grid.map(v => rows[cfgKey(isC ? { family: fam, C: v } : { family: 'lda', s: v })]).filter(Boolean);
  const L = 48, R = w - 12, Tp = 10, B = h - 42; const vals = pts2.flatMap(p => [p.val, p.train]).concat([ST.fit.ev.macroF1]);
  let lo = Math.min(...vals) - 0.005, hi = Math.max(...vals) + 0.005; if (!pts2.length) { lo = 0.85; hi = 0.95; }
  const xs = v => isC ? L + (Math.log10(v) + 2) / 5 * (R - L) : L + v * (R - L), ys = v => B - (v - lo) / (hi - lo) * (B - Tp);
  axes(x, L, R, Tp, B, grid.map(v => [isC ? fmtC(v) : String(v), xs(v)]), nice(lo, hi, 5).map(v => [v.toFixed(3), ys(v)]), isC ? 'C (log scale)' : 'shrinkage s', 'macro-F1');
  const line = (k, c, dash) => { x.strokeStyle = c; x.lineWidth = 2; x.setLineDash(dash || []); x.beginPath(); pts2.forEach((p, i) => { const X = xs(isC ? p.cfg.C : p.cfg.s), Y = ys(p[k]); i ? x.lineTo(X, Y) : x.moveTo(X, Y); }); x.stroke(); x.setLineDash([]);
    pts2.forEach(p => { x.fillStyle = c; x.beginPath(); x.arc(xs(isC ? p.cfg.C : p.cfg.s), ys(p[k]), 3, 0, 7); x.fill(); }); };
  line('train', '#9a9498', [5, 4]); line('val', MAR);
  const cx = xs(isC ? Math.min(1000, Math.max(0.01, ST.cfg.C)) : ST.cfg.s); x.strokeStyle = GOLD; x.lineWidth = 2; x.beginPath(); x.moveTo(cx, Tp); x.lineTo(cx, B); x.stroke();
  T(x, '● Validation', R - 4, Tp + 8, { a: 'right', px: 11, c: MAR, w: 700 }); T(x, '– – Training', R - 4, Tp + 22, { a: 'right', px: 11, c: '#7a7478' });
  const b = pts2.length ? pts2.reduce((a, p) => p.val > a.val ? p : a) : null;
  $('#path-note').innerHTML = b ? `${FAM[fam]}: best Validation at ${isC ? 'C = ' + fmtC(b.cfg.C) : 's = ' + b.cfg.s} (${fmt3(b.val)}); the gold line is the current setting. A flat curve means the penalty hardly matters (Q2).` : 'Computing the path…'; }

/* ---------------- scenario explorer ---------------- */
function renderExplorer() { if (!ST.D) return; const rows = gridRows(), cur = ST.cfg ? cfgKey(ST.cfg) : '', rule = ruleSel(), lin = Object.values(rows).filter(r => ['lda', 'softmax', 'ovr', 'ovo'].includes(r.cfg.family));
  const lo = lin.length ? Math.min(...lin.map(r => r.val)) : 0.8, hi = lin.length ? Math.max(...lin.map(r => r.val)) : 1;
  const cell = c => { const k = cfgKey(c), r = rows[k]; if (!r) return `<td style="background:#f4f2f3">…</td>`; const f = hi > lo ? (r.val - lo) / (hi - lo) : 1;
    const bg = `rgba(140,29,64,${0.08 + 0.62 * Math.max(0, f)})`; return `<td data-k="${k}" class="${k === cur ? 'base' : ''} ${rule && rule.key === k ? 'rule' : ''}" style="background:${bg};color:${f > 0.6 ? '#fff' : INK}"><b>${fmt3(r.val)}</b><small style="color:inherit;opacity:.85">${r.converged ? pct(r.acc) : 'not conv.'}</small></td>`; };
  let h = `<tr><th></th>${CGRID.map((c, i) => `<th>C = ${fmtC(c)}<br><span style="font-weight:500;color:${MUT}">s = ${SGRID[i]}</span></th>`).join('')}</tr>`;
  h += `<tr><th class="rh">LDA · shrinkage s</th>${SGRID.map(s => cell({ family: 'lda', s })).join('')}</tr>`;
  for (const f of ['softmax', 'ovr', 'ovo']) h += `<tr><th class="rh">${FAM[f]} · C</th>${CGRID.map(C => cell({ family: f, C })).join('')}</tr>`;
  h += `<tr><th class="rh">Baselines</th>${cell({ family: 'nb' })}${cell({ family: 'qda' })}${cell({ family: 'majority' })}<td colspan="3" style="cursor:default;background:none;text-align:left;font-size:11.5px;color:${MUT}">Naive Bayes · QDA (curved) · Majority</td></tr>`;
  $('#hm').innerHTML = h; $$('#hm td[data-k]').forEach(td => td.onclick = () => { const r = rows[td.dataset.k]; ST.cfg = Object.assign({}, r.cfg); ST.drift = -1; run(); window.scrollTo({ top: $('#kpis').offsetTop - 10, behavior: 'smooth' }); });
  const done = Object.keys(rows).length, tot = gridList().length;
  const fb = ['lda', 'softmax', 'ovr', 'ovo', 'nb', 'qda'].map(f => bestOf([f])).filter(Boolean);
  $('#xp-side').innerHTML = `<div class="xp-grid"><div><b>${done} / ${tot}</b><span>configurations fitted</span></div><div><b>${rule ? fmt3(rule.val) : '…'}</b><span>best linear (the rule)</span></div></div>
   <h2 style="font-size:14px">Best setting of each family</h2>${fb.map(r => `<div class="br"><span>${FAM[r.cfg.family]}</span><span class="t"><i style="left:0;width:${Math.max(0, (r.val - 0.85) / 0.1 * 100)}%;background:${r.cfg.family === (rule && rule.cfg.family) ? MAR : '#b9a0aa'}"></i></span><span class="v">${fmt3(r.val)}</span></div>`).join('')}
   <p class="note">Scale 0.85–0.95. ${rule ? `The rule picks <b>${esc(cfgName(rule.cfg))}</b>.` : ''}${rule && ST.D.project ? ' From C = 10 up, the logistic cells differ by a few grains: the plateau of Q2. scikit-learn’s grid picked one-vs-one C = 100 (0.935).' : ''}</p>`; }

/* ---------------- Test set ---------------- */
async function openTest(models, key) { if (ST.test[key]) return ST.test[key]; const out = await call(W1, 'test', { S: ST.S, models }); ST.test[key] = out; return out; }
function testModels(first) { const list = [['Your model', first]], add = (n, r) => { if (r && cfgKey(r.cfg) !== cfgKey(first)) list.push([n, r.cfg]); };
  add('Best softmax', bestOf(['softmax'])); add('Best LDA', bestOf(['lda'])); list.push(['Naive Bayes', { family: 'nb' }]); return list.filter((v, i, a) => a.findIndex(w => cfgKey(w[1]) === cfgKey(v[1])) === i); }
function testTable(o) { const D = ST.D;
  let h = `<table><tr><th>Model</th><th>Val. F1</th><th>Test F1</th><th>Test acc.</th></tr>${o.models.map((m, i) => `<tr class="${i ? '' : 'sel'}"><td>${esc(m.role)}<br><span class="note">${esc(cfgName(m.cfg))}</span></td><td>${fmt3(m.evv.macroF1)}</td><td>${fmt3(m.ev.macroF1)}</td><td>${pct(m.ev.acc)}</td></tr>`).join('')}</table>`;
  h += `<p class="note" style="margin:8px 0 2px"><b>Exact McNemar test</b> on the grains where the two models disagree (n₀₁: only the first is right).</p><table><tr><th>First vs</th><th>n₀₁ : n₁₀ (Test)</th><th>p</th></tr>${o.mcnemar.map(m => `<tr><td>${esc(m.role)}</td><td>${m.test.n01} : ${m.test.n10}</td><td>${m.test.p < 0.001 ? m.test.p.toExponential(1) : m.test.p.toFixed(3)}${m.test.p < 0.05 ? ' ✱' : ''}</td></tr>`).join('')}</table>`;
  if (D.project) h += `<p class="note" style="margin-top:6px">scikit-learn, same split (course project): selected one-vs-one C = 100, Test macro-F1 <b>${SK.sel.test.toFixed(3)}</b>, ${SK.sel.correct} of ${SK.sel.n}; McNemar ${SK.mc.map(m => `${m[0]} ${m[1]}:${m[2]}`).join(' · ')}. At weak penalties the optimiser’s stopping point can move a few grains.</p>`;
  return h; }
function renderTest() { const box = $('#test'); if (!ST.fit) return; const key = 'b' + cfgKey(ST.cfg);
  if (ST.test[key]) { const o = ST.test[key], m = o.models[0]; box.innerHTML = `<div class="lock"><span class="big">${fmt3(m.ev.macroF1)}</span><span class="note">Test macro-F1 · ${m.ev.correct.toLocaleString()} of ${o.n.toLocaleString()} · Test − Validation ${pts(m.ev.macroF1 - m.evv.macroF1)}</span></div>${testTable(o)}`; return; }
  box.innerHTML = `<div class="lock"><span class="big">🔒 Locked</span><p class="note" style="margin:0">The project reads the Test set once, after choosing the model on Validation. Opening it here scores the model on the board and the best softmax, LDA and Naive Bayes against it.</p><button type="button" class="lockbtn" id="b-test" ${ST.grid ? '' : 'disabled'}>${ST.grid ? 'Open the Test set once' : 'Waiting for the explorer…'}</button></div>`;
  const b = $('#b-test'); if (b) b.onclick = async () => { b.disabled = true; b.textContent = 'Scoring…'; await openTest(testModels(ST.cfg), key); renderTest(); $('#p-test').textContent = 'Test'; }; }
$('#p-test').onclick = () => { setView('board'); const c = $('#card-test'); c.scrollIntoView({ behavior: 'smooth', block: 'center' }); c.classList.remove('flash'); void c.offsetWidth; c.classList.add('flash'); };
$('#p-val').onclick = () => { setView('board'); window.scrollTo({ top: 0, behavior: 'smooth' }); };

/* ---------------- assumptions ---------------- */
function renderAssum() { const S = ST.S, D = ST.D, c = ST.cfg, b = baseS(), ch = (x, y) => x !== y ? ' class="ch"' : '';
  $('#assum').innerHTML = [
    `<li${ch(cfgKey(c), cfgKey(baseCfg()))}>Model: ${esc(cfgName(c))}, L2 penalty, scikit-learn objective ½‖w‖²/C + mean log-loss</li>`,
    `<li${ch(S.scaling, 'standard')}>Scaling: ${S.scaling === 'standard' ? 'StandardScaler fitted on Training only' : 'none (raw pixel units)'}</li>`,
    `<li${ch(S.features.length, b.features.length)}>Features: ${S.features.length} of ${D.features.length}</li>`,
    `<li${ch(S.trainFrac, 1)}>Training grains: ${Math.round(S.trainFrac * 100)}% (${ST.fit ? ST.fit.nTrain.toLocaleString() : '…'})</li>`,
    `<li${ch(S.zoom, 0)}>Camera of the Validation grains: ${S.zoom ? (S.zoom > 0 ? '+' : '') + Math.round(S.zoom * 100) + '% zoom' : 'the same as Training'}</li>`,
    `<li${ch(S.noise, 0)}>Measurement noise: ${(S.noise * 100).toFixed(1)}%</li>`,
    `<li>Split: ${D.project ? 'the frozen project split (stratified 70/15/15, seed 42, after removing 68 duplicates)' : 'stratified 70/15/15 after removing missing rows and duplicates'}</li>`,
    `<li>Selection rule: highest Validation macro-F1 among linear models; the Test set is read once</li>`].join('');
  $('#src-note').textContent = 'Data: Koklu & Ozkan (2020), UCI Dry Bean dataset (doi:10.24432/C50S4B). Models: plain JavaScript versions of the scikit-learn estimators used in the project, fitted in your browser.'; }

function renderBoard() { renderKPIs(); renderMap(); renderBrief(); renderCM(); renderF1(); renderPairs(); renderPath(); renderExplorer(); renderTest(); renderAssum();
  $('#grain').innerHTML = '<p class="note">Click a grain on the map (or anywhere on it for a probe) to see the seven scores.</p>';
  if (ST.view === 'cam') camClassify(); }

/* ---------------- the project step by step ---------------- */
let projBusy = false;
async function renderProj() { if (!ST.D || projBusy) return; const rows = gridRows(); projBusy = true;
  try {
    /* Q1 */
    if (!ST.scal || ST.scal.key !== ST.gridKey) { $('#q1').innerHTML = '<p class="note">Fitting LDA and softmax with and without scaling…</p>'; const o = await call(W1, 'scaling', { S: ST.S }); ST.scal = Object.assign(o, { key: ST.gridKey }); }
    const sc = ST.scal, g = (s, f) => sc.rows.find(r => r.scaling === s && r.cfg.family === f);
    $('#q1').innerHTML = `<table><tr><th>Model</th><th>Raw pixels</th><th>Standardised</th><th>Same predictions?</th></tr>
      <tr><td>LDA</td><td>${fmt3(g('none', 'lda').val)}</td><td>${fmt3(g('standard', 'lda').val)}</td><td>${sc.ldaSame ? 'yes, every grain' : 'no'}</td></tr>
      <tr><td>Softmax, C = 1</td><td>${fmt3(g('none', 'softmax').val)}${g('none', 'softmax').converged ? '' : ' <span class="badge o">not converged</span>'}</td><td>${fmt3(g('standard', 'softmax').val)}</td><td>${sc.lrSame ? 'yes' : 'no'}</td></tr></table>
      <p class="take" style="margin-top:10px">LDA does not care; logistic regression does.</p><p class="ph">A rescaling x → Dx cancels inside LDA’s discriminant Σ⁻¹μ<sub>k</sub>, so its predictions are identical. Logistic regression shares one penalty ½‖w‖² across all weights: on raw pixels, Area (≈ 50,000) and ShapeFactor2 (≈ 0.001) need weights 10⁷ apart, so the penalty treats them unfairly and the optimiser stalls.</p>`;
    { const { x, w, h } = cv('#cv-q1'), L = 120, R = w - 50, items = [['LDA · raw', g('none', 'lda').val], ['LDA · std', g('standard', 'lda').val], ['Softmax · raw', g('none', 'softmax').val], ['Softmax · std', g('standard', 'softmax').val]], lo = 0.7, bh = (h - 50) / 4;
      items.forEach(([n, v], i) => { const y = 10 + i * bh; T(x, n, L - 8, y + bh / 2, { a: 'right', px: 12, c: INK }); x.fillStyle = i % 2 ? MAR : '#b9a0aa'; x.fillRect(L, y + bh * .2, Math.max(0, (v - lo) / (1 - lo)) * (R - L), bh * .6); T(x, fmt3(v), L + Math.max(0, (v - lo) / (1 - lo)) * (R - L) + 6, y + bh / 2, { px: 12, w: 700, c: INK }); });
      [0.7, 0.8, 0.9, 1].forEach(v => T(x, v.toFixed(1), L + (v - lo) / (1 - lo) * (R - L), h - 28, { a: 'center', px: 11 })); T(x, 'Validation macro-F1', (L + R) / 2, h - 10, { a: 'center', px: 12, w: 600, c: INK }); }
    /* Q2 */
    { const { x, w, h } = cv('#cv-q2'), L = 56, R = w - 16, Tp = 14, B = h - 44, lo = 0.88, hi = 0.94, xs = c => L + (Math.log10(c) + 2) / 5 * (R - L), ys = v => B - (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (B - Tp);
      axes(x, L, R, Tp, B, CGRID.map(c => [fmtC(c), xs(c)]), nice(lo, hi, 6).map(v => [v.toFixed(2), ys(v)]), 'C (log scale)', 'Validation macro-F1');
      [['softmax', MAR], ['ovr', '#1f5fbf'], ['ovo', '#b88600']].forEach(([f, c], k) => { const p = CGRID.map(C => rows[cfgKey({ family: f, C })]).filter(Boolean); x.strokeStyle = c; x.lineWidth = 2.2; x.beginPath(); p.forEach((r, i) => { i ? x.lineTo(xs(r.cfg.C), ys(r.val)) : x.moveTo(xs(r.cfg.C), ys(r.val)); }); x.stroke(); p.forEach(r => { x.fillStyle = c; x.beginPath(); x.arc(xs(r.cfg.C), ys(r.val), 3.2, 0, 7); x.fill(); }); T(x, '● ' + FAM[f], R - 6, B - 52 + k * 15, { a: 'right', px: 12, w: 700, c }); });
      const ld = bestOf(['lda']); if (ld) { x.setLineDash([6, 4]); x.strokeStyle = '#2f7d4f'; x.lineWidth = 1.6; x.beginPath(); x.moveTo(L, ys(ld.val)); x.lineTo(R, ys(ld.val)); x.stroke(); x.setLineDash([]); T(x, `best LDA ${fmt3(ld.val)}`, L + 6, ys(ld.val) - 8, { px: 11, w: 700, c: '#2f7d4f' }); } }
    const ldaRows = SGRID.map(s => rows[cfgKey({ family: 'lda', s })]).filter(Boolean);
    $('#q2').innerHTML = `<p class="take">Below C ≈ 0.1 the penalty hurts; above C = 1 the curve is flat.</p><p class="ph">The L2 penalty pulls the weights toward zero. Strong penalties (small C) cost accuracy; past C = 1 every setting gives nearly the same Validation F1, so the plateau is wide and the choice is not fragile.</p>
      <table><tr><th>LDA shrinkage s</th>${ldaRows.map(r => `<th>${r.cfg.s}</th>`).join('')}</tr><tr><td>Val. macro-F1</td>${ldaRows.map(r => `<td>${fmt3(r.val)}</td>`).join('')}</tr></table><p class="note">Shrinkage is LDA’s regularization: Σ̂ = (1−s)Σ + s(tr Σ/d)I.</p>`;
    /* Q3 */
    const fam = ['lda', 'softmax', 'ovr', 'ovo', 'nb', 'qda', 'majority'].map(f => bestOf([f])).filter(Boolean), rule = ruleSel();
    { const { x, w, h } = cv('#cv-q3'), L = 120, R = w - 60, bh = (h - 40) / Math.max(1, fam.length), lo = 0.85;
      fam.forEach((r, i) => { const y = 6 + i * bh, v = r.val, wd = Math.max(0, (v - lo) / (0.95 - lo)) * (R - L); T(x, FAM[r.cfg.family], L - 8, y + bh / 2, { a: 'right', px: 12, c: INK, w: r === rule ? 700 : 500 });
        x.fillStyle = r === rule ? MAR : ['nb', 'qda', 'majority'].includes(r.cfg.family) ? '#c9c3c6' : '#b9a0aa'; x.fillRect(L, y + bh * .18, Math.min(R - L, wd), bh * .64); T(x, fmt3(v), L + Math.min(R - L, wd) + 6, y + bh / 2, { px: 12, w: 700, c: INK }); });
      [0.85, 0.9, 0.95].forEach(v => T(x, v.toFixed(2), L + (v - lo) / 0.1 * (R - L), h - 22, { a: 'center', px: 11 })); T(x, 'best Validation macro-F1 of each family', (L + R) / 2, h - 6, { a: 'center', px: 12, w: 600, c: INK }); }
    const best = k => bestOf([k]);
    $('#q3').innerHTML = `<p class="take">Discriminative beats generative; the multiclass wrapper matters little.</p>
      <p class="ph">LDA models each variety as a Gaussian with one shared covariance (Eq. 6), then reads the boundary off that model. Logistic regression fits the boundary directly (Eq. 7). Softmax fits one joint model, one-vs-rest ${ST.D.classes.length} binary models, one-vs-one ${ST.D.classes.length * (ST.D.classes.length - 1) / 2} pairwise models with a vote (Eq. 8).</p>
      <table><tr><th>Family</th><th>Best setting</th><th>Val. F1</th></tr>${fam.map(r => `<tr class="${r === rule ? 'sel' : ''}"><td>${FAM[r.cfg.family]}</td><td>${r.cfg.family === 'lda' ? 's = ' + r.cfg.s : r.cfg.C != null ? 'C = ' + fmtC(r.cfg.C) : '–'}</td><td>${fmt3(r.val)}</td></tr>`).join('')}</table>
      ${ST.D.project ? `<p class="note">scikit-learn (project): one-vs-one ${SK.sel.val.toFixed(3)}, softmax ${SK.softmax.val.toFixed(3)}, LDA ${SK.lda.val.toFixed(3)}, Naive Bayes ${SK.nb.val.toFixed(3)}, QDA ${SK.qda.val.toFixed(3)}.</p>` : ''}`;
    /* Q4 */
    const q = best('qda'); if (rule && q) { const d = rule.val - q.val, nV = ST.D.part.filter(p => p === 1).length;
      $('#q4').innerHTML = `<div class="xp-grid"><div><b>${fmt3(rule.val)}</b><span>best linear · ${esc(cfgName(rule.cfg))}</span></div><div><b>${fmt3(q.val)}</b><span>QDA, curved boundaries</span></div><div><b>${(d >= 0 ? '+' : '−') + Math.abs(d).toFixed(3)}</b><span>linear − curved</span></div><div><b>${best('nb') ? fmt3(best('nb').val) : '–'}</b><span>Naive Bayes baseline</span></div></div>
      <p class="take">${d >= -0.005 ? 'Yes: one more degree of freedom per class does not buy accuracy.' : 'Not quite: curved boundaries do better on this data.'}</p>
      <p class="ph">QDA gives every variety its own covariance, so its boundaries are quadratic curves. ${d >= -0.005 ? 'It does not beat the best straight boundary, so the remaining errors are not a matter of shape of the boundary: they are grains whose 16 features overlap.' : `It gains about ${Math.round(-d * nV)} grains-equivalent of macro-F1 on Validation.`} The decision map on the control board shows the boundaries in the Fisher plane.</p>`; }
    /* Q5 & Q6 need the selected model evaluated */
    if (rule) { const tk = 'p' + rule.key, o = ST.test[tk];
      const ev = await call(W1, 'eval', { cfg: rule.cfg, S: ST.S });
      const pr = ev.pairs.slice(0, 6);
      $('#q5a').innerHTML = `<p class="take">${pr[0] ? `${esc(pr[0].pair)}: ${pct(pr[0].share, 0)} of all Validation errors.` : 'No errors.'}</p>${pr.map((p, i) => `<div class="br"><span>${esc(p.pair)}</span><span class="t"><i style="left:0;width:${p.errors / pr[0].errors * 100}%;background:${i ? '#c9a3b1' : MAR}"></i></span><span class="v">${p.ab}+${p.ba} = ${p.errors}</span></div>`).join('')}
        <p class="ph">${ST.D.isBean ? 'SIRA and DERMASON have almost the same shape in a top-down silhouette; they differ mainly in size, and their size ranges overlap. No linear (or quadratic) boundary in these 16 features separates them cleanly.' : 'The pairs that share the most errors are the classes whose features overlap most.'}</p>`;
      $('#q5b').innerHTML = ST.D.classes.map((c, k) => `<div class="br"><span>${esc(c)}</span><span class="t"><i style="left:0;width:${Math.max(0, (ev.ev.per[k].f1 - 0.6) / 0.4 * 100)}%;background:${COLS[k % 12]}"></i></span><span class="v">${fmt3(ev.ev.per[k].f1)}</span></div>`).join('') + '<p class="note">F1 per variety on Validation, selected model (scale 0.6–1.0).</p>';
      const sorted = Object.values(rows).filter(r => ['lda', 'softmax', 'ovr', 'ovo'].includes(r.cfg.family)).sort((a, b) => b.val - a.val).slice(0, 8);
      $('#q6').innerHTML = `<div class="pgrid2"><div><p class="ph"><b>Rule:</b> the highest Validation macro-F1 among linear models (ties: accuracy). It picks <b>${esc(cfgName(rule.cfg))}</b>.</p><table><tr><th>Model</th><th>Val. macro-F1</th><th>Val. acc.</th><th>Train F1</th></tr>${sorted.map((r, i) => `<tr class="${i ? '' : 'sel'}"><td>${esc(cfgName(r.cfg))}</td><td>${fmt3(r.val)}</td><td>${pct(r.acc)}</td><td>${fmt3(r.train)}</td></tr>`).join('')}</table></div>
        <div id="q6t">${o ? `<p class="take">Test macro-F1 ${fmt3(o.models[0].ev.macroF1)} · ${o.models[0].ev.correct.toLocaleString()} of ${o.n.toLocaleString()} grains.</p>${testTable(o)}` : `<div class="lock"><span class="big">🔒 Test set locked</span><p class="note" style="margin:0">Read it once, with the selected model and the references.</p><button type="button" class="lockbtn" id="b-test2">Open the Test set once</button></div>`}</div></div>`;
      const b = $('#b-test2'); if (b) b.onclick = async () => { b.disabled = true; b.textContent = 'Scoring…'; const out = await openTest(testModels(rule.cfg).map((m, i) => i ? m : ['Selected', m[1]]), tk); projBusy = false; renderProj(); };
    } else $('#q6').innerHTML = '<p class="note">The explorer is still fitting every configuration…</p>';
  } finally { projBusy = false; } }

/* ---------------- virtual camera ---------------- */
const CAMV = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA'];
let CAM = null, CAMR = null;
function buildCam() { $('#cam-var').innerHTML = CAMV.map(c => `<button type="button" class="chip ${c === ST.camCls ? 'on' : ''}" data-c="${c}"><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${COLS[CAMV.indexOf(c)]}"></i>${c}</button>`).join('');
  $$('#cam-var .chip').forEach(b => b.onclick = () => { ST.camCls = b.dataset.c; buildCam(); shoot(); }); }
['#c-rot', '#c-h', '#c-seed'].forEach(id => $(id).oninput = () => { clearTimeout(CAM && CAM.t); const t = setTimeout(shoot, 60); CAM = Object.assign(CAM || {}, { t }); });
$('#c-shoot').onclick = () => { ST.camCls = CAMV[Math.floor(Math.random() * 7)]; $('#c-rot').value = (Math.random() * 3.1).toFixed(2); $('#c-seed').value = 1 + Math.floor(Math.random() * 40); buildCam(); shoot(); };
function shoot() { const cls = ST.camCls, rot = +$('#c-rot').value, hgt = +$('#c-h').value, seed = +$('#c-seed').value, k = 15 / hgt;
  $('#o-rot').textContent = Math.round(rot * 180 / Math.PI) + '°'; $('#o-h').textContent = hgt.toFixed(1) + ' cm'; $('#o-seed').textContent = seed;
  const R = CVS.run(cls, rot, seed, null, k); CAM = Object.assign(CAM || {}, { R, cls, k, hgt }); drawCam(); camTable(); camClassify(); }
function imgCanvas(W, H, fill) { const c = document.createElement('canvas'); c.width = W; c.height = H; const x = c.getContext('2d'), im = x.createImageData(W, H); fill(im.data); x.putImageData(im, 0, 0); return c; }
function pxAxes(x, ox, oy, s, W, H) { /* pixel axes around an image drawn at (ox,oy) scale s */
  const step = W > 500 ? 200 : 100; x.strokeStyle = '#9a9498'; x.lineWidth = 1; x.beginPath(); x.moveTo(ox, oy + H * s + 4); x.lineTo(ox + W * s, oy + H * s + 4); x.moveTo(ox - 4, oy); x.lineTo(ox - 4, oy + H * s); x.stroke();
  for (let v = 0; v <= W; v += step) { const X = ox + v * s; x.beginPath(); x.moveTo(X, oy + H * s + 4); x.lineTo(X, oy + H * s + 8); x.stroke(); T(x, String(v), X, oy + H * s + 16, { a: 'center', px: 10 }); }
  for (let v = 0; v <= H; v += step) { const Y = oy + v * s; x.beginPath(); x.moveTo(ox - 4, Y); x.lineTo(ox - 8, Y); x.stroke(); T(x, String(v), ox - 10, Y, { a: 'right', px: 10 }); }
  T(x, 'x (px)', ox + W * s / 2, oy + H * s + 30, { a: 'center', px: 11, w: 600, c: INK }); x.save(); x.translate(ox - 34, oy + H * s / 2); x.rotate(-Math.PI / 2); T(x, 'y (px)', 0, 0, { a: 'center', px: 11, w: 600, c: INK }); x.restore(); }
function colorbar(x, X, Y, h, stops, ticks, label) { const g = x.createLinearGradient(0, Y + h, 0, Y); stops.forEach(([o, c]) => g.addColorStop(o, c)); x.fillStyle = g; x.fillRect(X, Y, 12, h); x.strokeStyle = '#9a9498'; x.strokeRect(X, Y, 12, h);
  ticks.forEach(([f, s]) => { const yy = Y + h * (1 - f); x.beginPath(); x.moveTo(X + 12, yy); x.lineTo(X + 16, yy); x.stroke(); T(x, s, X + 19, yy, { px: 10 }); });
  x.save(); x.translate(X + 52, Y + h / 2); x.rotate(Math.PI / 2); T(x, label, 0, 0, { a: 'center', px: 11, w: 600, c: INK }); x.restore(); }
function drawCam() { const R = CAM.R, W = R.im.W, H = R.im.H;
  const place = (w, h) => { const s = Math.min((w - 130) / W, (h - 46) / H); return { s, ox: 46 + (w - 130 - W * s) / 2, oy: 6 }; };
  /* (a) */ { const { x, w, h } = cv('#cv-a'), p = place(w, h); const c = imgCanvas(W, H, d => { for (let i = 0; i < W * H; i++) { d[4 * i] = R.im.img[3 * i]; d[4 * i + 1] = R.im.img[3 * i + 1]; d[4 * i + 2] = R.im.img[3 * i + 2]; d[4 * i + 3] = 255; } });
    x.drawImage(c, p.ox, p.oy, W * p.s, H * p.s); pxAxes(x, p.ox, p.oy, p.s, W, H);
    const bx = p.ox + W * p.s + 18, bh = H * p.s; [['R', '#d33'], ['G', '#2a2'], ['B', '#33d']].forEach(([n, c2], i) => { const g = x.createLinearGradient(0, p.oy + bh, 0, p.oy); g.addColorStop(0, '#000'); g.addColorStop(1, c2); x.fillStyle = g; x.fillRect(bx + i * 9, p.oy, 8, bh); T(x, n, bx + i * 9 + 4, p.oy + bh + 10, { a: 'center', px: 10 }); });
    [[0, '0'], [0.5, '128'], [1, '255']].forEach(([f, s]) => T(x, s, bx + 30, p.oy + bh * (1 - f), { px: 10 })); x.save(); x.translate(bx + 62, p.oy + bh / 2); x.rotate(Math.PI / 2); T(x, '8-bit RGB channels', 0, 0, { a: 'center', px: 11, w: 600, c: INK }); x.restore();
    T(x, `${W} × ${H} px crop · camera at ${CAM.hgt.toFixed(1)} cm`, p.ox + W * p.s, p.oy + 10, { a: 'right', px: 10.5, c: '#fff', w: 600 }); }
  /* (b) */ { const { x, w, h } = cv('#cv-b'), p = place(w, h); const c = imgCanvas(W, H, d => { for (let i = 0; i < W * H; i++) { d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = R.g[i]; d[4 * i + 3] = 255; } });
    x.drawImage(c, p.ox, p.oy, W * p.s, H * p.s); pxAxes(x, p.ox, p.oy, p.s, W, H);
    colorbar(x, p.ox + W * p.s + 18, p.oy, H * p.s, [[0, '#000'], [1, '#fff']], [[0, '0'], [0.25, '64'], [0.5, '128'], [0.75, '192'], [1, '255']], 'gray level Y');
    const ty = 1 - R.t / 255; x.strokeStyle = GOLD; x.lineWidth = 2; x.beginPath(); x.moveTo(p.ox + W * p.s + 14, p.oy + H * p.s * ty); x.lineTo(p.ox + W * p.s + 32, p.oy + H * p.s * ty); x.stroke(); }
  /* (c) */ { const { x, w, h } = cv('#cv-c'), L = 52, Rr = w - 16, Tp = 10, B = h - 58, H2 = R.h.map(v => Math.log10(1 + v)), mx = Math.max(...H2), xs = v => L + v / 255 * (Rr - L), ys = v => B - v / mx * (B - Tp);
    axes(x, L, Rr, Tp, B, [], [0, 1, 2, 3, 4, 5].filter(v => v <= mx + .01).map(v => [v ? '10' + '⁰¹²³⁴⁵'[v] : '1', ys(v)]), '', 'pixels (log scale)');
    for (let i = 0; i < 256; i++) { x.fillStyle = i > R.t ? 'rgba(140,29,64,.85)' : '#55525A'; x.fillRect(xs(i), ys(H2[i]), (Rr - L) / 256 + .6, B - ys(H2[i])); }
    const g = x.createLinearGradient(L, 0, Rr, 0); g.addColorStop(0, '#000'); g.addColorStop(1, '#fff'); x.fillStyle = g; x.fillRect(L, B + 3, Rr - L, 10); x.strokeStyle = '#9a9498'; x.strokeRect(L, B + 3, Rr - L, 10);
    [0, 64, 128, 192, 255].forEach(v => T(x, String(v), xs(v), B + 24, { a: 'center', px: 11 })); T(x, 'gray level (0 = black, 255 = white)', (L + Rr) / 2, B + 42, { a: 'center', px: 12, w: 600, c: INK });
    x.strokeStyle = '#E3A80B'; x.lineWidth = 3; x.beginPath(); x.moveTo(xs(R.t), Tp); x.lineTo(xs(R.t), B + 13); x.stroke(); T(x, `t* = ${R.t}`, xs(R.t) + 6, Tp + 10, { px: 13, w: 700, c: '#8A6405' });
    T(x, '← tray (dark)', xs(R.t) + 6, Tp + 28, { px: 11.5, c: INK }); T(x, 'grain (bright) →', Rr - 4, Tp + 28, { a: 'right', px: 11.5, w: 700, c: MAR }); }
  /* (d) */ { const { x, w, h } = cv('#cv-d'), p = place(w, h), gm = R.geo; const c = imgCanvas(W, H, d => { for (let i = 0; i < W * H; i++) { const v = R.m[i] ? 255 : 20; d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = v; d[4 * i + 3] = 255; } });
    x.drawImage(c, p.ox, p.oy, W * p.s, H * p.s); pxAxes(x, p.ox, p.oy, p.s, W, H); const X = u => p.ox + u * p.s, Y = v => p.oy + v * p.s;
    x.setLineDash([5, 4]); x.strokeStyle = '#7DA7E8'; x.lineWidth = 1.5; x.strokeRect(X(gm.bbox[0]), Y(gm.bbox[1]), (gm.bbox[2] - gm.bbox[0] + 1) * p.s, (gm.bbox[3] - gm.bbox[1] + 1) * p.s); x.setLineDash([]);
    x.beginPath(); gm.Hl.forEach((q, i) => i ? x.lineTo(X(q[0]), Y(q[1])) : x.moveTo(X(q[0]), Y(q[1]))); x.closePath(); x.strokeStyle = '#E3A80B'; x.lineWidth = 2.2; x.stroke();
    const ux = Math.cos(gm.theta), uy = Math.sin(gm.theta); x.strokeStyle = '#E0405F'; x.lineWidth = 2.6; x.beginPath(); x.moveTo(X(gm.mx + .5 - ux * gm.L / 2), Y(gm.my + .5 - uy * gm.L / 2)); x.lineTo(X(gm.mx + .5 + ux * gm.L / 2), Y(gm.my + .5 + uy * gm.L / 2));
    x.moveTo(X(gm.mx + .5 + uy * gm.l / 2), Y(gm.my + .5 - ux * gm.l / 2)); x.lineTo(X(gm.mx + .5 - uy * gm.l / 2), Y(gm.my + .5 + ux * gm.l / 2)); x.stroke();
    const bx = p.ox + W * p.s + 18, bh = H * p.s; x.fillStyle = '#fff'; x.fillRect(bx, p.oy, 12, bh / 2); x.fillStyle = '#141414'; x.fillRect(bx, p.oy + bh / 2, 12, bh / 2); x.strokeStyle = '#9a9498'; x.strokeRect(bx, p.oy, 12, bh);
    T(x, '1 grain', bx + 18, p.oy + bh / 4, { px: 10 }); T(x, '0 tray', bx + 18, p.oy + bh * .75, { px: 10 }); x.save(); x.translate(bx + 62, p.oy + bh / 2); x.rotate(Math.PI / 2); T(x, 'mask value', 0, 0, { a: 'center', px: 11, w: 600, c: INK }); x.restore();
    T(x, `L = ${R.f.MajorAxisLength.toFixed(0)} px · l = ${R.f.MinorAxisLength.toFixed(0)} px`, p.ox + 6, p.oy + 12, { px: 12, w: 700, c: '#ffb3c1' });
    T(x, 'gold: convex hull · blue: bounding box · red: axes', p.ox + W * p.s, p.oy + H * p.s - 10, { a: 'right', px: 10.5, c: '#ddd' }); } }
function camTable() { const R = CAM.R, k = CAMV.indexOf(CAM.cls), D = ST.D, j = f => D.features.indexOf(f);
  const FM = { Area: 'pixel count', Perimeter: 'boundary length', MajorAxisLength: 'Eq. 2 (moments)', MinorAxisLength: 'Eq. 2 (moments)', ConvexArea: 'pixels in hull', EquivDiameter: '√(4A/π)', AspectRation: 'L / l', Eccentricity: '√(1 − (l/L)²)', Extent: 'A / A_box', Solidity: 'A / C', roundness: '4πA / P²', Compactness: 'Ed / L', ShapeFactor1: 'L / A', ShapeFactor2: 'A / L³', ShapeFactor3: '4A / (πL²)', ShapeFactor4: '4A / (πLl)' };
  const f = v => Math.abs(v) >= 100 ? Math.round(v).toLocaleString() : Math.abs(v) >= 1 ? v.toFixed(3) : Math.abs(v) >= 0.01 ? v.toFixed(4) : v.toExponential(2);
  const ci = D.classes.indexOf(CAM.cls);
  $('#cam-f').innerHTML = `<tr><th>Feature</th><th>Formula</th><th>This grain</th><th>Typical ${CAM.cls}</th></tr>` + BEAN16.map(n => `<tr><td class="${DIRECT.includes(n) ? 'base' : ''}">${n}</td><td>${FM[n]}</td><td>${f(R.f[n])}</td><td>${ci >= 0 && ST.med ? f(ST.med[ci][j(n)]) : '–'}</td></tr>`).join(''); }
async function camClassify() { if (!CAM || !ST.fit) return; const o = await call(W1, 'classify', { f: CAM.R.f }), D = ST.D;
  if (!o.p) { $('#cam-p').innerHTML = '<p class="note">The model on the board uses features the camera does not measure.</p>'; return; }
  const best = o.pred, ok = D.classes[best] === CAM.cls;
  $('#cam-p').innerHTML = `<p style="margin:0 0 8px">Model: <b>${esc(cfgName(ST.cfg))}</b> (change it on the control board). The grain is a <b>${CAM.cls}</b>; the model says <b style="color:${ok ? '#1d6b38' : '#a3271b'}">${esc(D.classes[best])}</b> ${ok ? '✓' : '✕'}.</p>${probBars(o.p, D.classes.indexOf(CAM.cls))}
   <p class="note" style="margin-top:8px">${Math.abs(CAM.hgt - 15) > 0.01 ? `<b>Camera at ${CAM.hgt.toFixed(1)} cm instead of 15 cm:</b> every length is × ${CAM.k.toFixed(2)} and every area × ${(CAM.k * CAM.k).toFixed(2)} in pixels, but the model learned the 15 cm scale. A model is only valid for the set-up it was trained on.` : 'Try a camera height of 13 or 17 cm: the same grain, measured by another set-up, can change variety.'}</p>`; }

/* ---------------- views, steps, data modal, guide ---------------- */
function setView(v) { ST.view = v; $$('.vtabs button[data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === v)); ['board', 'proj', 'cam'].forEach(k => $('#view-' + k).hidden = k !== v);
  if (v === 'board' && ST.fit) { renderBoard(); } if (v === 'proj') renderProj(); if (v === 'cam') { buildCam(); if (!CAM || !CAM.R) shoot(); else { drawCam(); camClassify(); } } }
$$('.vtabs button[data-view]').forEach(b => b.onclick = () => { if (!b.disabled) setView(b.dataset.view); });
$$('.steps button').forEach(b => b.onclick = () => { setView('proj'); setTimeout(() => { const el = $('#p' + b.dataset.q); el.scrollIntoView({ behavior: 'smooth', block: 'start' }); el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash'); }, 60); });
$$('[data-close]').forEach(b => b.onclick = () => b.closest('.modal').classList.remove('on'));
$$('.modal').forEach(m => m.addEventListener('click', e => { if (e.target === m) m.classList.remove('on'); }));
let UP = null;
$('#b-data').onclick = () => $('#mod-data').classList.add('on');
$('#f-file').onchange = async e => { const f = e.target.files[0]; if (!f) return; const t = ML.parseTable(await f.text()); if (!t.header.length || t.rows.length < 30) { $('#f-msg').textContent = 'Could not read a table with at least 30 rows.'; return; }
  UP = { t, name: f.name }; const g = ML.guessTarget(t); $('#f-target').innerHTML = t.header.map((h, j) => `<option value="${j}" ${j === g ? 'selected' : ''}>${esc(h)}</option>`).join(''); $('#f-opts').hidden = false; upMsg(); };
$('#f-target').onchange = upMsg; $('#f-seed').oninput = e => { $('#o-fseed').textContent = e.target.value; };
function upMsg() { const P = ML.prepare(UP.t, +$('#f-target').value); UP.P = P; const cnt = P.classes.map((_, k) => P.y.filter(v => v === k).length), ok = P.classes.length >= 2 && P.classes.length <= 12 && Math.min(...cnt) >= 10 && P.features.length >= 2;
  $('#f-msg').innerHTML = `${UP.t.rows.length.toLocaleString()} rows read · ${P.missing} with missing values · ${P.dups} duplicates · <b>${P.X.length.toLocaleString()} used</b> · ${P.features.length} numeric features · ${P.classes.length} classes (${P.classes.map((c, k) => `${esc(c)} ${cnt[k]}`).join(', ')})${ok ? '' : '<br><b>Needs 2–12 classes with at least 10 rows each and 2 or more numeric features.</b>'}`; $('#f-go').disabled = !ok; }
$('#f-go').onclick = () => { const P = UP.P, part = ML.stratifiedSplit(P.y, P.classes.length, +$('#f-seed').value); $('#mod-data').classList.remove('on');
  setData({ name: UP.name, project: false, X: P.X, y: P.y, part, classes: P.classes, features: P.features, read: P.read, dups: P.dups, missing: P.missing }); setView('board'); };
$('#f-proj').onclick = () => { $('#mod-data').classList.remove('on'); loadProject(); setView('board'); };
const TOUR = [['#kpis', 'Six gauges', 'How good is the model on the board, measured on the 2,031 Validation grains. Every gauge has a ? that explains it.'],
  ['#w-map', 'The decision map', 'Each dot is a grain on the two Fisher axes; ✕ marks a mistake. The shaded regions are the decision boundaries. Click a grain to see its seven scores, or click empty space for a probe.'],
  ['#fam', 'Our decisions', 'Choose the formulation (Q3), the penalty (Q2), scaling (Q1) and the features. Everything refits at once, in your browser.'],
  ['#card-drift', 'What if', 'One change at a time: a new camera, noise, fewer grains, raw pixels. See which number moves.'],
  ['#card-explore', 'Scenario explorer', 'Every formulation and setting fitted on the same data. Click a cell to load it on the board.'],
  ['#card-test', 'The Test set', 'Locked until you have chosen on Validation, as in the project. Opening it scores the model once, with McNemar tests.'],
  ['#tab-cam', 'Virtual camera', 'Shoot one grain, follow it from pixels to the 16 features, and see what the model on the board says. Move the camera and watch the variety change.'],
  ['#b-data', 'Your data', 'Upload another bean dataset, or any table with numeric features and a class column, and run the same analysis.']];
let TI = 0;
function tour(i) { $$('.spot').forEach(e => e.classList.remove('spot')); if (i < 0 || i >= TOUR.length) { $('#tour').hidden = true; return; } TI = i; const [sel, h, p] = TOUR[i];
  if (['#kpis', '#w-map', '#fam', '#card-drift', '#card-explore', '#card-test'].includes(sel)) setView('board'); const el = $(sel); el.classList.add('spot'); el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  $('#t-h').textContent = h; $('#t-p').textContent = p; $('#t-n').textContent = `${i + 1} / ${TOUR.length}`; $('#t-f').textContent = i === TOUR.length - 1 ? 'Done' : 'Next'; $('#tour').hidden = false; }
$('#b-guide').onclick = () => tour(0); $('#t-f').onclick = () => tour(TI + 1); $('#t-b').onclick = () => tour(TI - 1); $('#t-x').onclick = () => tour(-1);
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { if (ST.view === 'board' && ST.fit) { renderMap(); renderPath(); } if (ST.view === 'cam' && CAM) drawCam(); if (ST.view === 'proj') renderProj(); }, 150); });
loadProject().catch(e => { $('#vsub').textContent = 'Could not load the project data (' + e.message + '). Use Load data.'; });
