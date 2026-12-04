/* Background worker: keeps the data, fits models, answers the page. */
importScripts('ml.js');
let D = null;                 // { X, y, part, classes, features, K }
const cache = new Map();      // prepared data per settings
let current = null;           // last fitted model + its prepared data

const LEN = ['Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'EquivDiameter'], AREA = ['Area', 'ConvexArea'], INV = ['ShapeFactor1', 'ShapeFactor2'];
function cameraScale(name, k) { if (AREA.includes(name)) return k * k; if (LEN.includes(name)) return k; if (INV.includes(name)) return 1 / k; return 1; }

function prep(S) {
  const key = JSON.stringify([S.features, S.scaling, S.zoom, S.noise, S.trainFrac, S.seed]);
  if (cache.has(key)) return cache.get(key);
  const fi = S.features.length ? S.features : D.features.map((_, j) => j);
  const R = ML.rng(1234 + (S.seed || 0));
  const idx = [[], [], []]; D.part.forEach((p, i) => idx[p].push(i));
  if (S.trainFrac < 1) {        /* stratified subsample of Training */
    const keep = []; for (let k = 0; k < D.K; k++) { const c = idx[0].filter(i => D.y[i] === k);
      for (let i = c.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [c[i], c[j]] = [c[j], c[i]]; }
      keep.push(...c.slice(0, Math.max(3, Math.round(c.length * S.trainFrac)))); }
    idx[0] = keep.sort((a, b) => a - b); }
  const pick = (ids, drift) => ids.map(i => fi.map(j => { let v = D.X[i][j];
    if (drift) { if (S.zoom) v *= cameraScale(D.features[j], 1 + S.zoom); if (S.noise) { const u = R(), w = R(); v *= 1 + S.noise * Math.sqrt(-2 * Math.log(u + 1e-12)) * Math.cos(2 * Math.PI * w); } }
    return v; }));
  const raw = [pick(idx[0], false), pick(idx[1], true), pick(idx[2], true)];
  const scaler = S.scaling === 'none' ? ML.identityScaler(fi.length) : ML.fitScaler(raw[0]);
  const P = { fi, idx, raw, scaler, X: raw.map(r => scaler.transform(r)), y: idx.map(ids => ids.map(i => D.y[i])) };
  const F = ML.fisher(P.X[0], P.y[0], D.K); P.fisher = F; P.proj = P.X.map(x => F.proj(x));
  cache.set(key, P); if (cache.size > 12) cache.delete(cache.keys().next().value);
  return P;
}
function cfgKey(c) { return c.family + (c.family === 'lda' ? ':' + c.s : c.C != null ? ':' + c.C : ''); }
function fitEval(cfg, S, withTrain = true) {
  const P = prep(S), t0 = performance.now(), m = ML.fit(cfg, P.X[0], P.y[0], D.K), sec = (performance.now() - t0) / 1000;
  const pv = m.predict(P.X[1]), ev = ML.evaluate(P.y[1], pv, D.K);
  const et = withTrain ? ML.evaluate(P.y[0], m.predict(P.X[0]), D.K) : null;
  return { P, m, pv, ev, et, sec };
}
/* the regions picture: the same formulation fitted on the two Fisher axes */
function regions(cfg, P, W = 260, H = 170) {
  const pts = P.proj[1].concat(P.proj[0]); let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [a, b] of P.proj[1]) { x0 = Math.min(x0, a); x1 = Math.max(x1, a); y0 = Math.min(y0, b); y1 = Math.max(y1, b); }
  const px = (x1 - x0) * 0.06, py = (y1 - y0) * 0.08; x0 -= px; x1 += px; y0 -= py; y1 += py;
  const sc2 = ML.fitScaler(P.proj[0]), m2 = ML.fit(cfg.family === 'majority' ? cfg : cfg, sc2.transform(P.proj[0]), P.y[0], D.K);
  const grid = []; for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) grid.push([x0 + (c + 0.5) / W * (x1 - x0), y1 - (r + 0.5) / H * (y1 - y0)]);
  const lab = m2.predict(sc2.transform(grid));
  const agree = ML.evaluate(P.y[1], m2.predict(sc2.transform(P.proj[1])), D.K).acc;
  return { W, H, x0, x1, y0, y1, lab: Uint8Array.from(lab), acc2d: agree, m2, sc2 };
}
let qdaRef = new Map();
function qda(S) { const P = prep(S), k = JSON.stringify([S.features, S.scaling, S.zoom, S.noise, S.trainFrac]);
  if (!qdaRef.has(k)) { const m = ML.fit({ family: 'qda' }, P.X[0], P.y[0], D.K); qdaRef.set(k, ML.evaluate(P.y[1], m.predict(P.X[1]), D.K)); } return qdaRef.get(k); }

onmessage = e => {
  const { id, op, S, cfg } = e.data; let out;
  try {
    if (op === 'data') { D = e.data.data; D.K = D.classes.length; cache.clear(); qdaRef = new Map(); out = { ok: true }; }
    else if (op === 'fit') {
      const r = fitEval(cfg, S), reg = regions(cfg, r.P), q = qda(S);
      current = { cfg, S, r, reg };
      const prV = r.m.proba(r.P.X[1]);
      out = { cfg, ev: r.ev, et: r.et, sec: r.sec, converged: r.m.converged !== false, nTrain: r.P.idx[0].length,
        pv: Int16Array.from(r.pv), yv: Int16Array.from(r.P.y[1]), conf: Float32Array.from(prV.map(p => Math.max(...p))),
        proj: Float32Array.from(r.P.proj[1].flat()), share: r.P.fisher.share,
        reg: { W: reg.W, H: reg.H, x0: reg.x0, x1: reg.x1, y0: reg.y0, y1: reg.y1, lab: reg.lab, acc2d: reg.acc2d },
        qda: q, pairs: ML.confusedPairs(r.ev.cm, D.classes),
        weights: r.m.W ? { W: r.m.W, b: r.m.b } : null };
    }
    else if (op === 'eval') { const r = fitEval(cfg, S, false); out = { ev: r.ev, pairs: ML.confusedPairs(r.ev.cm, D.classes) }; }
    else if (op === 'probe2d') { /* scores of the 2-D picture model at a point of the Fisher plane */
      const { reg } = current, z = reg.sc2.transform([e.data.pt]); out = { p: reg.m2.proba(z)[0] }; }
    else if (op === 'grain') { /* one validation grain through the 16-D model */
      const { r } = current, i = e.data.i, x = r.P.X[1][i]; const p = r.m.proba([x])[0];
      out = { p, raw: r.P.raw[1][i], z: x, feats: r.P.fi.map(j => D.features[j]), truth: r.P.y[1][i], pred: r.pv[i] }; }
    else if (op === 'classify') { /* a grain from the virtual camera, features by name */
      const { r } = current, x = r.P.fi.map(j => e.data.f[D.features[j]]);
      if (x.some(v => v == null || !isFinite(v))) out = { p: null }; else { const z = r.P.scaler.transform([x]); out = { p: r.m.proba(z)[0], pred: r.m.predict(z)[0] }; } }
    else if (op === 'grid') { /* every configuration, streamed */
      const list = e.data.list, res = [];
      for (const c of list) { const r = fitEval(c, S, true); const row = { cfg: c, key: cfgKey(c), val: r.ev.macroF1, acc: r.ev.acc, train: r.et.macroF1, sec: r.sec, converged: r.m.converged !== false };
        res.push(row); postMessage({ id, partial: row, done: res.length, total: list.length }); }
      out = { rows: res };
    }
    else if (op === 'scaling') { const rows = [];
      for (const sc of ['none', 'standard']) for (const c of [{ family: 'lda', s: 0 }, { family: 'softmax', C: 1 }]) {
        const r = fitEval(c, Object.assign({}, S, { scaling: sc }), false); rows.push({ scaling: sc, cfg: c, val: r.ev.macroF1, converged: r.m.converged !== false, pred: Array.from(r.pv) }); }
      const same = (a, b) => a.pred.every((v, i) => v === b.pred[i]);
      out = { rows: rows.map(r => ({ scaling: r.scaling, cfg: r.cfg, val: r.val, converged: r.converged })), ldaSame: same(rows[0], rows[2]), lrSame: same(rows[1], rows[3]) };
    }
    else if (op === 'test') { /* the Test set, read once: selected + references, McNemar */
      const P = prep(S), out2 = [];
      for (const [role, c] of e.data.models) { const m = ML.fit(c, P.X[0], P.y[0], D.K); const pt = m.predict(P.X[2]), pv = m.predict(P.X[1]);
        out2.push({ role, cfg: c, ev: ML.evaluate(P.y[2], pt, D.K), evv: ML.evaluate(P.y[1], pv, D.K), pt, pv }); }
      const sel = out2[0], mc = out2.slice(1).map(o => ({ role: o.role, val: ML.mcnemar(P.y[1], sel.pv, o.pv), test: ML.mcnemar(P.y[2], sel.pt, o.pt) }));
      out = { models: out2.map(o => ({ role: o.role, cfg: o.cfg, ev: o.ev, evv: o.evv })), mcnemar: mc, pairs: ML.confusedPairs(sel.ev.cm, D.classes), n: P.idx[2].length };
    }
  } catch (err) { out = { error: String(err && err.stack || err) }; }
  postMessage({ id, out });
};
