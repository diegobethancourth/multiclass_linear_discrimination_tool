/* Dry Bean Discrimination Lab · model engine
   Plain JavaScript versions of the scikit-learn models used in the RAS 585 project:
   StandardScaler, LinearDiscriminantAnalysis (lsqr + shrinkage), LogisticRegression (lbfgs, L2,
   multinomial), one-vs-rest and one-vs-one wrappers, GaussianNB, QDA (reg_param) and a majority baseline.
   Runs in the page, in a Web Worker and in Node (for the checks against scikit-learn). */
(function (root) {
'use strict';

/* ---------- data ---------- */
function parseTable(text) {
  text = text.replace(/^﻿/, '');
  if (/^\s*@relation/im.test(text) || /^\s*@attribute/im.test(text)) return parseArff(text);
  const lines = text.split(/\r?\n/).filter(l => l.trim().length);
  const first = lines[0];
  const delim = (first.split(';').length > first.split(',').length) ? ';' : (first.includes('\t') && !first.includes(',') ? '\t' : ',');
  const split = l => { const out = []; let cur = '', q = false;
    for (let i = 0; i < l.length; i++) { const c = l[i];
      if (c === '"') { if (q && l[i + 1] === '"') { cur += '"'; i++; } else q = !q; }
      else if (c === delim && !q) { out.push(cur); cur = ''; } else cur += c; }
    out.push(cur); return out.map(s => s.trim()); };
  const header = split(first);
  const rows = lines.slice(1).map(split).filter(r => r.length === header.length);
  return { header, rows };
}
function parseArff(text) {
  const header = [], rows = []; let data = false;
  for (const raw of text.split(/\r?\n/)) { const l = raw.trim(); if (!l || l.startsWith('%')) continue;
    if (!data) { const m = l.match(/^@attribute\s+('[^']+'|"[^"]+"|\S+)/i); if (m) header.push(m[1].replace(/^['"]|['"]$/g, ''));
      if (/^@data/i.test(l)) data = true; }
    else rows.push(l.split(',').map(s => s.trim().replace(/^['"]|['"]$/g, ''))); }
  return { header, rows: rows.filter(r => r.length === header.length) };
}
function guessTarget(t) {
  const names = t.header.map(h => h.toLowerCase());
  for (const k of ['class', 'label', 'target', 'variety', 'species', 'y']) { const i = names.indexOf(k); if (i >= 0) return i; }
  for (let j = t.header.length - 1; j >= 0; j--) if (t.rows.slice(0, 200).some(r => r[j] !== '' && isNaN(+r[j]))) return j;
  return t.header.length - 1;
}
/* rows -> numeric X, labels y; drops rows with missing values and exact duplicates (before any split) */
function prepare(t, target) {
  const feats = t.header.map((h, j) => j).filter(j => j !== target && t.rows.slice(0, 500).every(r => r[j] === '' || !isNaN(+r[j])));
  let missing = 0; const seen = new Set(); let dups = 0; const X = [], lab = [];
  for (const r of t.rows) {
    const x = feats.map(j => r[j] === '' ? NaN : +r[j]);
    if (x.some(v => !isFinite(v)) || r[target] === '' || r[target] == null) { missing++; continue; }
    const key = x.join(',') + '|' + r[target]; if (seen.has(key)) { dups++; continue; } seen.add(key);
    X.push(x); lab.push(r[target]); }
  const classes = [...new Set(lab)].sort();
  const y = lab.map(c => classes.indexOf(c));
  return { X, y, classes, features: feats.map(j => t.header[j]), read: t.rows.length, missing, dups };
}
function rng(seed) { let s = (seed >>> 0) || 1; return () => { s ^= s << 13; s >>>= 0; s ^= s >> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
/* stratified 70/15/15: inside each class, shuffle and cut */
function stratifiedSplit(y, K, seed = 42, fr = [0.7, 0.15]) {
  const R = rng(seed), part = new Array(y.length);
  for (let k = 0; k < K; k++) {
    const idx = []; y.forEach((v, i) => { if (v === k) idx.push(i); });
    for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(R() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const nTr = Math.round(idx.length * fr[0]), nVa = Math.round(idx.length * fr[1]);
    idx.forEach((i, r) => { part[i] = r < nTr ? 0 : r < nTr + nVa ? 1 : 2; });
  }
  return part;
}

/* ---------- linear algebra (small, dense) ---------- */
function cholesky(A) { const n = A.length, L = A.map(() => new Float64Array(n));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    if (i === j) { if (s <= 0) s = 1e-12; L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j]; }
  return L; }
function cholSolve(L, b) { const n = L.length, z = new Float64Array(n), x = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * z[k]; z[i] = s / L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let s = z[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
  return x; }
function jacobiEig(S) { /* symmetric eigen-decomposition: values desc, vectors as columns */
  const n = S.length, A = S.map(r => Float64Array.from(r)), V = A.map((_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 100; sweep++) { let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) { if (Math.abs(A[p][q]) < 1e-300) continue;
      const th = (A[q][q] - A[p][p]) / (2 * A[p][q]), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
      for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; } } }
  const ord = [...Array(n).keys()].sort((a, b) => A[b][b] - A[a][a]);
  return { values: ord.map(i => A[i][i]), vectors: ord.map(i => V.map(r => r[i])) }; }

/* ---------- scaling ---------- */
function fitScaler(X) { const d = X[0].length, n = X.length, mu = new Float64Array(d), sd = new Float64Array(d);
  for (const x of X) for (let j = 0; j < d; j++) mu[j] += x[j]; for (let j = 0; j < d; j++) mu[j] /= n;
  for (const x of X) for (let j = 0; j < d; j++) sd[j] += (x[j] - mu[j]) ** 2; for (let j = 0; j < d; j++) { sd[j] = Math.sqrt(sd[j] / n); if (!(sd[j] > 0)) sd[j] = 1; }
  return { mu, sd, transform: X2 => X2.map(x => x.map((v, j) => (v - mu[j]) / sd[j])) }; }
const identityScaler = d => ({ mu: new Float64Array(d), sd: new Float64Array(d).fill(1), transform: X => X.map(x => x.slice()) });

/* ---------- L-BFGS (minimise f with gradient) ---------- */
function lbfgs(fg, x0, { maxIter = 1000, m = 10, gtol = 1e-4 } = {}) {
  let x = Float64Array.from(x0), [f, g] = fg(x); const S = [], Y = [], n = x.length; let it = 0, conv = false;
  const dot = (a, b) => { let s = 0; for (let i = 0; i < n; i++) s += a[i] * b[i]; return s; };
  for (; it < maxIter; it++) {
    let gmax = 0; for (let i = 0; i < n; i++) gmax = Math.max(gmax, Math.abs(g[i])); if (gmax <= gtol) { conv = true; break; }
    const q = Float64Array.from(g), al = [];
    for (let i = S.length - 1; i >= 0; i--) { const r = 1 / dot(Y[i], S[i]), a = r * dot(S[i], q); al[i] = a; for (let j = 0; j < n; j++) q[j] -= a * Y[i][j]; }
    let gam = S.length ? dot(S[S.length - 1], Y[Y.length - 1]) / dot(Y[Y.length - 1], Y[Y.length - 1]) : 1 / Math.max(1, Math.sqrt(dot(g, g)));
    for (let j = 0; j < n; j++) q[j] *= gam;
    for (let i = 0; i < S.length; i++) { const r = 1 / dot(Y[i], S[i]), b = r * dot(Y[i], q); for (let j = 0; j < n; j++) q[j] += S[i][j] * (al[i] - b); }
    const d = q.map(v => -v); let gd = dot(g, d); if (gd >= 0) { S.length = 0; Y.length = 0; for (let j = 0; j < n; j++) d[j] = -g[j]; gd = -dot(g, g); }
    let t = 1, xn, fn, gn, ok = false;
    for (let ls = 0; ls < 40; ls++) { xn = x.map((v, j) => v + t * d[j]); [fn, gn] = fg(xn);
      if (fn <= f + 1e-4 * t * gd) { ok = true; break; } t *= 0.5; }
    if (!ok) break;
    const s = xn.map((v, j) => v - x[j]), yv = gn.map((v, j) => v - g[j]);
    if (dot(s, yv) > 1e-10) { S.push(s); Y.push(yv); if (S.length > m) { S.shift(); Y.shift(); } }
    const rel = Math.abs(f - fn) / Math.max(Math.abs(f), Math.abs(fn), 1); x = xn; f = fn; g = gn;
    if (rel < 2.2e-9) { conv = true; break; }
  }
  return { x, f, iters: it, converged: conv };
}

/* ---------- logistic regression ---------- */
/* multinomial (softmax): minimise 0.5||W||^2 + C * sum_i CE_i ; intercepts not penalised (scikit-learn lbfgs) */
function fitSoftmax(X, y, K, C, opt = {}) {
  const n = X.length, d = X[0].length, P = (d + 1) * K;
  const Xf = new Float64Array(n * d); X.forEach((x, i) => x.forEach((v, j) => { Xf[i * d + j] = v; }));
  const fg = w => { const g = new Float64Array(P); let f = 0; const s = new Float64Array(K);
    for (let i = 0; i < n; i++) { let mx = -Infinity;
      for (let k = 0; k < K; k++) { let v = w[k * (d + 1) + d]; for (let j = 0; j < d; j++) v += w[k * (d + 1) + j] * Xf[i * d + j]; s[k] = v; if (v > mx) mx = v; }
      let z = 0; for (let k = 0; k < K; k++) { s[k] = Math.exp(s[k] - mx); z += s[k]; }
      f += -(Math.log(s[y[i]] / z));
      for (let k = 0; k < K; k++) { const r = (s[k] / z - (k === y[i] ? 1 : 0)) / n; const o = k * (d + 1);
        for (let j = 0; j < d; j++) g[o + j] += r * Xf[i * d + j]; g[o + d] += r; } }
    f /= n; const lam = 1 / (C * n); for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) { const wv = w[k * (d + 1) + j]; f += 0.5 * lam * wv * wv; g[k * (d + 1) + j] += lam * wv; }
    return [f, g]; };
  const r = lbfgs(fg, new Float64Array(P), { maxIter: opt.maxIter || 1000, gtol: opt.gtol || 1e-4 });
  const W = [], b = []; for (let k = 0; k < K; k++) { W.push(Array.from(r.x.slice(k * (d + 1), k * (d + 1) + d))); b.push(r.x[k * (d + 1) + d]); }
  return linearModel(W, b, { converged: r.converged, iters: r.iters, kind: 'softmax' });
}
/* binary logistic regression on labels t in {0,1} */
function fitBinaryLR(X, t, C, opt = {}) {
  const n = X.length, d = X[0].length;
  const fg = w => { const g = new Float64Array(d + 1); let f = 0;
    for (let i = 0; i < n; i++) { let z = w[d]; const x = X[i]; for (let j = 0; j < d; j++) z += w[j] * x[j];
      const yy = t[i] ? 1 : -1, m = yy * z; f += m > 0 ? Math.log1p(Math.exp(-m)) : -m + Math.log1p(Math.exp(m));
      const r = -yy / (1 + Math.exp(m)) / n; for (let j = 0; j < d; j++) g[j] += r * x[j]; g[d] += r; }
    f /= n; const lam = 1 / (C * n); for (let j = 0; j < d; j++) { f += 0.5 * lam * w[j] * w[j]; g[j] += lam * w[j]; } return [f, g]; };
  const r = lbfgs(fg, new Float64Array(d + 1), { maxIter: opt.maxIter || 1000, gtol: opt.gtol || 1e-4 });
  return { w: Array.from(r.x.slice(0, d)), b: r.x[d], converged: r.converged, iters: r.iters };
}
function linearModel(W, b, extra = {}) {
  return Object.assign({ W, b, linear: true,
    scores(X) { return X.map(x => W.map((w, k) => w.reduce((a, wi, j) => a + wi * x[j], b[k]))); },
    proba(X) { return this.scores(X).map(s => { const m = Math.max(...s), e = s.map(v => Math.exp(v - m)), z = e.reduce((a, c) => a + c, 0); return e.map(v => v / z); }); },
    predict(X) { return this.scores(X).map(argmax); } }, extra);
}
function fitOvR(X, y, K, C, opt) {
  const ms = []; for (let k = 0; k < K; k++) ms.push(fitBinaryLR(X, y.map(v => v === k ? 1 : 0), C, opt));
  return linearModel(ms.map(m => m.w), ms.map(m => m.b), { converged: ms.every(m => m.converged), kind: 'ovr',
    proba(X) { return this.scores(X).map(s => { const p = s.map(v => 1 / (1 + Math.exp(-v))), z = p.reduce((a, c) => a + c, 0); return p.map(v => v / z); }); } });
}
/* one-vs-one: K(K-1)/2 binary models, votes + scikit-learn's confidence tie-break */
function fitOvO(X, y, K, C, opt) {
  const pairs = [];
  for (let a = 0; a < K; a++) for (let c = a + 1; c < K; c++) {
    const Xs = [], ts = []; y.forEach((v, i) => { if (v === a || v === c) { Xs.push(X[i]); ts.push(v === c ? 1 : 0); } });
    pairs.push({ a, c, m: fitBinaryLR(Xs, ts, C, opt) }); }
  const dec = X => X.map(x => { const votes = new Float64Array(K), conf = new Float64Array(K);
    for (const p of pairs) { let z = p.m.b; for (let j = 0; j < x.length; j++) z += p.m.w[j] * x[j];
      if (z > 0) votes[p.c]++; else votes[p.a]++; conf[p.a] -= z; conf[p.c] += z; }
    return Array.from(votes, (v, k) => v + conf[k] / (3 * (Math.abs(conf[k]) + 1))); });
  return { pairs, linear: true, kind: 'ovo', converged: pairs.every(p => p.m.converged), scores: dec,
    proba(X) { return dec(X).map(s => { const m = Math.max(...s), e = s.map(v => Math.exp(2 * (v - m))), z = e.reduce((a, c) => a + c, 0); return e.map(v => v / z); }); },
    predict(X) { return dec(X).map(argmax); } };
}

/* ---------- discriminant analysis ---------- */
function classStats(X, y, K) { const d = X[0].length, n = X.length, cnt = new Array(K).fill(0), mu = Array.from({ length: K }, () => new Float64Array(d));
  X.forEach((x, i) => { cnt[y[i]]++; for (let j = 0; j < d; j++) mu[y[i]][j] += x[j]; });
  mu.forEach((m, k) => { for (let j = 0; j < d; j++) m[j] /= cnt[k]; });
  return { cnt, mu, pri: cnt.map(c => c / n), d, n }; }
/* LDA, lsqr solver with shrinkage s in [0,1]: each class covariance shrunk toward (trace/d)·I, weighted by the priors (scikit-learn 1.9) */
function fitLDA(X, y, K, s = 0) {
  const { cnt, mu, pri, d } = classStats(X, y, K); const Sig = Array.from({ length: d }, () => new Float64Array(d));
  for (let k = 0; k < K; k++) {
    const rows = X.filter((_, i) => y[i] === k), nk = rows.length;
    const S = Array.from({ length: d }, () => new Float64Array(d));
    for (const x of rows) { const z = x.map((v, j) => v - mu[k][j]); for (let a = 0; a < d; a++) for (let b = 0; b <= a; b++) S[a][b] += z[a] * z[b]; }
    let tr = 0; for (let a = 0; a < d; a++) { for (let b = 0; b <= a; b++) { S[a][b] /= nk; S[b][a] = S[a][b]; } tr += S[a][a]; }
    const m = tr / d; for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) Sig[a][b] += pri[k] * ((1 - s) * S[a][b] + (a === b ? s * m : 0)); }
  const L = cholesky(Sig); const W = [], b = [];
  for (let k = 0; k < K; k++) { const w = cholSolve(L, mu[k]); W.push(Array.from(w)); b.push(-0.5 * w.reduce((a, v, j) => a + v * mu[k][j], 0) + Math.log(pri[k])); }
  return linearModel(W, b, { kind: 'lda', converged: true, Sig, mu, pri });
}
/* Fisher discriminant directions (for the 2-D view): eigenvectors of Sw^-1 Sb */
function fisher(X, y, K) {
  const { mu, cnt, d, n } = classStats(X, y, K), gm = new Float64Array(d); X.forEach(x => x.forEach((v, j) => { gm[j] += v / n; }));
  const Sw = Array.from({ length: d }, () => new Float64Array(d)), Sb = Array.from({ length: d }, () => new Float64Array(d));
  X.forEach((x, i) => { const m = mu[y[i]]; for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) Sw[a][b] += (x[a] - m[a]) * (x[b] - m[b]) / n; });
  for (let k = 0; k < K; k++) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) Sb[a][b] += cnt[k] / n * (mu[k][a] - gm[a]) * (mu[k][b] - gm[b]);
  for (let a = 0; a < d; a++) Sw[a][a] += 1e-9;
  const L = cholesky(Sw), n_ = d, Li = Array.from({ length: n_ }, (_, i) => { const e = new Float64Array(n_); e[i] = 1; const z = new Float64Array(n_);
    for (let r = 0; r < n_; r++) { let s = e[r]; for (let k = 0; k < r; k++) s -= L[r][k] * z[k]; z[r] = s / L[r][r]; } return z; }); /* columns of L^-1 */
  const LiM = Array.from({ length: n_ }, (_, r) => Li.map(col => col[r]));         /* L^-1 */
  const M = LiM.map(r => Array.from({ length: n_ }, (_, c) => { let s = 0; for (let a = 0; a < n_; a++) for (let b = 0; b < n_; b++) s += r[a] * Sb[a][b] * LiM[c][b]; return s; }));
  const e = jacobiEig(M), tot = e.values.reduce((a, v) => a + Math.max(v, 0), 0);
  const dirs = e.vectors.slice(0, 2).map(v => { const w = new Float64Array(n_); for (let i = n_ - 1; i >= 0; i--) { let s = v[i]; for (let k = i + 1; k < n_; k++) s -= L[k][i] * w[k]; w[i] = s / L[i][i]; } return Array.from(w); });
  const proj = Xs => Xs.map(x => dirs.map(w => w.reduce((a, v, j) => a + v * (x[j] - gm[j]), 0)));
  return { dirs, proj, share: e.values.slice(0, 2).map(v => Math.max(v, 0) / tot) };
}
function fitGNB(X, y, K) { const { cnt, mu, pri, d } = classStats(X, y, K), va = mu.map(() => new Float64Array(d));
  X.forEach((x, i) => { for (let j = 0; j < d; j++) va[y[i]][j] += (x[j] - mu[y[i]][j]) ** 2; });
  let vmax = 0; X[0].forEach((_, j) => { let m = 0, v = 0; X.forEach(x => { m += x[j]; }); m /= X.length; X.forEach(x => { v += (x[j] - m) ** 2; }); vmax = Math.max(vmax, v / X.length); });
  va.forEach((v, k) => { for (let j = 0; j < d; j++) v[j] = v[j] / cnt[k] + 1e-9 * vmax; });
  const ll = X => X.map(x => mu.map((m, k) => { let s = Math.log(pri[k]); for (let j = 0; j < d; j++) s -= 0.5 * Math.log(2 * Math.PI * va[k][j]) + (x[j] - m[j]) ** 2 / (2 * va[k][j]); return s; }));
  return { kind: 'nb', linear: false, converged: true, scores: ll, predict(X) { return ll(X).map(argmax); }, proba(X) { return ll(X).map(softmaxRow); } }; }
function fitQDA(X, y, K, reg = 0.1) { const { cnt, mu, pri, d } = classStats(X, y, K); const comp = [];
  for (let k = 0; k < K; k++) { const S = Array.from({ length: d }, () => new Float64Array(d));
    X.forEach((x, i) => { if (y[i] !== k) return; for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a][b] += (x[a] - mu[k][a]) * (x[b] - mu[k][b]); });
    for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) S[a][b] = (1 - reg) * S[a][b] / (cnt[k] - 1) + (a === b ? reg : 0);
    const L = cholesky(S); let ld = 0; for (let a = 0; a < d; a++) ld += 2 * Math.log(L[a][a]); comp.push({ L, ld }); }
  const sc = X => X.map(x => comp.map((c, k) => { const z = cholSolve(c.L, x.map((v, j) => v - mu[k][j])); const q = z.reduce((a, v, j) => a + v * (x[j] - mu[k][j]), 0); return -0.5 * (c.ld + q) + Math.log(pri[k]); }));
  return { kind: 'qda', linear: false, converged: true, scores: sc, predict(X) { return sc(X).map(argmax); }, proba(X) { return sc(X).map(softmaxRow); } }; }
function fitMajority(X, y, K) { const c = new Array(K).fill(0); y.forEach(v => c[v]++); const k = argmax(c);
  return { kind: 'majority', linear: true, converged: true, predict: X => X.map(() => k), proba: X => X.map(() => c.map(v => v / y.length)), scores: X => X.map(() => c.map(v => v / y.length)) }; }

const argmax = a => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
const softmaxRow = s => { const m = Math.max(...s), e = s.map(v => Math.exp(v - m)), z = e.reduce((a, c) => a + c, 0); return e.map(v => v / z); };

/* ---------- one call: fit a configuration ---------- */
const FAMILIES = {
  lda: { name: 'LDA', long: 'Linear discriminant analysis (generative, Eq. 6)', param: 's', linear: true },
  softmax: { name: 'Softmax', long: 'Multinomial logistic regression (discriminative, Eq. 7)', param: 'C', linear: true },
  ovr: { name: 'One-vs-rest', long: 'K binary logistic models, highest score wins', param: 'C', linear: true },
  ovo: { name: 'One-vs-one', long: 'K(K−1)/2 pairwise logistic models, majority vote (Eq. 8)', param: 'C', linear: true },
  nb: { name: 'Naive Bayes', long: 'Gaussian naive Bayes (baseline)', param: null, linear: false },
  qda: { name: 'QDA', long: 'Quadratic discriminant analysis, reg 0.1 (non-linear reference)', param: null, linear: false },
  majority: { name: 'Majority', long: 'Always the largest class (baseline)', param: null, linear: true },
};
function fit(cfg, X, y, K) {
  const o = { maxIter: cfg.maxIter || 1000 };
  switch (cfg.family) {
    case 'lda': return fitLDA(X, y, K, cfg.s || 0);
    case 'softmax': return fitSoftmax(X, y, K, cfg.C, o);
    case 'ovr': return fitOvR(X, y, K, cfg.C, o);
    case 'ovo': return fitOvO(X, y, K, cfg.C, o);
    case 'nb': return fitGNB(X, y, K);
    case 'qda': return fitQDA(X, y, K, 0.1);
    default: return fitMajority(X, y, K);
  }
}

/* ---------- metrics ---------- */
function evaluate(yt, yp, K) {
  const cm = Array.from({ length: K }, () => new Array(K).fill(0)); yt.forEach((t, i) => cm[t][yp[i]]++);
  const per = cm.map((r, k) => { const tp = r[k], fn = r.reduce((a, c) => a + c, 0) - tp, fp = cm.reduce((a, rr) => a + rr[k], 0) - tp;
    const p = tp + fp ? tp / (tp + fp) : 0, rc = tp + fn ? tp / (tp + fn) : 0; return { p, r: rc, f1: p + rc ? 2 * p * rc / (p + rc) : 0, n: tp + fn }; });
  const acc = yt.reduce((a, t, i) => a + (t === yp[i]), 0) / yt.length;
  return { cm, per, acc, macroF1: per.reduce((a, c) => a + c.f1, 0) / K, balAcc: per.reduce((a, c) => a + c.r, 0) / K, correct: Math.round(acc * yt.length), n: yt.length };
}
function confusedPairs(cm, names) { const K = cm.length, out = []; let tot = 0; for (let a = 0; a < K; a++) for (let b = 0; b < K; b++) if (a !== b) tot += cm[a][b];
  for (let a = 0; a < K; a++) for (let b = a + 1; b < K; b++) { const e = cm[a][b] + cm[b][a]; if (e) out.push({ a, b, pair: names[a] + ' ↔ ' + names[b], errors: e, ab: cm[a][b], ba: cm[b][a], share: e / tot }); }
  return out.sort((p, q) => q.errors - p.errors); }
function logComb(n, k) { let s = 0; for (let i = 1; i <= k; i++) s += Math.log(n - k + i) - Math.log(i); return s; }
function mcnemar(yt, pa, pb) { let n01 = 0, n10 = 0; yt.forEach((t, i) => { const a = pa[i] === t, b = pb[i] === t; if (a && !b) n01++; if (!a && b) n10++; });
  const n = n01 + n10, k = Math.min(n01, n10); let p = 0; for (let i = 0; i <= k; i++) p += Math.exp(logComb(n, i) - n * Math.LN2);
  return { n01, n10, p: n ? Math.min(1, 2 * p) : 1 }; }

const api = { parseTable, guessTarget, prepare, stratifiedSplit, rng, fitScaler, identityScaler, fit, fitLDA, fitSoftmax, fitOvR, fitOvO, fitGNB, fitQDA, fitMajority,
  fisher, evaluate, confusedPairs, mcnemar, argmax, FAMILIES, lbfgs, jacobiEig, cholesky, cholSolve };
if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ML = api;
})(typeof self !== 'undefined' ? self : this);
