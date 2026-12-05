"use strict";
// The trained network of Part 1 in the browser: the ConditionalTransformer of core.py with the weights of
// live/network-weights.js, which scripts/export_network.py writes from a checkpoint. Load after predictive.js.
// The network registers as the predictor "network" of slides 10, 12 and 17. Without the weights file it does
// not register. The plots then draw the exact Bayesian predictive with a note saying so.
//
// Every token attends only to the context tokens, so the hidden states of the context do not depend on the
// queries. The forward pass computes them once and keeps the keys and values of every layer. Each query then
// goes through the layers attending to those keys and values. The outputs equal those of the masked pass of
// core.py, in which context and queries go through the layers together.
//
// Check against PyTorch: node part1/dev/network-check.js
const Network = (() => {
  const W = globalThis.NETWORK_WEIGHTS;
  if (!W) return { ready: false };

  // ------------------------------------------------------------ weights: float16 to Float32Array
  const HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    HALF[h] = e === 0 ? s * f * 2 ** -24 : e === 0x1f ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
  }
  const raw = atob(W.data), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const T = {};
  for (const { name, shape, offset } of W.tensors) {
    const n = shape.reduce((a, b) => a * b, 1), a = new Float32Array(n);
    for (let i = 0, k = 2 * offset; i < n; i++, k += 2) a[i] = HALF[bytes[k] | (bytes[k + 1] << 8)];
    T[name] = a;
  }

  const D = W.width, H = W.heads, DH = D / H, NB = W.bins, SCALE = 1 / Math.sqrt(DH);
  const FF = T["encoder.layers.0.linear1.weight"].length / D;
  const LAYERS = Array.from({ length: W.layers }, (_, l) => {
    const p = (k) => T[`encoder.layers.${l}.${k}`];
    return { inW: p("self_attn.in_proj_weight"), inB: p("self_attn.in_proj_bias"),
      outW: p("self_attn.out_proj.weight"), outB: p("self_attn.out_proj.bias"),
      l1W: p("linear1.weight"), l1B: p("linear1.bias"), l2W: p("linear2.weight"), l2B: p("linear2.bias"),
      n1g: p("norm1.weight"), n1b: p("norm1.bias"), n2g: p("norm2.weight"), n2b: p("norm2.bias") };
  });

  // ------------------------------------------------------------ layers on rows of a Float64Array
  // out[oo + j] = b[j] + Σ_i Wt[j, i] x[xo + i], with Wt of shape [nOut, nIn] stored row-major as in PyTorch.
  function linear(Wt, b, nOut, nIn, x, xo, out, oo) {
    for (let j = 0; j < nOut; j++) {
      let s = b[j];
      for (let i = 0, r = j * nIn; i < nIn; i++) s += Wt[r + i] * x[xo + i];
      out[oo + j] = s;
    }
  }
  function erf(x) { // Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7
    const a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return x < 0 ? -y : y;
  }
  // x[o, o + D) ← LayerNorm(x[o, o + D) + r[ro, ro + D)), with the biased variance and eps of PyTorch.
  function addNorm(x, o, r, ro, g, b) {
    let m = 0, v = 0;
    for (let i = 0; i < D; i++) { x[o + i] += r[ro + i]; m += x[o + i]; }
    m /= D;
    for (let i = 0; i < D; i++) { const d = x[o + i] - m; v += d * d; }
    const k = 1 / Math.sqrt(v / D + 1e-5);
    for (let i = 0; i < D; i++) x[o + i] = (x[o + i] - m) * k * g[i] + b[i];
  }

  const tok = new Float64Array(3), e1 = new Float64Array(D), att = new Float64Array(D), tmp = new Float64Array(D);
  const f1 = new Float64Array(FF), q = new Float64Array(D);
  // The MLP embedding of one token into the row at x[o].
  function embed(t0, t1, t2, x, o) {
    tok[0] = t0; tok[1] = t1; tok[2] = t2;
    linear(T["embed.0.weight"], T["embed.0.bias"], D, 3, tok, 0, e1, 0);
    for (let i = 0; i < D; i++) e1[i] = 0.5 * e1[i] * (1 + erf(e1[i] / Math.SQRT2)); // exact GELU
    linear(T["embed.2.weight"], T["embed.2.bias"], D, D, e1, 0, x, o);
  }
  // Attention of the query vector qv[qo, qo + D) to the n context tokens, whose keys and values sit in kv
  // (rows of 3D: query, key, value). Writes the heads, concatenated, into att.
  const sc = new Float64Array(64);
  function attend(qv, qo, kv, n) {
    const s = sc.length >= n ? sc : new Float64Array(n);
    for (let h = 0; h < H; h++) {
      const ho = h * DH;
      let mx = -Infinity;
      for (let j = 0; j < n; j++) {
        let d = 0;
        for (let c = 0, ko = j * 3 * D + D + ho; c < DH; c++) d += qv[qo + ho + c] * kv[ko + c];
        s[j] = d * SCALE;
        if (s[j] > mx) mx = s[j];
      }
      let z = 0;
      for (let j = 0; j < n; j++) { s[j] = Math.exp(s[j] - mx); z += s[j]; }
      for (let c = 0; c < DH; c++) att[ho + c] = 0;
      for (let j = 0; j < n; j++) {
        const a = s[j] / z;
        for (let c = 0, vo = j * 3 * D + 2 * D + ho; c < DH; c++) att[ho + c] += a * kv[vo + c];
      }
    }
  }
  // Attention output, residual and norm, then the feed-forward block, residual and norm, for the row x[o].
  function finish(L, x, o) {
    linear(L.outW, L.outB, D, D, att, 0, tmp, 0);
    addNorm(x, o, tmp, 0, L.n1g, L.n1b);
    linear(L.l1W, L.l1B, FF, D, x, o, f1, 0);
    for (let i = 0; i < FF; i++) if (f1[i] < 0) f1[i] = 0; // ReLU, the default of nn.TransformerEncoderLayer
    linear(L.l2W, L.l2B, D, FF, f1, 0, tmp, 0);
    addNorm(x, o, tmp, 0, L.n2g, L.n2b);
  }

  // ------------------------------------------------------------ forward pass
  // Logits over the bins at every query x, as core.py's forward(observation_tokens(ctxX, ctxY), query_tokens(queryXs)).
  function forward(ctxX, ctxY, queryXs) {
    const n = ctxX.length;
    if (n === 0) throw new Error("At least one observation is needed.");
    const hc = new Float64Array(n * D), kvs = [];
    for (let i = 0; i < n; i++) embed(ctxX[i], ctxY[i], 1, hc, i * D);
    for (const L of LAYERS) {
      const kv = new Float64Array(n * 3 * D);
      for (let i = 0; i < n; i++) linear(L.inW, L.inB, 3 * D, D, hc, i * D, kv, i * 3 * D);
      kvs.push(kv);
      for (let i = 0; i < n; i++) { attend(kv, i * 3 * D, kv, n); finish(L, hc, i * D); }
    }
    const hq = new Float64Array(D);
    return Array.from(queryXs, (x) => {
      embed(x, 0, 0, hq, 0);
      LAYERS.forEach((L, l) => {
        linear(L.inW, L.inB, D, D, hq, 0, q, 0); // the first D rows of in_proj give the query
        attend(q, 0, kvs[l], n);
        finish(L, hq, 0);
      });
      const logits = new Float64Array(NB);
      linear(T["head.weight"], T["head.bias"], NB, D, hq, 0, logits, 0);
      return logits;
    });
  }
  function softmax(z) {
    let m = -Infinity, s = 0;
    for (let b = 0; b < z.length; b++) if (z[b] > m) m = z[b];
    const p = new Float64Array(z.length);
    for (let b = 0; b < z.length; b++) s += (p[b] = Math.exp(z[b] - m));
    for (let b = 0; b < z.length; b++) p[b] /= s;
    return p;
  }
  // The predictor of live/predictive.js: one array of bin probabilities per query.
  const predict = (ctxX, ctxY, queryXs) => forward(ctxX, ctxY, queryXs).map(softmax);
  const info = `The network has ${W.layers} layers of width ${D}.`;
  return { ready: true, forward, predict, info, meta: { source: W.source, steps: W.steps, width: D, layers: W.layers, heads: H, bins: NB } };
})();

if (Network.ready && typeof Predictive !== "undefined") Predictive.register("network", Network.predict, Network.info);
