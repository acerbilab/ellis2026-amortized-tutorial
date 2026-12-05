"use strict";
// Live components for the deck. An element with data-live="<name>" gets the component of that name.
// A fragment with data-step="<step>" on the same slide switches that step of the component on and off,
// so the presenter's clicker drives the component as it drives any other reveal.
const Live = (() => {
  // ------------------------------------------------------------ numerics
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function randn(rng) {
    let u = 0;
    while (u === 0) u = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  }
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));
  function interp(xs, ys, x) {
    const n = xs.length, u = ((x - xs[0]) / (xs[n - 1] - xs[0])) * (n - 1);
    const k = Math.max(0, Math.min(Math.floor(u), n - 2)), w = u - k;
    return ys[k] * (1 - w) + ys[k + 1] * w;
  }
  // Cholesky factor of a row-major SPD matrix; raises the diagonal jitter until it succeeds.
  function cholesky(A, n, jitter) {
    for (let attempt = 0; attempt < 8; attempt++, jitter *= 10) {
      const L = new Float64Array(n * n);
      let ok = true;
      for (let i = 0; i < n && ok; i++) {
        for (let j = 0; j <= i; j++) {
          let s = A[i * n + j] + (i === j ? jitter : 0);
          for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
          if (i === j) {
            if (!(s > 0)) { ok = false; break; }
            L[i * n + i] = Math.sqrt(s);
          } else L[i * n + j] = s / L[j * n + j];
        }
      }
      if (ok) return L;
    }
    return null;
  }

  // ------------------------------------------------------------ the GP prior of the example code
  // As core.py: lengthscale and output scale drawn uniformly from three values each,
  // RBF kernel, observation noise fixed at 0.05, 256 output bins on [-6, 6].
  const LENGTHS = [0.15, 0.3, 0.6];
  const SCALES = [0.5, 1, 2];
  const NOISE = 0.05;
  const BIN_EDGES = linspace(-6, 6, 257);
  const GRID = linspace(-1, 1, 121);
  // One function drawn from GP(0, scale² · RBF(ell)) at the points xs.
  function gpDraw(xs, ell, scale, rng) {
    const n = xs.length, K = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
      const d = (xs[i] - xs[j]) / ell, v = scale * scale * Math.exp(-0.5 * d * d);
      K[i * n + j] = v; K[j * n + i] = v;
    }
    const L = cholesky(K, n, 1e-6 * scale * scale), z = xs.map(() => randn(rng)), f = new Float64Array(n);
    if (L) for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k <= i; k++) s += L[i * n + k] * z[k]; f[i] = s; }
    return f;
  }
  // One dataset from the prior: iL and iS index LENGTHS and SCALES; f is the function on GRID.
  function sampleTask(rng, nPoints = 16) {
    const iL = Math.floor(rng() * LENGTHS.length), iS = Math.floor(rng() * SCALES.length);
    const ell = LENGTHS[iL], scale = SCALES[iS];
    const f = gpDraw(GRID, ell, scale, rng);
    const pts = Array.from({ length: nPoints }, () => {
      const x = -1 + 2 * rng();
      return { x, y: interp(GRID, f, x) + NOISE * randn(rng) };
    });
    rng(); // A discarded draw: the seeds in index.html were chosen with it in the random sequence.
    return { ell, scale, noise: NOISE, iL, iS, f, pts };
  }

  // ------------------------------------------------------------ drawing helpers
  function scale(d0, d1, r0, r1) {
    const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
    f.inv = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
    return f;
  }
  function svgPoint(svg, ev) {
    const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    return { x: ((ev.clientX - r.left) / r.width) * vb.width + vb.x, y: ((ev.clientY - r.top) / r.height) * vb.height + vb.y };
  }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const path = (xs, ys, sx, sy) => xs.map((x, i) => (i ? "L" : "M") + sx(x).toFixed(1) + "," + sy(ys[i]).toFixed(1)).join("");
  const bandPath = (xs, lo, hi, sx, sy) =>
    path(xs, hi, sx, sy) + xs.map((_, i) => xs.length - 1 - i).map((i) => "L" + sx(xs[i]).toFixed(1) + "," + sy(lo[i]).toFixed(1)).join("") + "Z";
  function gridLines(sx, sy, x0, x1, yt, xt, yBase) {
    let s = "";
    yt.forEach((t) => (s += `<line class="gridl" x1="${x0}" x2="${x1}" y1="${sy(t).toFixed(1)}" y2="${sy(t).toFixed(1)}"/><text class="tick" x="${x0 - 8}" y="${(sy(t) + 5).toFixed(1)}" text-anchor="end">${t < 0 ? "−" + -t : t}</text>`));
    xt.forEach((t) => (s += `<text class="tick" x="${sx(t).toFixed(1)}" y="${yBase + 22}" text-anchor="middle">${t < 0 ? "−" + -t : t}</text>`));
    return s;
  }

  // ------------------------------------------------------------ exact posterior predictive under the prior
  // The Bayesian answer for the example's prior: a mixture over the 9 (lengthscale, output scale) pairs.
  // Each component is a GP posterior, weighted by its marginal likelihood; the prior over pairs is uniform.
  const PAIRS = [];
  LENGTHS.forEach((ell) => SCALES.forEach((scale) => PAIRS.push({ ell, scale })));
  const rbf = (a, b, ell) => { const d = (a - b) / ell; return Math.exp(-0.5 * d * d); };
  function solveLower(L, n, b) {
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
    return y;
  }
  function solveUpper(L, n, y) {
    const x = new Float64Array(n);
    for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
    return x;
  }
  // For each pair: its weight and the predictive mean and sd at xs (of y if withNoise, else of f).
  function gpMixture(X, Y, xs, withNoise = true) {
    const n = X.length, comps = [], s2n = NOISE * NOISE;
    for (const { ell, scale } of PAIRS) {
      const s2 = scale * scale;
      if (n === 0) {
        comps.push({ ell, scale, lw: 0, mu: xs.map(() => 0), sd: xs.map(() => Math.sqrt(s2 + (withNoise ? s2n : 0))) });
        continue;
      }
      const K = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) K[i * n + j] = s2 * rbf(X[i], X[j], ell) + (i === j ? s2n + 1e-6 : 0);
      const L = cholesky(K, n, 1e-9);
      if (!L) continue;
      const alpha = solveUpper(L, n, solveLower(L, n, Y));
      let quad = 0, logdet = 0;
      for (let i = 0; i < n; i++) { quad += Y[i] * alpha[i]; logdet += Math.log(L[i * n + i]); }
      const mu = [], sd = [], ks = new Float64Array(n);
      for (const x of xs) {
        let m = 0;
        for (let i = 0; i < n; i++) { ks[i] = s2 * rbf(x, X[i], ell); m += ks[i] * alpha[i]; }
        const v = solveLower(L, n, ks);
        let vv = 0;
        for (let i = 0; i < n; i++) vv += v[i] * v[i];
        mu.push(m);
        sd.push(Math.sqrt(Math.max(s2 - vv, 1e-12) + (withNoise ? s2n : 0)));
      }
      comps.push({ ell, scale, lw: -0.5 * quad - logdet, mu, sd });
    }
    const mx = Math.max(...comps.map((c) => c.lw));
    let Z = 0;
    comps.forEach((c) => { c.w = Math.exp(c.lw - mx); Z += c.w; });
    comps.forEach((c) => (c.w /= Z));
    return comps;
  }
  function normCdf(z) { // Abramowitz and Stegun 26.2.17
    const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp((-z * z) / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return z > 0 ? 1 - p : p;
  }

  // ------------------------------------------------------------ components
  // The components are in part1/live/*.js. Each adds itself with Live.register before Live.mount runs.
  const COMPONENTS = {};
  function register(name, make) { COMPONENTS[name] = make; }
  // Shared numerics and drawing helpers for those files.
  const util = { mulberry32, randn, linspace, interp, cholesky, scale, svgPoint, clamp, path, bandPath, gridLines,
    LENGTHS, SCALES, NOISE, BIN_EDGES, GRID, gpDraw, sampleTask, gpMixture, normCdf };

  // ------------------------------------------------------------ wiring to reveal.js
  function mount(deck) {
    const live = new Map();
    deck.getRevealElement().querySelectorAll("[data-live]").forEach((el) => {
      const make = COMPONENTS[el.dataset.live];
      if (make) live.set(el, make(el));
      else console.warn("Unknown live component:", el.dataset.live);
    });
    // Set each step from the state of its fragment. This also covers arriving at the slide from the next one.
    function sync(slide) {
      if (!slide) return;
      slide.querySelectorAll("[data-live]").forEach((el) => {
        const c = live.get(el);
        if (!c || !c.step) return;
        slide.querySelectorAll(".fragment[data-step]").forEach((f) => c.step(f.dataset.step, f.classList.contains("visible")));
      });
    }
    const current = () => sync(deck.getCurrentSlide());
    ["ready", "slidechanged", "fragmentshown", "fragmenthidden"].forEach((ev) => deck.on(ev, current));
    current();
    // After a click on a live element, hand the keys back to the deck: a focused button would
    // otherwise take the clicker's space, and a focused slider its arrow keys.
    document.addEventListener("pointerup", (e) => {
      if (!e.target.closest("[data-live]")) return;
      setTimeout(() => {
        const a = document.activeElement;
        if (a && a !== document.body && !a.matches("textarea, input[type=text], input[type=number], [contenteditable]")) a.blur();
      }, 0);
    });
  }

  return { mount, register, util };
})();
