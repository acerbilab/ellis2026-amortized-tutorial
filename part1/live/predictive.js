"use strict";
// Predictive plots of Part 1: the bin probabilities at one query during training (slide 10), the
// predictive band on an editable context at test time (slide 12) and that band drawn over the exact
// Bayesian band (slide 17).
//
// Every plot calls a predictor. A predictor is a function predict(ctxX, ctxY, queryXs) that returns one
// Float64Array of 256 bin probabilities over Live.util.BIN_EDGES for each query x. It may return a
// Promise of that list instead. Predictors are registered under a name, with an optional line of text that
// the plots show as their note:
//   Predictive.register("network", predict, "The network has 4 layers of width 128.")
// live/network.js registers the trained network this way.
// The registry starts with "exact", the Bayesian posterior predictive of a noisy y under the example's
// prior. A plot names the predictor it wants in data-predictor (default "network"). While that name is
// not registered, the plot uses "exact" and shows a note saying so. A later register() call redraws
// every plot.
//
// Limits of the example network that the plots respect: forward() raises an error on an empty context,
// training used 3 to 16 context points, and the output is a noisy observation y.
const Predictive = (() => {
  const U = Live.util;
  const EDGES = U.BIN_EDGES, NB = EDGES.length - 1, BW = EDGES[1] - EDGES[0];
  const CENTERS = Float64Array.from({ length: NB }, (_, b) => (EDGES[b] + EDGES[b + 1]) / 2);
  const LIMITS = { min: 1, trainMin: 3, max: 16 };

  // ------------------------------------------------------------ helpers for any predictor
  function normalize(p) {
    let s = 0;
    for (let b = 0; b < p.length; b++) s += p[b];
    if (s > 0) for (let b = 0; b < p.length; b++) p[b] /= s;
    return p;
  }
  function softmax(logits) {
    let m = -Infinity;
    for (let b = 0; b < logits.length; b++) m = Math.max(m, logits[b]);
    const p = new Float64Array(logits.length);
    for (let b = 0; b < p.length; b++) p[b] = Math.exp(logits[b] - m);
    return normalize(p);
  }
  // The bin that holds y, as torch.bucketize(y, BIN_EDGES[1:-1]) assigns it: the two edge bins take the tails.
  function binOf(y) {
    let lo = 0, hi = NB - 1; // smallest b with y <= EDGES[b + 1], or the last bin
    while (lo < hi) { const m = (lo + hi) >> 1; if (y <= EDGES[m + 1]) hi = m; else lo = m + 1; }
    return lo;
  }
  function mean(p) {
    let m = 0;
    for (let b = 0; b < NB; b++) m += p[b] * CENTERS[b];
    return m;
  }
  // Quantile q of the bin probabilities, with the probability of each bin spread evenly over its width.
  function quantile(p, q) {
    let c = 0;
    for (let b = 0; b < NB; b++) {
      if (p[b] > 0 && c + p[b] >= q) return EDGES[b] + ((q - c) / p[b]) * BW;
      c += p[b];
    }
    return EDGES[NB];
  }
  // Mean and central interval at every query.
  function summarize(probs, qLo = 0.05, qHi = 0.95) {
    return { mean: probs.map(mean), lo: probs.map((p) => quantile(p, qLo)), hi: probs.map((p) => quantile(p, qHi)) };
  }
  // Tokens as the example code builds them: [x, y, 1] for a context point and [x, 0, 0] for a query.
  const contextTokens = (X, Y) => X.map((x, i) => [x, Y[i], 1]);
  const queryTokens = (Q) => Q.map((x) => [x, 0, 0]);

  // ------------------------------------------------------------ the exact predictor
  // Bin probabilities of the Bayesian posterior predictive of y: differences of the mixture CDF at the
  // bin edges. The first and last bins take the probability below −6 and above 6.
  function exactPredictor(ctxX, ctxY, queryXs) {
    const comps = U.gpMixture(Array.from(ctxX), Array.from(ctxY), Array.from(queryXs), true).filter((c) => c.w > 1e-9);
    return Array.from(queryXs, (_, g) => {
      // Outside [lo, hi] every component's CDF is 0 or 1 to double precision.
      let lo = Infinity, hi = -Infinity;
      for (const c of comps) { lo = Math.min(lo, c.mu[g] - 9 * c.sd[g]); hi = Math.max(hi, c.mu[g] + 9 * c.sd[g]); }
      const p = new Float64Array(NB);
      let prev = 0;
      for (let b = 0; b < NB - 1; b++) {
        const e = EDGES[b + 1];
        let c = 0;
        if (e >= hi) c = 1;
        else if (e > lo) for (const k of comps) c += k.w * U.normCdf((e - k.mu[g]) / k.sd[g]);
        p[b] = Math.max(c - prev, 0);
        prev = Math.max(prev, c);
      }
      p[NB - 1] = Math.max(1 - prev, 0);
      return normalize(p);
    });
  }

  // ------------------------------------------------------------ registry
  const registry = new Map(), listeners = new Set();
  function register(name, predict, info = "") {
    registry.set(name, { name, predict, info });
    listeners.forEach((fn) => fn(name));
  }
  const get = (name) => registry.get(name) || null;
  const onChange = (fn) => listeners.add(fn);
  // The predictor called name, or the fallback with standIn set when name is not registered.
  function resolve(name, fallback) {
    const p = get(name);
    if (p) return { ...p, standIn: false };
    const f = fallback ? get(fallback) : null;
    return f ? { ...f, standIn: true } : null;
  }
  // Runs a predictor and returns a Promise of its result for synchronous and asynchronous predictors alike.
  const call = (pred, X, Y, Q) => Promise.resolve().then(() => pred.predict(X, Y, Q));
  register("exact", exactPredictor);

  // ------------------------------------------------------------ drawing helpers
  const f1 = (v) => v.toFixed(1);
  const tickLabel = (t) => (t < 0 ? "−" + -t : String(t));
  const fmtP = (p) => (p >= 0.095 ? p.toFixed(2) : p >= 0.0095 ? p.toFixed(3) : p.toPrecision(2));
  const XT = [-1, -0.5, 0, 0.5, 1];
  // Grid lines and ticks of a plot box. The name of y sits in the tick margin between the two highest
  // ticks. The name of x sits just past the right end of its axis.
  function axes(sx, sy, box, yt, xt) {
    const { x0, x1, y0, y1 } = box;
    let s = "";
    yt.forEach((t) => {
      const y = f1(sy(t));
      s += `<line class="pr-grid${t === 0 ? " zero" : ""}" x1="${x0}" x2="${x1}" y1="${y}" y2="${y}"/>`;
      s += `<text class="pr-tick" x="${x0 - 10}" y="${f1(sy(t) + 5.5)}" text-anchor="end">${tickLabel(t)}</text>`;
    });
    s += `<line class="pr-axis" x1="${x0}" x2="${x1}" y1="${y0}" y2="${y0}"/>`;
    xt.forEach((t) => {
      const x = f1(sx(t));
      s += `<line class="pr-axis" x1="${x}" x2="${x}" y1="${y0}" y2="${y0 + 6}"/>`;
      s += `<text class="pr-tick" x="${x}" y="${y0 + 26}" text-anchor="middle">${tickLabel(t)}</text>`;
    });
    const yName = (sy(yt[yt.length - 1]) + sy(yt[yt.length - 2])) / 2 + 7;
    s += `<text class="pr-axt" x="${x1 + 12}" y="${y0 + 7}">x</text>`;
    s += `<text class="pr-axt" x="${x0 - 22}" y="${f1(yName)}" text-anchor="middle">y</text>`;
    return s;
  }
  const dot = (cls, x, y, r = 7) => `<circle class="${cls}" cx="${f1(x)}" cy="${f1(y)}" r="${r}"/>`;
  // Legend swatches drawn as small SVGs so they match the plot exactly.
  const sw = (inner) => `<svg class="pr-sw" viewBox="0 0 26 14" aria-hidden="true">${inner}</svg>`;
  const SW = {
    ctx: sw(`<circle class="ctx" cx="13" cy="7" r="5.5"/>`),
    tgt: sw(`<circle class="tgt" cx="13" cy="7" r="5"/>`),
    query: sw(`<line class="pr-query" x1="13" x2="13" y1="0" y2="14"/>`),
    band: sw(`<rect class="pr-band" x="1" y="1.5" width="24" height="11" rx="2"/><line class="pr-mean" x1="1" x2="25" y1="7" y2="7"/>`),
    ref: sw(`<rect class="pr-ref-band" x="1" y="1.5" width="24" height="11"/><line class="pr-ref-edge" x1="1" x2="25" y1="1.5" y2="1.5"/>` +
      `<line class="pr-ref-edge" x1="1" x2="25" y1="12.5" y2="12.5"/><line class="pr-ref-mean" x1="1" x2="25" y1="7" y2="7"/>`),
    truth: sw(`<line class="fn dash" x1="1" x2="25" y1="7" y2="7"/>`),
  };
  // A dataset from the prior whose function stays inside ±limit and so fits the plot.
  function drawTask(rng, nPoints, limit) {
    let t;
    for (let k = 0; k < 30; k++) {
      t = U.sampleTask(rng, nPoints);
      if (Math.max(...t.f.map(Math.abs)) < limit) break;
    }
    return t;
  }
  // Query positions: an even grid plus the x of every context point. The band then reaches its
  // narrowest width exactly at each observation.
  function queryGrid(base, xs) {
    const q = [...base, ...xs].sort((a, b) => a - b);
    return q.filter((v, i) => i === 0 || v - q[i - 1] > 1e-9);
  }
  // Sends a click to an SVG at the plot coordinates (vx, vy), through the same handler as a real click.
  function clickSvg(svg, vx, vy) {
    const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    const clientX = r.left + ((vx - vb.x) / vb.width) * r.width, clientY = r.top + ((vy - vb.y) / vb.height) * r.height;
    svg.dispatchEvent(new MouseEvent("click", { clientX, clientY, bubbles: true }));
  }

  // ------------------------------------------------------------ slide 10: the loss at one query
  // One dataset from the prior with 3 to 16 context points and one target. The predictor's 256 bin
  // probabilities at the query x⋆ are drawn as a histogram on the same y-axis as the dataset. Step
  // "target" adds the true y, its bin and the loss. Steps "fresh-1", "fresh-2", ... each draw a new
  // dataset from the seeds in data-seeds; the button draws one from a random seed.
  const Y_RANGES = [1.5, 2, 3, 4, 6];
  const Y_TICKS = { 1.5: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], 2: [-2, -1, 0, 1, 2], 3: [-3, -2, -1, 0, 1, 2, 3], 4: [-4, -2, 0, 2, 4], 6: [-6, -3, 0, 3, 6] };
  const P_AXIS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1];
  // TeX typeset by KaTeX; plain text when KaTeX is absent. Inside the SVG it sits in a foreignObject.
  const tex = (src, plain) => (window.katex ? katex.renderToString(src, { throwOnError: false }) : plain);
  const foTex = (x, y, w, h, cls, html) =>
    `<foreignObject x="${x}" y="${y}" width="${w}" height="${h}"><div xmlns="http://www.w3.org/1999/xhtml" class="pr-fo ${cls}">${html}</div></foreignObject>`;
  function training(root) {
    const seeds = (root.dataset.seeds || "1 2 3").trim().split(/\s+/).map(Number);
    const want = root.dataset.predictor || "network";
    const W = 1000, H = Number(root.dataset.height || 355);
    const X0 = 58, X1 = 548, Y1 = 40, Y0 = H - 36, B0 = 606, B1 = 826, LX = B1 + 16;
    const sx = U.scale(-1, 1, X0, X1);
    root.classList.add("pr");
    root.innerHTML = `<svg class="plot flat pr-plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="A dataset with its context points and a query x⋆. Beside it the predicted probability of each bin of y at x⋆."></svg>
      <div class="pr-bar">
        <div class="legend pr-legend">
          <span>${SW.ctx}context</span>
          <span>${SW.query}<i class="pr-lab">query ${tex("x^\\star", "x⋆")}</i></span>
          <span class="pr-tgt-l">${SW.tgt}<i class="pr-lab">target: the true ${tex("y", "y")} at ${tex("x^\\star", "x⋆")}</i></span>
        </div>
        <span class="pr-note"></span>
        <button class="btn" type="button">Draw a fresh dataset</button>
      </div>`;
    const svg = root.querySelector("svg"), note = root.querySelector(".pr-note"), tgtL = root.querySelector(".pr-tgt-l");
    let seed = seeds[0], fresh = 0, showTarget = false, ticket = 0;
    const freshOn = new Set();

    function makeTask(s) {
      const rng = U.mulberry32(s), t = drawTask(rng, 17, 5.5);
      const nCtx = 3 + Math.floor(rng() * 14);
      return { f: t.f, ctx: t.pts.slice(0, nCtx), tgt: t.pts[nCtx] };
    }
    function draw() {
      const id = ++ticket, task = makeTask(seed), pred = resolve(want, "exact");
      note.textContent = pred.standIn ? "The exact Bayesian predictive stands in for the network." : pred.info;
      tgtL.style.visibility = showTarget ? "visible" : "hidden";
      call(pred, task.ctx.map((p) => p.x), task.ctx.map((p) => p.y), [task.tgt.x])
        .then(([p]) => { if (id === ticket) render(task, p); })
        .catch((err) => console.error("pr-training:", err));
    }
    function render(task, p) {
      const xq = task.tgt.x, yq = task.tgt.y;
      const extent = Math.max(...task.ctx.map((q) => Math.abs(q.y)), Math.abs(yq), ...Array.from(task.f, Math.abs),
        Math.abs(quantile(p, 0.005)), Math.abs(quantile(p, 0.995)));
      const R = Y_RANGES.find((r) => r >= extent * 1.08) || 6;
      const sy0 = U.scale(-R, R, Y0, Y1), sy = (v) => sy0(U.clamp(v, -R, R));
      let pMax = 0;
      for (let b = 0; b < NB; b++) pMax = Math.max(pMax, p[b]);
      const pAxis = P_AXIS.find((c) => c >= pMax * 1.02) || 1, sb = U.scale(0, pAxis, B0, B1);
      const hit = binOf(yq);
      const box = { x0: X0, x1: X1, y0: Y0, y1: Y1 };

      let s = axes(sx, sy, box, Y_TICKS[R], XT);
      // The histogram shares the y-axis of the dataset.
      Y_TICKS[R].forEach((t) => (s += `<line class="pr-grid${t === 0 ? " zero" : ""}" x1="${B0}" x2="${B1}" y1="${f1(sy(t))}" y2="${f1(sy(t))}"/>`));
      s += `<line class="pr-axis" x1="${B0}" x2="${B1}" y1="${Y0}" y2="${Y0}"/>`;
      [0, pAxis].forEach((v) => {
        s += `<line class="pr-axis" x1="${f1(sb(v))}" x2="${f1(sb(v))}" y1="${Y0}" y2="${Y0 + 6}"/>`;
        s += `<text class="pr-tick" x="${f1(sb(v))}" y="${Y0 + 26}" text-anchor="middle">${v}</text>`;
      });
      s += `<text class="pr-lbl" x="${(B0 + B1) / 2}" y="${Y0 + 26}" text-anchor="middle">probability</text>`;
      s += foTex(B0, Y1 - 40, W - B0, 36, "pr-title-fo",
        tex("q_\\varphi(y \\mid x^\\star, \\text{context})", "q(y | x⋆, context)") + `<span class="pr-fo-note">over 256 bins</span>`);
      // The target's line runs from the target through its bin to the label, under the bars.
      const yl = sy(yq);
      if (showTarget) s += `<line class="pr-link" x1="${f1(sx(xq) + 9)}" x2="${LX - 6}" y1="${f1(yl)}" y2="${f1(yl)}"/>`;
      for (let b = 0; b < NB; b++) {
        if (EDGES[b + 1] <= -R || EDGES[b] >= R) continue;
        const yTop = sy(Math.min(EDGES[b + 1], R)), yBot = sy(Math.max(EDGES[b], -R)), h = yBot - yTop;
        const len = sb(p[b]) - B0;
        if (len < 0.25 || (showTarget && b === hit)) continue;
        const gap = h > 3 ? Math.min(1, h * 0.2) : 0;
        s += `<rect class="pr-bin" x="${B0}" y="${(yTop + gap / 2).toFixed(2)}" width="${Math.max(len, 0.6).toFixed(2)}" height="${Math.max(h - gap, 0.6).toFixed(2)}"/>`;
      }
      // The bin of the target, drawn at least 4 units tall so that it stays visible at every y range.
      if (showTarget) {
        const yTop = sy(EDGES[hit + 1]), yBot = sy(EDGES[hit]), hh = Math.max(yBot - yTop, 4), yc = (yTop + yBot) / 2;
        s += `<rect class="pr-bin hit" x="${B0}" y="${(yc - hh / 2).toFixed(2)}" width="${Math.max(sb(p[hit]) - B0, 2).toFixed(2)}" height="${hh.toFixed(2)}"/>`;
      }
      s += `<line class="pr-axis" x1="${B0}" x2="${B0}" y1="${Y1}" y2="${Y0}"/>`;

      // The dataset: its generating function, the query line, the context and the target.
      s += `<path class="fn dash pr-faint" d="${U.path(U.GRID, task.f, sx, sy)}"/>`;
      s += `<line class="pr-query" x1="${f1(sx(xq))}" x2="${f1(sx(xq))}" y1="${Y1}" y2="${Y0}"/>`;
      s += foTex(f1(sx(xq) - 40), Y1 - 40, 80, 36, "pr-xq-fo", tex("x^\\star", "x⋆"));
      task.ctx.forEach((q) => (s += dot("ctx", sx(q.x), sy(q.y))));
      if (showTarget) {
        s += dot("tgt", sx(xq), yl, 7.5);
        const ly = U.clamp(yl, Y1 + 22, Y0 - 26);
        s += `<text class="pr-lbl-f" x="${LX}" y="${f1(ly - 6)}"><tspan class="pr-m">q</tspan> = ${fmtP(p[hit])}</text>`;
        s += `<text class="pr-lbl-f" x="${LX}" y="${f1(ly + 19)}">−log <tspan class="pr-m">q</tspan> = ${(-Math.log(p[hit])).toFixed(2)}</text>`;
      }
      svg.innerHTML = s;
    }
    root.querySelector(".btn").addEventListener("click", () => {
      seed = (Math.random() * 4294967296) >>> 0;
      draw();
    });
    onChange(draw);
    draw();
    return {
      step(name, on) {
        if (name === "target" && on !== showTarget) { showTarget = on; draw(); return; }
        if (!name.startsWith("fresh")) return;
        if (on) freshOn.add(name); else freshOn.delete(name);
        if (freshOn.size !== fresh) { fresh = freshOn.size; seed = seeds[fresh % seeds.length]; draw(); }
      },
    };
  }

  // ------------------------------------------------------------ slides 12 and 17: editable context
  // A click on the plot adds a context point and a click on a point removes it. Every change runs one
  // prediction on a grid of queries and redraws the 90% interval and the mean of each predictor.
  //   cfg.main      the predictor drawn as the filled band
  //   cfg.fallback  used in its place while cfg.main is not registered (null: draw nothing)
  //   cfg.reference a predictor drawn as an outlined band under the main one
  //   cfg.truth     draw the function that generated the data until the first edit
  let clipCount = 0;
  const TRAINED_ON = "The network was trained on 3 to 16 context points.";
  function editable(root, cfg) {
    const W = 1000, H = Number(root.dataset.height || cfg.height), YR = 4;
    const X0 = 58, X1 = W - 34, Y1 = 10, Y0 = H - 34;
    // Points are held at the edge of the plot; curves and bands are clipped to it.
    const sx = U.scale(-1, 1, X0, X1), sy0 = U.scale(-YR, YR, Y0, Y1), sy = (v) => sy0(U.clamp(v, -YR, YR));
    const syc = (v) => sy0(U.clamp(v, -3 * YR, 3 * YR)), clipId = "pr-clip-" + ++clipCount;
    const YT = [-4, -2, 0, 2, 4], QX = U.linspace(-1, 1, 161);
    const seed0 = Number(root.dataset.seed || 5), nInit = U.clamp(Number(root.dataset.points || 5), LIMITS.min, LIMITS.max);
    root.classList.add("pr");
    root.innerHTML = `<div class="pr-bar">
        <button class="btn" type="button" data-act="reset">Reset</button>
        <button class="btn" type="button" data-act="clear">Clear</button>
        <button class="btn" type="button" data-act="new">New dataset</button>
        <div class="legend pr-legend"></div>
      </div>
      <svg class="plot pr-plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${cfg.aria}"></svg>
      <div class="pr-foot"><span class="pr-status"></span><span class="pr-note"></span></div>`;
    const svg = root.querySelector("svg"), legend = root.querySelector(".pr-legend");
    const status = root.querySelector(".pr-status"), note = root.querySelector(".pr-note");
    let pts = [], f = null, pristine = true, ticket = 0, flash = "", flashTimer = 0;

    function setTask(seed) {
      const t = drawTask(U.mulberry32(seed), nInit, YR * 0.9);
      pts = t.pts.map((p) => ({ x: p.x, y: p.y }));
      f = t.f;
      pristine = true;
    }
    function say(text) {
      flash = text;
      clearTimeout(flashTimer);
      flashTimer = setTimeout(() => { flash = ""; chrome(); }, 4000);
      chrome();
    }
    function predictors() {
      return { main: cfg.main ? resolve(cfg.main, cfg.fallback) : null, ref: cfg.reference ? get(cfg.reference) : null };
    }
    // Legend, point count, messages and the stand-in note.
    function chrome() {
      const { main, ref } = predictors();
      let lg = `<span>${SW.ctx}context</span>`;
      if (ref) lg += `<span>${SW.ref}${cfg.refLabel}</span>`;
      if (main) lg += `<span>${SW.band}${cfg.mainLabel}</span>`;
      if (cfg.truth) lg += `<span style="visibility:${pristine ? "visible" : "hidden"}">${SW.truth}function that generated the data</span>`;
      legend.innerHTML = lg;
      const n = pts.length;
      let st = n === 1 ? "1 context point" : `${n} context points`;
      if (flash) st += `<span class="pr-flash">${flash}</span>`;
      else if (main && !main.standIn && n > 0 && n < LIMITS.trainMin) st += `<span class="pr-flash">${TRAINED_ON}</span>`;
      status.innerHTML = st;
      note.textContent = cfg.noteFor(main);
    }
    function draw() {
      const id = ++ticket, { main, ref } = predictors();
      chrome();
      if (pts.length < LIMITS.min) { render(null, null, null); return; }
      const X = pts.map((p) => p.x), Y = pts.map((p) => p.y), Q = queryGrid(QX, X);
      const job = (p) => (p ? call(p, X, Y, Q).then(summarize) : Promise.resolve(null));
      Promise.all([job(main), job(ref)])
        .then(([m, r]) => { if (id === ticket) render(Q, m, r); })
        .catch((err) => { console.error(cfg.name + ":", err); say("The predictor raised an error."); });
    }
    function render(Q, m, r) {
      let s = axes(sx, sy, { x0: X0, x1: X1, y0: Y0, y1: Y1 }, YT, XT);
      s += `<clipPath id="${clipId}"><rect x="${X0}" y="${Y1}" width="${X1 - X0}" height="${Y0 - Y1}"/></clipPath><g clip-path="url(#${clipId})">`;
      if (r) {
        s += `<path class="pr-ref-band" d="${U.bandPath(Q, r.lo, r.hi, sx, syc)}"/>`;
        s += `<path class="pr-ref-edge" d="${U.path(Q, r.lo, sx, syc)}"/><path class="pr-ref-edge" d="${U.path(Q, r.hi, sx, syc)}"/>`;
        s += `<path class="pr-ref-mean" d="${U.path(Q, r.mean, sx, syc)}"/>`;
      }
      if (m) s += `<path class="pr-band" d="${U.bandPath(Q, m.lo, m.hi, sx, syc)}"/><path class="pr-mean" d="${U.path(Q, m.mean, sx, syc)}"/>`;
      if (cfg.truth && pristine) s += `<path class="fn dash" d="${U.path(U.GRID, f, sx, syc)}"/>`;
      s += "</g>";
      pts.forEach((p) => (s += dot("ctx", sx(p.x), sy(p.y))));
      if (!pts.length) {
        const cx = (X0 + X1) / 2, cy = (Y0 + Y1) / 2;
        s += `<text class="pr-msg" x="${cx}" y="${cy - 6}" text-anchor="middle">The network needs at least one context point.</text>`;
        s += `<text class="pr-msg sub" x="${cx}" y="${cy + 24}" text-anchor="middle">Click on the plot to add one.</text>`;
      }
      svg.innerHTML = s;
    }
    svg.addEventListener("click", (ev) => {
      const p = U.svgPoint(svg, ev);
      if (p.x < X0 || p.x > X1 || p.y < Y1 || p.y > Y0) return;
      let best = -1, bd = 18 * 18;
      pts.forEach((q, i) => {
        const dx = sx(q.x) - p.x, dy = sy(q.y) - p.y;
        if (dx * dx + dy * dy < bd) { bd = dx * dx + dy * dy; best = i; }
      });
      if (best >= 0) pts.splice(best, 1);
      else if (pts.length >= LIMITS.max) { say(TRAINED_ON); return; }
      else pts.push({ x: sx.inv(p.x), y: sy0.inv(p.y) });
      pristine = false;
      draw();
    });
    root.querySelector('[data-act="reset"]').addEventListener("click", () => { setTask(seed0); draw(); });
    root.querySelector('[data-act="clear"]').addEventListener("click", () => { pts = []; pristine = false; draw(); });
    root.querySelector('[data-act="new"]').addEventListener("click", () => { setTask((Math.random() * 4294967296) >>> 0); draw(); });
    onChange(draw);
    setTask(seed0);
    draw();
    // For the console and for the dev page: inspect the context or click at a data point.
    root.prApi = { points: () => pts.map((p) => ({ ...p })), clickAt: (x, y) => clickSvg(svg, sx(x), sy(y)) };
    return {};
  }

  Live.register("pr-training", training);
  Live.register("pr-test", (root) => editable(root, {
    name: "pr-test", height: 275, main: root.dataset.predictor || "network", fallback: "exact", reference: null, truth: true,
    mainLabel: "predictive mean and 90% interval",
    aria: "Predictive mean and 90% interval of y for the context points on the plot. Click to add or remove points.",
    noteFor: (main) => (!main ? "" : main.standIn ? "The exact Bayesian predictive stands in for the trained network." : main.info),
  }));
  Live.register("pr-optimum", (root) => editable(root, {
    name: "pr-optimum", height: 230, main: root.dataset.predictor || "network", fallback: null, reference: "exact", truth: false,
    mainLabel: root.dataset.mainLabel || "network: 90% interval and mean",
    refLabel: root.dataset.refLabel || "exact Bayesian: 90% interval and mean",
    aria: "The network's 90% predictive interval of y drawn over the exact Bayesian one for the same context. Click to add or remove points.",
    noteFor: (main) => (main ? main.info : "Only the exact Bayesian band is shown. The network's band is not available yet."),
  }));

  return { register, get, resolve, call, onChange, exact: exactPredictor, softmax, normalize, binOf, mean, quantile, summarize,
    contextTokens, queryTokens, EDGES, CENTERS, LIMITS };
})();
