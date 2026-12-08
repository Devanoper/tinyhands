/* Small motion layer: hopping crayon squares above the paper, and moving parts in the three diagrams.
   Everything is transform-only, runs only while on screen, and is skipped for prefers-reduced-motion. */
(() => {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const $ = (s, r = document) => r.querySelector(s);
  const rand = (a, b) => a + Math.random() * (b - a);
  const easeInOut = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  // damped wobble: 0 at t=0, overshoots, settles at 0 by t=1. Used for every "blop".
  const wobble = t => (t >= 1 ? 0 : Math.sin(Math.PI * 2.4 * t) * Math.exp(-3.4 * t));

  /* one shared frame loop; callbacks only run while their element is visible */
  const jobs = [];
  let raf = 0;
  const frame = now => {
    let any = false;
    for (const j of jobs) if (j.on) { j.fn(now); any = true; }
    raf = any ? requestAnimationFrame(frame) : 0;
  };
  const wake = () => { if (!raf) raf = requestAnimationFrame(frame); };
  function addJob(el, fn) {
    const job = { fn, on: false };
    jobs.push(job);
    new IntersectionObserver(es => { job.on = es[0].isIntersecting; if (job.on) wake(); }).observe(el);
  }

  /* ---------- hero: squares hop along arcs above the page and blop when they land ---------- */
  const hero = $("#demo .pixels");
  if (hero) {
    const paper = hero.parentElement;
    const sq = [...hero.querySelectorAll("i")].map((el, k) => {
      const size = el.offsetWidth;
      return { el, size, x: 0, tx: 0, fx: 0, y: 0, phase: "rest", t0: 0, dur: 1, h: 60, wait: 400 + k * 350, blop: -1, blopAt: 0, a: 0 };
    });
    let W = paper.offsetWidth;
    const rest = s => -s.size;                        // sits on the top edge of the page
    sq.forEach((s, k) => { s.x = W * (0.55 + 0.09 * k) - s.size; s.y = rest(s); });
    const put = s => {
      const sx = 1 + s.a, sy = 1 - s.a;
      s.el.style.transformOrigin = "50% 100%";
      s.el.style.transform = `translate(${s.x}px, ${s.y}px) scale(${sx}, ${sy})`;
    };
    const hop = (s, now, high = 1) => {
      W = paper.offsetWidth;
      s.phase = "air"; s.t0 = now; s.fx = s.x;
      s.tx = Math.min(W - s.size - 4, Math.max(W * 0.2, s.x + rand(-W * 0.38, W * 0.38)));
      s.dur = rand(900, 1500); s.h = rand(50, 110) * high;
    };
    const land = (s, now) => { s.phase = "rest"; s.blopAt = now; s.wait = now + rand(500, 2200); };
    addJob(paper, now => {
      for (const s of sq) {
        if (s.phase === "rest" && now > s.wait) hop(s, now);
        if (s.phase === "air") {
          const t = Math.min(1, (now - s.t0) / s.dur);
          s.x = s.fx + (s.tx - s.fx) * easeInOut(t);
          s.y = rest(s) - Math.sin(Math.PI * t) * s.h;
          if (t >= 1) land(s, now);
        } else {
          s.y = rest(s);
        }
        const bt = (now - s.blopAt) / 520;
        s.a = bt < 1 ? 0.45 * wobble(bt) : 0;
        put(s);
      }
    });
    // clicking a square sends it up; every stroke the agent draws pops one
    sq.forEach(s => s.el.addEventListener("click", e => { e.stopPropagation(); if (s.phase === "rest") hop(s, performance.now(), 1.4); }));
    let n = 0;
    addEventListener("tinyhands:stroke", () => {
      const s = sq[n++ % sq.length], now = performance.now();
      s.blopAt = now;
      if (s.phase === "rest") { s.phase = "air"; s.t0 = now; s.fx = s.x; s.tx = s.x; s.dur = 520; s.h = 26; }
    });
    addEventListener("resize", () => { W = paper.offsetWidth; });
  }

  /* ---------- diagram 02: squares orbit the two circles and blop as they cross between them ---------- */
  const nodes2 = $("#nodes2");
  if (nodes2) {
    const orbits = [
      { cls: "c1", cx: 165, cy: 140, r: 96, w: 0.55, ph: 3.14 },
      { cls: "c5", cx: 165, cy: 140, r: 96, w: -0.4, ph: 4.7 },
      { cls: "c2", cx: 255, cy: 140, r: 96, w: -0.5, ph: 4.7 },
      { cls: "c3", cx: 255, cy: 140, r: 96, w: 0.45, ph: 1.6 },
      { cls: "c4", cx: 255, cy: 140, r: 96, w: -0.3, ph: 0 },
    ].map(o => {
      const el = nodes2.querySelector("." + o.cls);
      const w = +el.getAttribute("width");
      // the rect's attributes put its centre on the circle at its starting angle; keep that as the origin
      const ox = +el.getAttribute("x") + w / 2, oy = +el.getAttribute("y") + w / 2;
      return { ...o, el, ox, oy, side: 0, blopAt: -1e9 };
    });
    const centre = $("#nodes2").closest("svg").querySelector(".tag .out");
    let centreAt = -1e9;
    const t0 = performance.now();
    addJob(nodes2.closest("svg"), now => {
      const t = (now - t0) / 1000;
      for (const o of orbits) {
        const a = o.ph + o.w * t;
        const x = o.cx + o.r * Math.cos(a), y = o.cy + o.r * Math.sin(a);
        const side = Math.sign(x - 210);
        if (o.side && side !== o.side) { o.blopAt = now; centreAt = now; }   // crossed the middle
        o.side = side;
        const bt = (now - o.blopAt) / 650;
        const s = 1 + (bt < 1 ? 1.1 * wobble(bt) : 0);
        o.el.style.transform = `translate(${x - o.ox}px, ${y - o.oy}px) scale(${s})`;
      }
      if (centre) {
        const ct = (now - centreAt) / 500;
        centre.style.transform = `scale(${1 + (ct < 1 ? 0.12 * wobble(ct) : 0)})`;
      }
    });
  }

  /* ---------- diagram 01: signals travel along the wires and the boxes react ---------- */
  const pkt = $("#pkt1");
  if (pkt) {
    const svg = pkt.closest("svg");
    const sig = $("#sig1"), stroke = svg.querySelector(".bx .dark");
    const route = (pts, el, hits) => ({ pts, el, hits, len: 0, segs: [] });
    const routes = [
      route([[116, 138], [148, 138], [210, 138], [210, 168], [210, 198], [210, 221], [242, 221], [340, 221]], pkt,
        { 2: stroke, 5: sig }),
      route([[84, 236], [84, 168]], $("#pkt1b"), {}),
    ];
    for (const r of routes) {
      let acc = 0;
      r.segs = r.pts.slice(1).map((p, i) => { const d = Math.hypot(p[0] - r.pts[i][0], p[1] - r.pts[i][1]); acc += d; return acc; });
      r.len = acc;
    }
    const popAt = new Map();
    const pop = (el, now) => popAt.set(el, now);
    const speed = 70, gap = 1800;            // px per second; pause between runs
    const state = routes.map((r, i) => ({ r, start: performance.now() + i * 900, last: -1 }));
    addJob(svg, now => {
      for (const st of state) {
        const r = st.r, cycle = r.len / speed * 1000 + gap;
        const t = ((now - st.start) % cycle + cycle) % cycle, d = t / 1000 * speed;
        if (d >= r.len) { r.el.style.opacity = 0; st.last = -1; continue; }
        r.el.style.opacity = 1;
        let i = r.segs.findIndex(sg => d <= sg);
        const prevEnd = i ? r.segs[i - 1] : 0, f = (d - prevEnd) / (r.segs[i] - prevEnd);
        const a = r.pts[i], b = r.pts[i + 1];
        r.el.style.transform = `translate(${a[0] + (b[0] - a[0]) * f}px, ${a[1] + (b[1] - a[1]) * f}px)`;
        if (i !== st.last) { if (r.hits[i]) pop(r.hits[i], now); st.last = i; }
      }
      for (const [el, t0] of popAt) {
        const bt = (now - t0) / 600;
        el.style.transform = `scale(${1 + (bt < 1 ? 0.14 * wobble(bt) * (el === sig ? 1.6 : 1) : 0)})`;
      }
    });
  }

  /* ---------- diagram 03: a square rides each reward arc and the score region pulses when it arrives ---------- */
  const arcs = $("#arcs3");
  if (arcs) {
    const paths = [...arcs.querySelectorAll("path")];
    const riders = [...$("#riders3").querySelectorAll("rect")];
    const block = $("#block3");
    const t0 = performance.now();
    let blockAt = -1e9;
    const st = paths.map((p, i) => ({ p, el: riders[i], len: p.getTotalLength(), cycle: 2600 + i * 500, off: i * 700, done: false }));
    addJob(arcs.closest("svg"), now => {
      for (const s of st) {
        const t = ((now - t0 + s.off) % s.cycle) / s.cycle;           // 0..1
        const run = Math.min(1, t / 0.7);                                // travel for 70%, then rest and blop
        const pt = s.p.getPointAtLength(easeInOut(run) * s.len);
        let sc = 1;
        if (t > 0.7) { const bt = (t - 0.7) / 0.3; sc = 1 + 1.0 * wobble(bt); if (!s.done) { s.done = true; blockAt = now; } }
        else s.done = false;
        s.el.style.transform = `translate(${pt.x}px, ${pt.y}px) scale(${sc})`;
      }
      const bt = (now - blockAt) / 700;
      block.style.transform = `scale(${1 + (bt < 1 ? 0.06 * wobble(bt) : 0)})`;
    });
  }
})();
