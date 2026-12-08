/* Motion layer. Each animation has its own character:
     hero      squares float above the page and lean away from the cursor
     pipeline  signals travel the wires and the box they reach sends out a ripple
     orbit     squares circle the two overlapping streams, nothing else
     reward    the three reward arcs draw themselves, each higher than the last
   Transform-only, runs while on screen, skipped entirely for prefers-reduced-motion. */
(() => {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const $ = (s, r = document) => r.querySelector(s);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const easeInOut = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
  const easeOut = t => 1 - Math.pow(1 - t, 3);

  /* one frame loop; a job only runs while its element is on screen */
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

  /* ---------- hero: floating squares that drift off when the cursor comes near ---------- */
  const pixels = $("#demo .pixels");
  if (pixels) {
    const paper = pixels.parentElement;
    const cfg = [   // where along the top edge (0..1), bob size in px, bob speed, phase
      { at: 0.58, amp: 7, w: 0.9, ph: 0.0 }, { at: 0.72, amp: 5, w: 1.3, ph: 1.7 },
      { at: 0.80, amp: 8, w: 0.7, ph: 3.1 }, { at: 0.66, amp: 4, w: 1.6, ph: 4.4 },
      { at: 0.90, amp: 6, w: 1.1, ph: 2.2 },
    ];
    const sq = [...pixels.querySelectorAll("i")].map((el, k) => ({ el, size: el.offsetWidth, ...cfg[k], ox: 0, oy: 0 }));
    const mouse = { x: -999, y: -999 };
    addEventListener("pointermove", e => { mouse.x = e.clientX; mouse.y = e.clientY; }, { passive: true });
    document.documentElement.addEventListener("pointerleave", () => { mouse.x = mouse.y = -999; });
    const t0 = performance.now();
    addJob(paper, now => {
      const t = (now - t0) / 1000, box = paper.getBoundingClientRect();
      for (const s of sq) {
        const bx = box.width * s.at - s.size / 2, by = -s.size - 8;
        const x = bx + Math.sin(t * s.w * 0.7 + s.ph) * 5, y = by + Math.sin(t * s.w + s.ph) * s.amp;
        // push away from the pointer, eased so it glides rather than snaps
        const cx = box.left + x + s.size / 2, cy = box.top + y + s.size / 2;
        const dx = cx - mouse.x, dy = cy - mouse.y, d = Math.hypot(dx, dy), R = 130;
        const push = d < R ? (1 - d / R) * 46 : 0;
        const tx = d ? (dx / d) * push : 0, ty = d ? (dy / d) * push : 0;
        s.ox += (tx - s.ox) * 0.12; s.oy += (ty - s.oy) * 0.12;
        const lean = clamp(s.ox * 0.9, -22, 22);
        s.el.style.transform = `translate(${x + s.ox}px, ${y + s.oy}px) rotate(${lean}deg)`;
      }
    });
  }

  /* ---------- diagram 02: plain orbits ---------- */
  const nodes2 = $("#nodes2");
  if (nodes2) {
    const orbits = [
      { cls: "c1", cx: 165, cy: 140, r: 96, w: 0.55, ph: 3.14 },
      { cls: "c5", cx: 165, cy: 140, r: 96, w: -0.4, ph: 4.7 },
      { cls: "c2", cx: 255, cy: 140, r: 96, w: -0.5, ph: 4.7 },
      { cls: "c3", cx: 255, cy: 140, r: 96, w: 0.45, ph: 1.6 },
      { cls: "c4", cx: 255, cy: 140, r: 96, w: -0.3, ph: 0 },
    ].map(o => {
      const el = nodes2.querySelector("." + o.cls), w = +el.getAttribute("width");
      return { ...o, el, ox: +el.getAttribute("x") + w / 2, oy: +el.getAttribute("y") + w / 2 };
    });
    const t0 = performance.now();
    addJob(nodes2.closest("svg"), now => {
      const t = (now - t0) / 1000;
      for (const o of orbits) {
        const a = o.ph + o.w * t;
        o.el.style.transform = `translate(${o.cx + o.r * Math.cos(a) - o.ox}px, ${o.cy + o.r * Math.sin(a) - o.oy}px)`;
      }
    });
  }

  /* ---------- diagram 01: signals along the wires; the box they reach sends out a ripple ---------- */
  const pkt = $("#pkt1");
  if (pkt) {
    const svg = pkt.closest("svg");
    const ripple = (el, t, grow) => {              // t: 0..1 since the hit
      if (t >= 1) { el.style.opacity = 0; return; }
      el.style.opacity = 0.7 * (1 - t);
      el.style.transform = `scale(${1 + grow * easeOut(t)})`;
    };
    const pings = { stroke: { el: $("#ping1b"), at: -1e9, grow: 0.12 }, score: { el: $("#ping1"), at: -1e9, grow: 0.9 } };
    const routes = [
      { el: pkt, pts: [[116, 138], [148, 138], [210, 138], [210, 168], [210, 198], [210, 221], [242, 221], [340, 221]], hits: { 1: "stroke", 5: "score" } },
      { el: $("#pkt1b"), pts: [[84, 236], [84, 168]], hits: {} },
    ];
    for (const r of routes) {
      let acc = 0;
      r.segs = r.pts.slice(1).map((p, i) => (acc += Math.hypot(p[0] - r.pts[i][0], p[1] - r.pts[i][1])));
      r.len = acc; r.last = -1;
    }
    const speed = 75, gap = 1700, t0 = performance.now();
    addJob(svg, now => {
      routes.forEach((r, n) => {
        const cycle = r.len / speed * 1000 + gap;
        const t = (((now - t0 - n * 900) % cycle) + cycle) % cycle, d = t / 1000 * speed;
        if (d >= r.len) { r.el.style.opacity = 0; r.last = -1; return; }
        r.el.style.opacity = 1;
        const i = r.segs.findIndex(sg => d <= sg), from = i ? r.segs[i - 1] : 0, f = (d - from) / (r.segs[i] - from);
        const a = r.pts[i], b = r.pts[i + 1];
        r.el.style.transform = `translate(${a[0] + (b[0] - a[0]) * f}px, ${a[1] + (b[1] - a[1]) * f}px)`;
        if (i !== r.last) { if (r.hits[i]) pings[r.hits[i]].at = now; r.last = i; }
      });
      for (const p of Object.values(pings)) ripple(p.el, (now - p.at) / 900, p.grow);
    });
  }

  /* ---------- diagram 03: the reward arcs draw themselves, each higher than the last ---------- */
  const arcs = $("#arcs3");
  if (arcs) {
    const ns = "http://www.w3.org/2000/svg";
    const base = [...arcs.querySelectorAll("path")];
    const inks = base.map(p => {
      const c = document.createElementNS(ns, "path");
      c.setAttribute("d", p.getAttribute("d")); c.setAttribute("class", "arc-draw");
      const len = p.getTotalLength(); c.style.strokeDasharray = len; c.style.strokeDashoffset = len;
      arcs.parentNode.appendChild(c); return { c, p, len };
    });
    const tip = $("#tip3"), block = $("#block3");
    const CYCLE = 7000, DRAW = 1500, STEP = 1100, FADE_AT = 5600;
    const t0 = performance.now();
    addJob(arcs.closest("svg"), now => {
      const t = (now - t0) % CYCLE;
      let tipAt = null, drawn = 0;
      inks.forEach((a, i) => {
        const k = clamp((t - i * STEP) / DRAW, 0, 1);
        a.c.style.strokeDashoffset = a.len * (1 - easeInOut(k));
        drawn += easeInOut(k);
        if (k > 0 && k < 1) tipAt = a.p.getPointAtLength(easeInOut(k) * a.len);
      });
      const fade = t > FADE_AT ? 1 - clamp((t - FADE_AT) / (CYCLE - FADE_AT), 0, 1) : 1;
      arcs.parentNode.querySelectorAll(".arc-draw").forEach(c => { c.style.opacity = fade; });
      block.style.opacity = (0.35 + 0.65 * (drawn / inks.length)) * (t > FADE_AT ? 0.35 + 0.65 * fade : 1);
      if (tipAt) { tip.setAttribute("cx", tipAt.x); tip.setAttribute("cy", tipAt.y); tip.style.opacity = 1; }
      else tip.style.opacity = 0;
    });
  }
})();
