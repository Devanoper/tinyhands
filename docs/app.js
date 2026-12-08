/* TinyHands site. Vanilla JS, no dependencies.
   Data comes from data/drawings.json and data/runs.json, written by scripts/export_site.py. */

const SPACE_URL = "https://huggingface.co/spaces/Devansh303/tinyhands";
const LIVE_API = "https://devansh303-tinyhands.hf.space";   // draws words that have no stored drawing

const $ = (s, r = document) => r.querySelector(s);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SERIES_VARS = { robust: "--s1", naive: "--s2", laptop: "--s3", grpo: "--s4" };
const SHORT = { robust: "PPO robust", naive: "PPO naive", laptop: "PPO small", grpo: "GRPO" };
const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name);

let DATA = null, RUNS = null;
let cur = { p: 0, a: 0 };       // stored drawing p, attempt a; p = -1 while showing a live word
let ticket = 0;                 // bumped on every request, so a slow response can't overwrite a newer one
let auto = !reduceMotion, autoTimer = 0, heroOn = true;
let raf = 0;
const imgCache = new Map();

/* ---------- boot ---------- */
async function boot() {
  setupReveal();                   // first, so nothing below can leave sections hidden
  setupManifesto();
  try {
    [DATA, RUNS] = await Promise.all([
      fetch("data/drawings.json").then(r => r.json()),
      fetch("data/runs.json").then(r => r.json()),
    ]);
  } catch (e) {
    $("#index-summary").textContent =
      "The drawings could not be loaded. If you opened this file directly, serve the folder instead: python -m http.server -d docs";
    return;
  }
  buildPicker();
  buildTiles();
  buildBars();
  buildLines();
  buildPad();
  show(0, 0);
}

function setupManifesto() {
  const el = $("#manifesto");
  const words = el.textContent.trim().split(/\s+/);
  el.setAttribute("aria-label", words.join(" "));
  el.innerHTML = words.map(w => `<span class="w" aria-hidden="true">${w}</span>`).join(" ");
  const spans = [...el.querySelectorAll(".w")];
  const paint = n => spans.forEach((s, i) => { s.classList.toggle("on", i < n); s.classList.toggle("cur", i === n - 1 && n < spans.length); });
  if (reduceMotion) { paint(spans.length); return; }
  const update = () => {
    const r = el.getBoundingClientRect(), vh = innerHeight;
    // 0 when the block enters the lower third of the screen, 1 when its top is near the upper third
    const p = Math.min(1, Math.max(0, (vh * 0.78 - r.top) / (r.height * 0.95)));
    paint(Math.round(p * spans.length));
  };
  addEventListener("scroll", update, { passive: true }); addEventListener("resize", update); update();
}

function setupReveal() {
  const els = document.querySelectorAll(".reveal");
  if (reduceMotion || !("IntersectionObserver" in window)) return;   // without html.js the CSS never hides them
  document.documentElement.classList.add("js");
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); }
  }), { threshold: 0.12 });
  els.forEach(e => io.observe(e));
}

/* ---------- the stage ---------- */
const pad2 = n => String(n).padStart(2, "0");
const pad3 = n => String(n).padStart(3, "0");
const ease = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function loadImg(url, cache = true) {
  const load = () => new Promise((res, rej) => {
    const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = url;
  });
  if (!cache) return load();
  if (!imgCache.has(url)) imgCache.set(url, load());
  return imgCache.get(url);
}

function buildPicker() {
  const n = DATA.items.length, input = $("#word");
  $("#prev").addEventListener("click", () => { stopAuto(); show(cur.p < 0 ? n - 1 : (cur.p + n - 1) % n, 0); });
  $("#next").addEventListener("click", () => { stopAuto(); show(cur.p < 0 ? 0 : (cur.p + 1) % n, 0); });
  $("#word-form").addEventListener("submit", e => { e.preventDefault(); stopAuto(); go(input.value); });
  input.addEventListener("focus", stopAuto);
  $("#chips").addEventListener("click", e => {
    const b = e.target.closest("button[data-w]"); if (!b) return;
    stopAuto(); input.value = b.dataset.w; go(b.dataset.w);
  });
  // keyboard: arrows step through the twenty, "/" jumps to the prompt line
  addEventListener("keydown", e => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (e.key === "/" && !typing) { e.preventDefault(); input.focus(); input.select(); }
    else if (!typing && heroOn && e.key === "ArrowRight") $("#next").click();
    else if (!typing && heroOn && e.key === "ArrowLeft") $("#prev").click();
  });
  // idle autoplay runs only while the hero is on screen
  new IntersectionObserver(es => { heroOn = es[0].isIntersecting; }, { threshold: 0.2 }).observe($("#demo"));
}

function stopAuto() { auto = false; clearTimeout(autoTimer); }

// Idle autoplay: hold each finished drawing for a few seconds, then draw the next word.
function scheduleNext() {
  if (!auto) return;
  clearTimeout(autoTimer);
  autoTimer = setTimeout(function next() {
    if (!auto) return;
    if (!heroOn || document.hidden) { autoTimer = setTimeout(next, 1000); return; }
    show((cur.p + 1) % DATA.items.length, 0);
  }, 4200);
}

const nextAttempt = p => (cur.p === p ? (cur.a + 1) % DATA.items[p].attempts.length : 0);

// A known word replays its stored drawing; anything else goes to the live model.
// Submitting the same word again shows the next attempt (or a new seed for a live word).
function go(raw) {
  const word = raw.trim().replace(/\s+/g, " ").slice(0, 40).toLowerCase().replace(/^(a|an|the)\s+/, "");
  if (!word) {
    if (cur.p >= 0) show(cur.p, nextAttempt(cur.p));
    else drawLive(cur.word, cur.seed + 1);
    return;
  }
  const i = DATA.items.findIndex(it => it.prompt === word);
  if (i >= 0) show(i, nextAttempt(i));
  else drawLive(word, cur.p < 0 && cur.word === word ? cur.seed + 1 : 0);
}

// Call an endpoint on the Hugging Face Space (Gradio's two-step HTTP API) and return its result.
async function callSpace(api, data, signal) {
  const post = await fetch(`${LIVE_API}/gradio_api/call/${api}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify({ data }),
  });
  if (!post.ok) throw new Error("HTTP " + post.status);
  const { event_id } = await post.json();
  const res = await fetch(`${LIVE_API}/gradio_api/call/${api}/${event_id}`, { signal });
  if (!res.ok) throw new Error("HTTP " + res.status);
  // The reply is a server-sent event stream; the "complete" event carries the result.
  const m = (await res.text()).match(/event: complete\s+data: (.*)/);
  if (!m) throw new Error("no result");
  return JSON.parse(m[1])[0];
}

async function drawLive(word, seed) {
  const my = ++ticket;
  cur = { p: -1, a: 0, word, seed };
  cancelAnimationFrame(raf);
  const W = word.toUpperCase();
  $("#word").value = word;
  $("#stage-id").textContent = `LIVE / ${W}`;
  $("#ro-prompt").textContent = W;
  $("#ro-mode").textContent = "LIVE MODEL";
  $("#ro-attempt").textContent = `SEED ${seed}`;
  $("#stroke-count").textContent = `00/${pad2(DATA.meta.n_strokes)}`;
  $("#live-note").hidden = true;
  const v = $("#verdict"); v.className = "verdict info"; v.textContent = "ASKING THE MODEL…";
  const paper = $("#canvas").parentElement;
  $("#poster").classList.add("gone");
  paper.classList.add("loading");                    // the previous drawing stays, dimmed, while the model works
  // a sleeping Space takes a while to wake up; say so rather than look broken
  const slow = setTimeout(() => { if (my === ticket) v.textContent = "WAKING THE MODEL (UP TO A MINUTE)…"; }, 4000);
  const ctl = new AbortController(), kill = setTimeout(() => ctl.abort(), 90000);
  try {
    const im = await loadImg(await callSpace("strip", [word, 1, seed], ctl.signal), false);
    if (my !== ticket) return;
    paper.classList.remove("loading");
    setVerdict(null);
    animate(im, { frames: DATA.meta.n_strokes + 1, live: true }, { prompt: word });
  } catch (e) {
    if (my !== ticket) return;
    paper.classList.remove("loading");
    v.className = "verdict bad"; v.textContent = "LIVE MODEL UNREACHABLE";
    const note = $("#live-note");
    note.innerHTML = `Could not reach the live model (the Space may be asleep or busy). Try again in a minute, or <a href="${SPACE_URL}" target="_blank" rel="noopener">open it on Hugging Face ↗</a>.`;
    note.hidden = false;
  } finally { clearTimeout(slow); clearTimeout(kill); }
}

async function show(p, a) {
  ticket++;
  $("#canvas").parentElement.classList.remove("loading");
  $("#live-note").hidden = true;
  cur = { p, a };
  const it = DATA.items[p], at = it.attempts[a];
  $("#word").value = it.prompt;
  $("#stage-id").textContent = `${pad3(it.id)} / ${it.prompt.toUpperCase()}`;
  $("#ro-prompt").textContent = it.prompt.toUpperCase();
  $("#ro-mode").textContent = at.mode.toUpperCase();
  $("#ro-attempt").textContent = `${a + 1}/${it.attempts.length}`;
  setVerdict(null);
  cancelAnimationFrame(raf);
  const im = await loadImg(at.strip);
  if (cur.p !== p || cur.a !== a) return;           // the visitor moved on while it loaded
  it.attempts.forEach(x => loadImg(x.strip));       // "Draw" again will want the other attempts
  animate(im, at, it);
}

function drawFrame(im, i, alpha = 1, clear = true) {
  const c = $("#canvas"), ctx = c.getContext("2d"), F = DATA.meta.frame;
  if (clear) { ctx.globalAlpha = 1; ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height); }
  ctx.globalAlpha = alpha;
  ctx.drawImage(im, i * F, 0, F, F, 0, 0, c.width, c.height);
  ctx.globalAlpha = 1;
}

function setVerdict(at, it) {
  const v = $("#verdict");
  v.className = "verdict";
  if (!at) { v.textContent = "…"; return; }
  if (at.live) { v.classList.add("info"); v.textContent = "NOT JUDGED (UNSEEN WORD)"; return; }
  const pct = Math.round(at.judge_p * 100);
  if (at.judge_ok) { v.classList.add("ok"); v.textContent = `${it.prompt.toUpperCase()} ✓ ${pct}%`; }
  else { v.classList.add("bad"); v.textContent = `${at.judge_guess.toUpperCase()} ✗ (WANTED ${it.prompt.toUpperCase()})`; }
}

function animate(im, at, it) {
  $("#poster").classList.add("gone");
  const n = at.frames - 1;            // frame 0 is the blank page, then one frame per stroke
  const STROKE = 560, HOLD = 110;     // ms
  const total = n * (STROKE + HOLD);
  const finish = () => {
    drawFrame(im, n); $("#stroke-count").textContent = `${pad2(n)}/${pad2(n)}`; setVerdict(at, it);
  };
  if (reduceMotion) { finish(); return; }
  $("#stroke-count").textContent = `00/${pad2(n)}`;
  drawFrame(im, 0);
  const t0 = performance.now();
  let lastShown = -1;
  const tick = now => {
    const t = now - t0;
    if (t >= total) {
      finish();
      if (!at.live) scheduleNext();
      return;
    }
    const k = Math.floor(t / (STROKE + HOLD));
    const local = (t - k * (STROKE + HOLD)) / STROKE;
    drawFrame(im, k);
    if (local > 0) drawFrame(im, k + 1, ease(Math.min(1, local)), false);
    if (k !== lastShown) { lastShown = k; $("#stroke-count").textContent = `${pad2(k + 1)}/${pad2(n)}`; }
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

/* ---------- index tiles ---------- */
function buildTiles() {
  const ol = $("#tiles");
  ol.innerHTML = DATA.items.map((it, i) => {
    const ok = it.attempts.filter(a => a.judge_ok).length, tot = it.attempts.length;
    return `<li class="tile${ok <= 1 ? " low" : ""}">
      <button data-i="${i}" aria-label="Watch the agent draw ${it.prompt}. The judge recognised ${ok} of ${tot} attempts.">
        <div class="cap"><b>${pad3(it.id)} / ${it.prompt}</b><span class="score">${ok}/${tot}</span></div>
        <div class="thumb"><img src="thumbs/${it.slug}.webp" alt="" loading="lazy" width="192" height="192"></div>
      </button></li>`;
  }).join("");
  ol.addEventListener("click", e => {
    const b = e.target.closest("button[data-i]"); if (!b) return;
    stopAuto(); show(+b.dataset.i, 0);
    $("#demo").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  });
  const { judge_ok: ok, judge_total: tot } = DATA.meta;
  $("#index-summary").textContent =
    `Each tile is the cleanest attempt. The number is how many of its ${DATA.items[0].attempts.length} attempts the independent judge recognised. Across all ${tot} attempts, ${ok} were recognised and ${tot - ok} were not, and the misses are on this page too. Click a tile to watch it being drawn.`;
}

/* ---------- your turn: a drawing pad the judge guesses ---------- */
// Same ten crayons as tinyhands/renderer.py, and the 5 held-out words from tinyhands/prompts.py.
const CRAYONS = [["black", "#231f20"], ["red", "#ed2939"], ["orange", "#ff8833"], ["yellow", "#fcdc28"], ["green", "#1cac78"],
  ["blue", "#1f75fe"], ["purple", "#7442c8"], ["brown", "#965a38"], ["pink", "#f780a1"], ["sky blue", "#6ec8eb"]];
const HELDOUT = ["dog", "rocket", "ice cream cone", "airplane", "spider"];

function buildPad() {
  const c = $("#pad"), ctx = c.getContext("2d");
  const maxStrokes = DATA.meta.n_strokes;
  let strokes = [], live = null, color = CRAYONS[0][1], thick = false;
  let asking = 0, judgeTimer = 0, shownLabel = null;   // asking: id of the newest request; older replies are dropped
  const pct = p => (p < 0.01 ? "<1" : p > 0.99 ? ">99" : Math.round(p * 100)) + "%";

  $("#pad-words").textContent = [...DATA.items.map(it => it.prompt), ...HELDOUT].join(" · ");
  $("#swatches").innerHTML = CRAYONS.map(([name, hex], i) =>
    `<button type="button" class="swatch" style="background:${hex}" data-c="${hex}" aria-label="${name}" aria-pressed="${i === 0}"></button>`).join("");
  $("#swatches").addEventListener("click", e => {
    const b = e.target.closest("[data-c]"); if (!b) return;
    color = b.dataset.c;
    $("#swatches").querySelectorAll("[data-c]").forEach(x => x.setAttribute("aria-pressed", x === b));
  });
  $("#pad-size").addEventListener("click", e => {
    thick = !thick; e.currentTarget.setAttribute("aria-pressed", thick);
  });

  const drawStroke = s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.w; ctx.lineCap = ctx.lineJoin = "round"; ctx.globalAlpha = 0.9;
    ctx.beginPath();
    s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (s.pts.length === 1) ctx.lineTo(s.pts[0][0] + 0.1, s.pts[0][1]);   // a tap leaves a dot
    ctx.stroke(); ctx.globalAlpha = 1;
  };
  const paint = () => {
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
    strokes.forEach(drawStroke); if (live) drawStroke(live);
  };
  // every change to the drawing updates the counter and asks the judge again
  const update = () => {
    $("#pad-count").textContent = `${pad2(strokes.length)}/${pad2(maxStrokes)} STROKES`;
    $("#pad-undo").disabled = $("#pad-clear").disabled = !strokes.length;
    clearTimeout(judgeTimer);
    judgeTimer = setTimeout(judge, 120);   // a quick burst of undos sends one request
  };
  const pos = e => {
    const r = c.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width * c.width, (e.clientY - r.top) / r.height * c.height];
  };

  c.addEventListener("pointerdown", e => {
    if (strokes.length >= maxStrokes) { $("#pad-count").classList.remove("full"); void c.offsetWidth; $("#pad-count").classList.add("full"); return; }
    try { c.setPointerCapture(e.pointerId); } catch (_) { /* synthetic events have no capturable pointer */ }
    // the agent's strokes are 2% to 8% of the page wide
    live = { color, w: (thick ? 0.07 : 0.035) * c.width, pts: [pos(e)] };
    paint();
  });
  c.addEventListener("pointermove", e => { if (live) { live.pts.push(pos(e)); paint(); } });
  const end = () => { if (!live) return; strokes.push(live); live = null; paint(); update(); };
  c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
  $("#pad-undo").addEventListener("click", () => { strokes.pop(); paint(); update(); });
  $("#pad-clear").addEventListener("click", () => { strokes = []; paint(); update(); });
  paint();

  const status = (text, bad = false) => {
    const s = $("#pad-status");
    s.textContent = text ? `/ ${text}` : "";
    s.classList.toggle("bad", bad);
  };

  async function judge() {
    const my = ++asking;
    if (!strokes.length) { reset(); return; }
    status("JUDGING…");
    const small = document.createElement("canvas");
    small.width = small.height = 256;
    small.getContext("2d").drawImage(c, 0, 0, 256, 256);
    const slow = setTimeout(() => { if (my === asking) status("WAKING THE MODEL (UP TO A MINUTE)…"); }, 4000);
    const ctl = new AbortController(), kill = setTimeout(() => ctl.abort(), 90000);
    try {
      const top = JSON.parse(await callSpace("judge", [small.toDataURL("image/png")], ctl.signal));
      if (my === asking && strokes.length) { showGuess(top); status(""); }
    } catch (e) {
      if (my === asking) status("COULD NOT REACH IT, TRY ANOTHER STROKE", true);
    } finally {
      clearTimeout(slow); clearTimeout(kill);
    }
  }

  // back to the word list, as before the first stroke
  function reset() {
    status(""); shownLabel = null;
    $("#pad-live").hidden = true; $("#pad-intro").hidden = false;
    $("#pad-guess").replaceChildren(); $("#pad-bars").replaceChildren(); $("#pad-agent").replaceChildren();
  }

  function showGuess(top) {
    $("#pad-intro").hidden = true; $("#pad-live").hidden = false;
    const best = top[0];
    if (best.label !== shownLabel) { swapWord(best.label); showAgent(best.label); shownLabel = best.label; }
    $("#pad-sure").textContent = `${pct(best.p)} sure`;
    updateBars(top);
  }

  // the old word slides up and out while the new one rises in
  function swapWord(label) {
    const box = $("#pad-guess"), old = box.querySelector("span:not(.out)");
    const span = document.createElement("span");
    span.textContent = label;
    if (reduceMotion) { box.replaceChildren(span); return; }
    span.className = "in";
    box.appendChild(span);
    if (old) {
      old.classList.add("out");
      setTimeout(() => old.remove(), 500);
    }
    span.getBoundingClientRect();          // commit the start position before animating
    span.classList.remove("in");
  }

  // bars keep their identity per word: they slide to their new rank and resize, new words fade in
  function updateBars(top) {
    const ol = $("#pad-bars");
    const before = new Map([...ol.children].map(li => [li.dataset.label, li.getBoundingClientRect().top]));
    const existing = new Map([...ol.children].map(li => [li.dataset.label, li]));
    const rows = top.map(g => {
      let li = existing.get(g.label);
      if (!li) {
        li = document.createElement("li");
        li.dataset.label = g.label;
        li.innerHTML = `<span></span><i style="width:0"></i><span></span>`;
      }
      li.children[0].textContent = g.label;
      li.children[2].textContent = pct(g.p);
      return li;
    });
    ol.replaceChildren(...rows);
    rows.forEach((li, k) => {
      const was = before.get(li.dataset.label);
      if (!reduceMotion) {
        if (was == null) li.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: 350, easing: "ease-out" });
        else if (was !== li.getBoundingClientRect().top) {
          li.animate([{ transform: `translateY(${was - li.getBoundingClientRect().top}px)` }, { transform: "none" }],
            { duration: 450, easing: "cubic-bezier(.2,.7,.2,1)" });
        }
      }
      const bar = li.children[1];
      bar.getBoundingClientRect();         // so a new bar grows from zero
      bar.style.width = Math.max(1, top[k].p * 100) + "%";
    });
  }

  function showAgent(label) {
    const i = DATA.items.findIndex(it => it.prompt === label), box = $("#pad-agent");
    box.innerHTML = i >= 0
      ? `<button type="button" class="agent-cmp" data-i="${i}"><img src="thumbs/${DATA.items[i].slug}.webp" alt="" width="96" height="96">
           <span>The agent&rsquo;s ${label}<small class="mono">watch it draw &uarr;</small></span></button>`
      : `<p class="mono tiny muted">The agent never learned &ldquo;${label}&rdquo;, so there is no drawing of its own to compare.</p>`;
    if (!reduceMotion) box.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300 });
    const b = box.querySelector(".agent-cmp");
    if (b) b.addEventListener("click", () => {
      stopAuto(); show(+b.dataset.i, 0);
      $("#demo").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    });
  }
}

/* ---------- bar chart ---------- */
function buildBars() {
  const rows = [...RUNS.final].sort((a, b) => b.judge_acc - a.judge_acc);
  const meta = {
    gradopt: ["Gradient optimisation", "optimised per drawing, about 32 s each"],
    robust: ["PPO, robust reward", "the agent on this page"],
    naive: ["PPO, naive reward", "one CLIP, no augmentation"],
    laptop: ["PPO, smaller budget", "fewer environments per update"],
    grpo: ["GRPO, smaller budget", "no critic"],
    random: ["Random strokes", "the baseline"],
  };
  const box = $("#bars");
  box.innerHTML = rows.map(r => {
    const [name, note] = meta[r.key] || [r.label, ""];
    const sub = `${r.n} drawings · ${note}`;
    const cls = r.key === "robust" ? "lead" : r.key === "gradopt" ? "ref" : "";
    const pct = Math.round(r.judge_acc * 100);
    return `<div class="bar-row">
      <div class="name">${name}<small>${sub}</small></div>
      <div class="bar-track"><div class="bar ${cls}" data-w="${pct}" role="img" aria-label="${name}: ${pct} percent recognised">
        <span class="bar-val" style="left:100%">${pct}%</span></div></div></div>`;
  }).join("");
  const fill = () => box.querySelectorAll(".bar").forEach(b => { b.style.width = b.dataset.w + "%"; });
  if (reduceMotion || !("IntersectionObserver" in window)) fill();
  else {
    const io = new IntersectionObserver(es => { if (es[0].isIntersecting) { fill(); io.disconnect(); } }, { threshold: 0.3 });
    io.observe(box);
  }
  // table view
  $("#bars-table").innerHTML =
    `<thead><tr><th>Method</th><th>Judge accuracy</th><th>Training-CLIP accuracy</th><th>Drawings</th></tr></thead><tbody>` +
    rows.map(r => `<tr><td>${(meta[r.key] || [r.label])[0]}</td><td>${Math.round(r.judge_acc * 100)}%</td><td>${Math.round(r.train_acc * 100)}%</td><td>${r.n}</td></tr>`).join("") +
    `</tbody>`;
  toggle("#bars-toggle", "#bars", "#bars-table");
}

function toggle(btnSel, viewSel, tableSel, extra) {
  const b = $(btnSel);
  b.addEventListener("click", () => {
    const on = b.getAttribute("aria-pressed") !== "true";
    b.setAttribute("aria-pressed", on);
    b.textContent = on ? "View as chart" : "View as table";
    $(viewSel).hidden = on; $(tableSel).hidden = !on;
    if (extra) extra.forEach(s => { $(s).hidden = on; });
  });
}

/* ---------- line chart ---------- */
function buildLines() {
  const W = 800, H = 380, m = { l: 46, r: 120, t: 14, b: 44 };
  const maxX = Math.ceil(Math.max(...RUNS.curves.map(c => c.points[c.points.length - 1][0])) * 2) / 2;
  const x = v => m.l + (v / maxX) * (W - m.l - m.r);
  const y = v => m.t + (1 - v) * (H - m.t - m.b);
  const color = k => `var(${SERIES_VARS[k]})`;
  const NS = "http://www.w3.org/2000/svg";
  const host = $("#lines");
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Line chart of prompt accuracy against environment steps for four training runs. A table view is available.");
  const g = (cls) => { const e = document.createElementNS(NS, "g"); e.setAttribute("class", cls); svg.appendChild(e); return e; };
  const grid = g("grid"), axis = g("axis"), series = g("series"), labels = g("labels"), hover = g("hover");
  const add = (parent, tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text; parent.appendChild(e); return e;
  };
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    add(grid, "line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) });
    add(axis, "text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, `${v * 100}%`);
  }
  for (let v = 0; v <= maxX; v += 1) {
    add(axis, "text", { x: x(v), y: H - m.b + 22, "text-anchor": "middle" }, `${v}M`);
  }
  add(axis, "text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, "environment steps (millions)");

  const ends = [];
  RUNS.curves.forEach(c => {
    const d = c.points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join("");
    add(series, "path", { d, stroke: color(c.key) });
    const last = c.points[c.points.length - 1];
    ends.push({ key: c.key, px: x(last[0]) + 8, py: y(last[1]), val: last[1] });
  });
  // direct labels, nudged apart so they never collide
  ends.sort((a, b) => a.py - b.py);
  for (let i = 1; i < ends.length; i++) if (ends[i].py - ends[i - 1].py < 17) ends[i].py = ends[i - 1].py + 17;
  ends.forEach(e => add(labels, "text", { x: e.px, y: e.py + 4, class: "endlabel" }, `${SHORT[e.key]} ${Math.round(e.val * 100)}%`));

  // hover layer: crosshair + dots, one tooltip
  const cross = add(hover, "line", { y1: m.t, y2: H - m.b, stroke: "#1d1b18", "stroke-width": 1, opacity: 0 });
  const dots = {};
  RUNS.curves.forEach(c => { dots[c.key] = add(hover, "circle", { r: 4.5, fill: color(c.key), stroke: "#fbf9f4", "stroke-width": 2, opacity: 0 }); });
  const hit = add(hover, "rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
  host.appendChild(svg);
  const tip = document.createElement("div"); tip.className = "tip"; host.appendChild(tip);

  const at = (c, v) => {
    const pts = c.points; if (v > pts[pts.length - 1][0] || v < pts[0][0]) return null;
    for (let i = 1; i < pts.length; i++) if (pts[i][0] >= v) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i]; return x1 === x0 ? y1 : y0 + (y1 - y0) * (v - x0) / (x1 - x0);
    }
    return pts[pts.length - 1][1];
  };
  const move = ev => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    const v = Math.max(0, Math.min(maxX, ((px - m.l) / (W - m.l - m.r)) * maxX));
    cross.setAttribute("x1", x(v)); cross.setAttribute("x2", x(v)); cross.setAttribute("opacity", 0.5);
    let html = `<div>${v.toFixed(2)}M steps</div>`;
    RUNS.curves.forEach(c => {
      const val = at(c, v), d = dots[c.key];
      if (val == null) { d.setAttribute("opacity", 0); return; }
      d.setAttribute("cx", x(v)); d.setAttribute("cy", y(val)); d.setAttribute("opacity", 1);
      html += `<div><i style="background:${cssVar(SERIES_VARS[c.key])}"></i>${SHORT[c.key]} ${Math.round(val * 100)}%</div>`;
    });
    tip.innerHTML = html; tip.style.opacity = 1;
    const hr = host.getBoundingClientRect();
    tip.style.left = Math.min(Math.max(ev.clientX - hr.left, 70), hr.width - 70) + "px";
    tip.style.top = (ev.clientY - hr.top) + "px";
  };
  const leave = () => {
    cross.setAttribute("opacity", 0); tip.style.opacity = 0;
    Object.values(dots).forEach(d => d.setAttribute("opacity", 0));
  };
  hit.addEventListener("pointermove", move); hit.addEventListener("pointerleave", leave);

  // legend (always present for 2+ series) and table view
  $("#lines-legend").innerHTML = RUNS.curves.map(c =>
    `<li><i style="border-color:${cssVar(SERIES_VARS[c.key])}"></i>${c.label}</li>`).join("");
  const stops = [0.25, 0.5, 1, 1.4];
  const head = `<thead><tr><th>Steps (M)</th>${RUNS.curves.map(c => `<th>${SHORT[c.key]}</th>`).join("")}</tr></thead>`;
  const body = stops.map(s => `<tr><td>${s}</td>${RUNS.curves.map(c => { const v = at(c, s); return `<td>${v == null ? "n/a" : Math.round(v * 100) + "%"}</td>`; }).join("")}</tr>`).join("") +
    `<tr><td>end of run</td>${RUNS.curves.map(c => { const l = c.points[c.points.length - 1]; return `<td>${Math.round(l[1] * 100)}% at ${l[0].toFixed(1)}M</td>`; }).join("")}</tr>`;
  $("#lines-table").innerHTML = head + `<tbody>${body}</tbody>`;
  toggle("#lines-toggle", "#lines", "#lines-table", ["#lines-legend"]);
}

boot();
