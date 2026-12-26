(function(){
"use strict";
const D = window.DATA;
const $ = (s, r=document) => r.querySelector(s);
const $$ = (s, r=document) => [...r.querySelectorAll(s)];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ───────── theme ───────── */
(function(){
  let saved = null; try { saved = localStorage.getItem("etj-theme"); } catch(e){}
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme === "dark" ||
      (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("etj-theme", next); } catch(e){}
  });
})();

/* ───────── reveal-on-scroll helper ───────── */
function onVisible(node, fn){
  if (!("IntersectionObserver" in window)) { fn(); return; }
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting){ fn(); io.disconnect(); } }), {threshold:.25});
  io.observe(node);
}

/* ───────── count-up stats ───────── */
$$("[data-count]").forEach(n => {
  const to = parseFloat(n.dataset.count), dec = +n.dataset.dec || 0, pre = n.dataset.prefix || "";
  const set = v => n.textContent = pre + v.toFixed(dec);
  set(reduce ? to : 0);
  onVisible(n, () => {
    if (reduce) return;
    const t0 = performance.now(), dur = 1300;
    (function tick(t){ const p = Math.min(1,(t-t0)/dur), e = 1-Math.pow(1-p,3); set(to*e); if (p<1) requestAnimationFrame(tick); })(t0);
  });
});

/* ───────── method flow ───────── */
onVisible($("#flow"), () => $("#flow").classList.add("in"));

/* ───────── paired bars (A vs B) ───────── */
function pairBars(host, rows, names, colors){
  host.appendChild(el("div","vs-legend",
    `<span><i class="sw" style="background:${css(colors[0])}"></i>${names[0]}</span><span><i class="sw" style="background:${css(colors[1])}"></i>${names[1]}</span><span class="dirkey"><b class="dir up">↑</b> higher is better · <b class="dir dn">↓</b> lower is better</span>`));
  const fills = [];
  rows.forEach(r => {
    const dec = r.fmt != null ? r.fmt : 1, suf = r.pct ? "%" : "";
    const row = el("div","vrow");
    row.appendChild(el("div","vlabel", `${r.l} <span class="dir ${r.low ? "dn" : "up"}" title="${r.low ? "lower is better" : "higher is better"}">${r.low ? "↓" : "↑"}</span><small>${r.s || ""}</small>`));
    const bars = el("div","bars");
    [[r.a,colors[0]],[r.b,colors[1]]].forEach(([v,c]) => {
      const b = el("div","bar");
      b.innerHTML = `<div class="tr"><div class="fill" style="background:var(${c})"></div></div><span class="val">${v.toFixed(dec)}${suf}</span>`;
      fills.push([$(".fill", b), Math.max(2, v / r.max * 100)]);
      bars.appendChild(b);
    });
    row.appendChild(bars); host.appendChild(row);
  });
  onVisible(host, () => requestAnimationFrame(() => fills.forEach(([f,w]) => f.style.width = w + "%")));
}
pairBars($("#vsbars"), D.vsBert, ["BERT","Energy T-JEPA"], ["--bert","--energy"]);
pairBars($("#vsmse"), D.vsMse, ["T-JEPA MSE top-k","Energy T-JEPA"], ["--mse","--energy"]);

/* ───────── ambiguity chart (SE vs Energy) ───────── */
(function(){
  const host = $("#chAmb");
  pairBars(host, D.amb.groups.map(g => ({l:g.l, s:(g.s?g.s+" · ":"")+"Δ "+((g.b-g.a>=0?"+":"−")+Math.abs(g.b-g.a).toFixed(1)), a:g.a, b:g.b, max:60})),
           ["Squared error","Energy score"], ["--mse","--energy"]);
})();

/* ───────── dumbbell chart ───────── */
function dumbbell(host, rows, lo, hi, keyA, keyB){
  host.appendChild(el("div","dkey",`<span>● ${keyA}</span><span>● ${keyB}</span>`));
  const items = [];
  rows.forEach(r => {
    const d = el("div","dumb");
    d.appendChild(el("div",null,r.n));
    const tr = el("div","track");
    const seg = el("i","seg-l"), pa = el("i","pt"), pb = el("i","pt");
    pa.innerHTML = `<span>${r.f.toFixed(1)}</span>`; pb.innerHTML = `<span>${r.t.toFixed(1)}</span>`;
    pa.style.background = "var(--bert)"; pb.style.background = `var(${r.c})`;
    pa.style.opacity = ".75"; pa.style.left = pb.style.left = lo + "%"; seg.style.left = lo + "%"; seg.style.width = "0";
    tr.append(seg, pa, pb); d.appendChild(tr); host.appendChild(d);
    items.push([r, seg, pa, pb]);
  });
  const pos = v => ((v - lo) / (hi - lo) * 100);
  onVisible(host, () => requestAnimationFrame(() => items.forEach(([r, seg, pa, pb]) => {
    const x1 = pos(r.f), x2 = pos(r.t);
    pa.style.left = x1 + "%"; pb.style.left = x2 + "%";
    seg.style.left = Math.min(x1, x2) + "%"; seg.style.width = Math.abs(x2 - x1) + "%";
    seg.style.background = `var(${r.c})`;
  })));
}
// frozen -> fine-tuned: scale 55..75
dumbbell($("#chFT"), D.ft.map(r => ({n:r.n, c:r.c, f:r.f, t:r.t})), 55, 75, "Frozen encoder, linear head", "Fully fine-tuned");
// STS-B: layer 11 -> 12
dumbbell($("#chSTS"), D.sts, 25, 66, "Layer 11", "Layer 12 (last)");

/* ───────── single-series bars ───────── */
function simpleBars(host, items, max, dec, suf){
  const fills = [];
  items.forEach(it => {
    const b = el("div","bar");
    b.innerHTML = `<span class="nm" style="min-width:8.8em">${it.n}</span><div class="tr"><div class="fill" style="background:var(${it.c})"></div></div><span class="val">${it.v.toFixed(dec)}${suf||""}</span>`;
    fills.push([$(".fill", b), Math.max(1.5, it.v / max * 100)]);
    host.appendChild(b);
  });
  onVisible(host, () => requestAnimationFrame(() => fills.forEach(([f,w]) => f.style.width = w + "%")));
}
simpleBars($("#chAni"), D.ani, 1, 2);
simpleBars($("#chHub"), D.hub, 25, 1, "%");

/* ───────── platonic (two vision encoders) ───────── */
(function(){
  const host = $("#chPlat");
  [["DINOv2 ViT-B","d"],["CLIP ViT-L","c2"]].forEach(([title,key]) => {
    host.appendChild(el("h4",null,`${title} <span class="muted">· WIT-1024, mutual 10-NN</span>`));
    const box = el("div","chart"); host.appendChild(box);
    simpleBars(box, D.plat.models.map(m => ({n:m.n, c:m.c, v:m[key]})), 0.1, 3);
  });
})();

/* ───────── GLUE over epochs (line chart, SVG) ───────── */
(function(){
  const host = $("#chGLUE"), W = 560, H = 230, pl = 44, pr = 90, pt = 16, pb = 34;
  const lo = 62, hi = 68, x = i => pl + i * (W - pl - pr) / 2, y = v => pt + (hi - v) / (hi - lo) * (H - pt - pb);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="GLUE average over epochs for BERT and T-JEPA MSE top-k">`;
  for (let v = 62; v <= 68; v += 2) s += `<line x1="${pl}" x2="${W-pr+20}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${pl-8}" y="${y(v)+4}" text-anchor="end" font-size="11" fill="var(--muted)">${v}</text>`;
  D.glue.epochs.forEach((e,i) => s += `<text x="${x(i)}" y="${H-10}" text-anchor="middle" font-size="11" fill="var(--muted)">epoch ${e}</text>`);
  D.glue.series.forEach(se => {
    const pts = se.v.map((v,i) => `${x(i)},${y(v)}`).join(" ");
    s += `<polyline points="${pts}" fill="none" stroke="var(${se.c})" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" class="ln" style="stroke-dasharray:600;stroke-dashoffset:600;transition:stroke-dashoffset 1.4s ease"/>`;
    se.v.forEach((v,i) => s += `<circle cx="${x(i)}" cy="${y(v)}" r="4.5" fill="var(${se.c})"/><text x="${x(i)}" y="${y(v)-9}" text-anchor="middle" font-size="11" font-weight="700" fill="var(--ink)">${v}</text>`);
    s += `<text x="${x(2)+14}" y="${y(se.v[2])+4}" font-size="12" fill="var(${se.c})" font-weight="700">${se.n}</text>`;
  });
  host.innerHTML = s + "</svg>";
  onVisible(host, () => $$(".ln", host).forEach(l => l.style.strokeDashoffset = 0));
})();

/* ───────── tables ───────── */
function numCell(v, dec=1){ return typeof v === "number" ? v.toFixed(dec) : v; }

(function mainTable(){
  const t = $("#main"), cols = D.cols;
  let sortCol = null, asc = false;
  function best(rows){
    const b = cols.map((_, j) => {
      const vals = rows.filter(r => r.t !== "ref").map(r => r.v[j]).sort((a,b) => b - a);
      return [vals[0], vals.find(v => v < vals[0])];
    });
    return b;
  }
  function render(){
    const only = $("#onlyKey").checked;
    let rows = D.main.filter(r => !(only && r.t === "weak"));
    const b = best(D.main.filter(r => !(only && r.t === "weak")));
    if (sortCol != null) rows = [...rows].sort((p,q) => (asc?1:-1) * (p.v[sortCol] - q.v[sortCol]));
    t.innerHTML = "";
    const thead = el("thead"), tr = el("tr");
    tr.appendChild(el("th",null,"Method"));
    cols.forEach((c,j) => { const th = el("th", sortCol === j ? "sorted" + (asc?" asc":"") : "", c); th.onclick = () => { asc = sortCol === j ? !asc : false; sortCol = j; render(); }; tr.appendChild(th); });
    thead.appendChild(tr); t.appendChild(thead);
    const tb = el("tbody");
    rows.forEach(r => {
      const row = el("tr", r.t === "ours" ? "ours" : r.t === "ref" ? "ref" : "");
      row.appendChild(el("td",null,r.n));
      r.v.forEach((v,j) => {
        const td = el("td", v === b[j][0] && r.t !== "ref" ? "best" : v === b[j][1] && r.t !== "ref" ? "second" : "", cols[j] === "MNLI" ? `${v.toFixed(1)}/${r.mm.toFixed(1)}` : v.toFixed(1));
        row.appendChild(td);
      });
      tb.appendChild(row);
    });
    t.appendChild(tb);
  }
  $("#onlyKey").addEventListener("change", render);
  render();
})();

function simpleTable(t, head, rows, bestCols, lowerBetter){
  const thead = el("thead"), tr = el("tr");
  head.forEach(h => tr.appendChild(el("th",null,h))); thead.appendChild(tr); t.appendChild(thead);
  const tb = el("tbody");
  rows.forEach(r => {
    const row = el("tr", /Energy/.test(r[0]) || /energy, K=16/.test(r[1]||"") ? "ours" : "");
    r.forEach((v,j) => {
      let cls = "";
      if (bestCols.includes(j)) { const vals = rows.map(x => x[j]).filter(x => typeof x === "number"); if (v === Math.max(...vals)) cls = "best"; }
      row.appendChild(el("td", cls, numCell(v)));
    });
    tb.appendChild(row);
  });
  t.appendChild(tb);
}
simpleTable($("#tZS"), D.zs.head, D.zs.rows, [1,2,3,4,5,6,7,8]);
simpleTable($("#tAbl"), D.abl.head, D.abl.rows, [2,3]);
simpleTable($("#tScale"), D.scale.trend.head, D.scale.trend.rows, [1,2,3,4,5,6,7,8,9]);
simpleTable($("#tScaleEp"), D.scale.epochs.head, D.scale.epochs.rows, [2,3,4,5,6,8,9]);

/* ───────── tabs ───────── */
$$("#tabs button").forEach(b => b.addEventListener("click", () => {
  $$("#tabs button").forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-selected", x === b); });
  $$(".pane").forEach(p => p.classList.toggle("on", p.id === "p-" + b.dataset.t));
}));

/* ───────── qualitative predictions ───────── */
(function(){
  const sel = $("#qSel"), out = $("#qOut");
  function show(i){
    const q = D.qual[i];
    $$("button", sel).forEach((b,j) => b.classList.toggle("on", i === j));
    const ctx = q.ctx.replace("[MASK]", "<mark>[MASK]</mark>");
    const oracle = q.oracle.map((w,k) => `<div class="w"><b>${w}</b><i style="width:${100 - k*14}%;background:var(--target)"></i></div>`).join("");
    const mse = q.mse.map(([w,c]) => `<div class="w"><b>${w}</b><i style="width:${(c-.8)/.2*100}%;background:var(--mse)"></i><span>${c.toFixed(2)}</span></div>`).join("");
    const en = q.en.map(([w,s]) => `<div class="w"><b>${w}</b><i style="width:${s/35*100}%"></i><span>${s}%</span></div>`).join("");
    out.innerHTML = `<div class="ctx">${ctx}</div><div class="qcols">
      <div class="qcol"><h5>Oracle MLM, top 5</h5>${oracle}</div>
      <div class="qcol"><h5>T-JEPA MSE top-k · 3 nearest (cosine)</h5>${mse}${q.mseNote ? `<p class="small muted">${q.mseNote}</p>` : ""}</div>
      <div class="qcol"><h5>Energy T-JEPA · share of 1,000 samples</h5>${en}</div></div>`;
  }
  D.qual.forEach((q,i) => { const b = el("button", null, q.tab); b.onclick = () => show(i); sel.appendChild(b); });
  show(0);
})();

/* ───────── coverage dots ───────── */
$$(".dots").forEach(host => {
  const f = +host.dataset.frac * 8;
  const dots = Array.from({length:8}, (_, i) => { const d = el("i"); d.appendChild(el("s")); host.appendChild(d); return d.firstChild; });
  onVisible(host, () => requestAnimationFrame(() => dots.forEach((s, i) => { s.style.transitionDelay = i*.12 + "s"; s.style.width = Math.max(0, Math.min(1, f - i))*100 + "%"; })));
});

/* ───────── bibtex copy ───────── */
$("#copyBib").addEventListener("click", function(){
  const txt = $(".bib code").textContent;
  (navigator.clipboard ? navigator.clipboard.writeText(txt) : Promise.reject()).then(() => this.textContent = "Copied", () => { const r = document.createRange(); r.selectNodeContents($(".bib code")); getSelection().removeAllRanges(); getSelection().addRange(r); });
});


/* ───────── anisotropy: cones that open ───────── */
(function(){
  const host = $("#cones"); if (!host) return;
  const N = 380, TILT = -0.42;
  function rng(seed){ return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }
  const r = rng(7), z = Array.from({length:N}, () => { let u = 0; for (let i = 0; i < 6; i++) u += r(); return (u - 3) / .7071; }); // ~N(0,1)
  const ph = Array.from({length:N}, () => r() * Math.PI * 2);
  const panels = D.cones.map(m => {
    const box = el("div", "cone" + (m.cone ? " bad" : ""));
    box.innerHTML = `<canvas width="360" height="330"></canvas><span class="tag ${m.cone?"cone-yes":"cone-no"}">${m.cone?"narrow cone":"spread out"}</span>
      <h5>${m.n}</h5><div class="bd">${m.sub}<br>median angle <b>${m.med}°</b> · anisotropy <b>${m.ani.toFixed(2)}</b><br>zero-shot STS-B <b>${m.sts.toFixed(1)}</b>${m.note?`<br>${m.note}`:""}</div>`;
    host.appendChild(box);
    return {m, cv: $("canvas", box), ctx: $("canvas", box).getContext("2d")};
  });
  let open = 0, target = 0, t0 = 0, yaw = 0, visible = false, auto = false;
  const slider = $("#coneSlider"), out = $("#coneOut");
  const ease = p => 1 - Math.pow(1 - p, 3);

  function frame(P, yaw){
    const {m, cv, ctx} = P, W = cv.width, H = cv.height, cx = W/2, cy = H*.86, L = H*.74;
    const dk = getComputedStyle(document.documentElement).getPropertyValue("--bg").trim() === "#0d1117", bg = css("--card"), ink = dk ? "232,237,245" : "15,23,42";
    ctx.clearRect(0,0,W,H); ctx.fillStyle = bg; ctx.fillRect(0,0,W,H);
    const med = m.med * Math.PI/180 * open;
    const cT = Math.cos(TILT), sT = Math.sin(TILT);
    const proj = (x,y,zz) => { // axis = y (up), tilt about x
      const y2 = y*cT - zz*sT, z2 = y*sT + zz*cT; return [cx + x*L*.9, cy - y2*L, z2];
    };
    // axis
    ctx.strokeStyle = `rgba(${ink},.25)`; ctx.lineWidth = 1; ctx.setLineDash([3,4]);
    const a0 = proj(0,0,0), a1 = proj(0,1.08,0); ctx.beginPath(); ctx.moveTo(a0[0],a0[1]); ctx.lineTo(a1[0],a1[1]); ctx.stroke(); ctx.setLineDash([]);
    // median ring
    ctx.strokeStyle = `rgba(${ink},.55)`; ctx.lineWidth = 1.4; ctx.beginPath();
    for (let k = 0; k <= 64; k++){ const f = k/64*Math.PI*2, th = med; const p = proj(Math.sin(th)*Math.cos(f+yaw), Math.cos(th), Math.sin(th)*Math.sin(f+yaw)); k ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1]); }
    ctx.stroke();
    // rays, back to front
    const rays = [];
    for (let i = 0; i < N; i++){
      let th = Math.min(Math.PI*.97, m.med*Math.PI/180 * Math.exp(.5*z[i])) * open;
      const f = ph[i] + yaw, p = proj(Math.sin(th)*Math.cos(f), Math.cos(th), Math.sin(th)*Math.sin(f));
      rays.push([p[0],p[1],p[2],th]);
    }
    rays.sort((a,b) => a[2]-b[2]);
    rays.forEach(([x,y,d,th]) => {
      const t = Math.min(1, th/1.9), hue = 226 - t*52, sat = 85 - t*8, lit = dk ? 66 + t*6 : 31 + t*20;   // bundled = deep blue, spread = teal (analogous hues)
      ctx.strokeStyle = `hsla(${hue},${sat}%,${lit}%,${.20 + .22*(d+1)/2})`; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(x, y); ctx.stroke();
      ctx.fillStyle = `hsla(${hue},${sat}%,${lit}%,${.6 + .35*(d+1)/2})`; ctx.fillRect(x-1.4, y-1.4, 2.8, 2.8);
    });
    ctx.fillStyle = `rgb(${ink})`; ctx.beginPath(); ctx.arc(a0[0], a0[1], 3, 0, 6.3); ctx.fill();
    ctx.fillStyle = `rgba(${ink},.6)`; ctx.font = "11px monospace"; ctx.textAlign = "left";
    ctx.fillText("mean direction ↑", a1[0] + 6, a1[1] + 4);
  }
  function loop(t){
    if (visible){
      if (auto){ const p = Math.min(1, (t - t0) / 4200); open = reduce ? 1 : ease(p); if (p >= 1) auto = false; slider.value = Math.round(open*100); out.textContent = slider.value + "%"; }
      yaw += reduce ? 0 : .006;
      panels.forEach(P => frame(P, yaw));
    }
    requestAnimationFrame(loop);
  }
  slider.addEventListener("input", () => { auto = false; open = slider.value / 100; out.textContent = slider.value + "%"; });
  $("#coneReplay").addEventListener("click", () => { open = 0; slider.value = 0; t0 = performance.now(); auto = true; });
  const sec = $("#anisotropy");
  if ("IntersectionObserver" in window){
    new IntersectionObserver(es => es.forEach(e => {
      const was = visible; visible = e.isIntersecting;
      if (visible && !was && open === 0 && !auto) { t0 = performance.now() + 500; auto = true; }
    }), {threshold:.2}).observe(sec);
  } else { visible = true; open = 1; }
  panels.forEach(P => frame(P, 0));
  requestAnimationFrame(loop);
})();

/* ───────── images: I-JEPA multi-block masking on a real photo ───────── */
(function(){
  const cv = $("#imgCv"); if (!cv) return;
  const ctx = cv.getContext("2d"), W = cv.width, S = D.img.settings, GRID = 14, CELL = W / GRID;
  const SCALES = [[.15,.20],[.25,.30],[.35,.40]];           // pred_mask_scale of the three settings
  const CFG = {npred:4, enc_scale:[.85,1.0], aspect:[.75,1.5], min_keep:10};
  const photo = new Image(); photo.src = "static/cat.jpg";
  let cur = 0, auto = true, timer = null, seed = 0, mask = null;
  const sel = $("#blockSel");
  S.forEach((s,i) => { const b = el("button", i === 0 ? "on" : "", s.label); b.onclick = () => { auto = false; clearInterval(timer); set(i); }; sel.appendChild(b); });

  /* port of MaskCollator (multiblock.py) */
  function mulberry(a){ return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  const pyRound = x => { const r = Math.round(x); return (Math.abs(x % 1) === .5 && r % 2) ? r - 1 : r; };   // Python rounds half to even
  function blockSize(rand, scale, ar){
    const maxKeep = Math.floor(GRID*GRID*(scale[0] + rand*(scale[1]-scale[0]))), a = ar[0] + rand*(ar[1]-ar[0]);
    let h = pyRound(Math.sqrt(maxKeep*a)), w = pyRound(Math.sqrt(maxKeep/a));
    while (h >= GRID) h--; while (w >= GRID) w--; return [h, w];
  }
  const randint = n => Math.floor(Math.random()*n);
  function blockMask(size, accept){
    const [h, w] = size; let tries = 0, timeout = 20, top, left, m;
    for (;;){
      top = randint(GRID - h); left = randint(GRID - w);
      m = new Uint8Array(GRID*GRID);
      for (let i = top; i < top+h; i++) for (let j = left; j < left+w; j++) m[i*GRID+j] = 1;
      if (accept){ const N = Math.max(accept.length - tries, 0); for (let k = 0; k < N; k++) for (let q = 0; q < m.length; q++) m[q] *= accept[k][q]; }
      if (m.reduce((a,b) => a+b, 0) > CFG.min_keep) break;
      if (--timeout === 0){ tries++; timeout = 20; }
    }
    const comp = new Uint8Array(GRID*GRID).fill(1);
    for (let i = top; i < top+h; i++) for (let j = left; j < left+w; j++) comp[i*GRID+j] = 0;
    return [m, comp, [top, left, h, w]];
  }
  function sample(scale){
    const g = mulberry(seed++);
    const pSize = blockSize(g(), scale, CFG.aspect), eSize = blockSize(g(), CFG.enc_scale, [1,1]);
    const preds = [], comps = [], boxes = [];
    for (let k = 0; k < CFG.npred; k++){ const [m, c, bx] = blockMask(pSize); preds.push(m); comps.push(c); boxes.push(bx); }
    const [enc] = blockMask(eSize, comps);                     // allow_overlap: false  ->  context avoids every target block
    const tgt = new Uint8Array(GRID*GRID); preds.forEach(m => m.forEach((v,i) => { if (v) tgt[i] = 1; }));
    return {pSize, eSize, enc, tgt, boxes};
  }

  function stats(){
    const n = a => a.reduce((s,v) => s+v, 0), N = GRID*GRID, m = mask;
    const hid = n(m.tgt), ctxN = n(m.enc);
    const one = m.pSize[0]*m.pSize[1], sc = SCALES[cur];
    $("#maskStats").innerHTML = [
      ["Target block", `${m.pSize[0]}×${m.pSize[1]} = ${one} patches (${(one/N*100).toFixed(1)}%)`],
      ["Scale range drawn from", `${sc[0]*100|0}–${sc[1]*100|0}% per block`],
      ["Hidden after 4 blocks", `${hid} patches (${(hid/N*100).toFixed(0)}%, blocks may overlap)`],
      ["Context kept", `${ctxN} patches (${(ctxN/N*100).toFixed(0)}%)`]
    ].map(([a,b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join("");
    $("#maskCode").innerHTML = CODE.replace("%LIVE%", `<span class="live"># live draw (seed ${seed-1}):  p_size = ${JSON.stringify(m.pSize)}, e_size = ${JSON.stringify(m.eSize)}, ` +
      `scale = (${sc[0]}, ${sc[1]}),  targets = ${hid}/${N} patches,  context = ${ctxN}/${N}</span>`);
  }
  const CODE = `# 224x224 image, patch 16  ->  14 x 14 patch grid; masks are drawn on patches
mask:  num_pred_masks: 4   pred_mask_scale: (lo, hi)   aspect_ratio: (0.75, 1.5)
       num_enc_masks: 1    enc_mask_scale: (0.85, 1.0) min_keep: 10   allow_overlap: false

def _sample_block_size(generator, scale, aspect_ratio_scale):
    _rand = torch.rand(1, generator=generator).item()
    mask_scale = min_s + _rand * (max_s - min_s)              # fraction of the image, per block
    max_keep   = int(height * width * mask_scale)             # patches in the block
    aspect_ratio = min_ar + _rand * (max_ar - min_ar)
    h = int(round(math.sqrt(max_keep * aspect_ratio)))
    w = int(round(math.sqrt(max_keep / aspect_ratio)))        # h * w ~= max_keep

p_size = _sample_block_size(g, pred_mask_scale, aspect_ratio)     # one size per batch
e_size = _sample_block_size(g, enc_mask_scale,  (1., 1.))         # square context block
for each image:
    targets = [random top-left corner for 4 blocks of p_size]     # blocks may overlap
    context = random e_size block, minus every target patch       # context never sees a target

%LIVE%`;

  function draw(){
    ctx.clearRect(0,0,W,W);
    if (photo.complete && photo.naturalWidth) ctx.drawImage(photo, 0, 0, W, W);
    else { ctx.fillStyle = "#888"; ctx.fillRect(0,0,W,W); }
    if (!mask) return;
    for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++){
      const q = i*GRID + j, x = j*CELL, y = i*CELL;
      if (mask.tgt[q]){ ctx.fillStyle = "#0e0e0e"; ctx.fillRect(x, y, CELL, CELL);
        ctx.strokeStyle = "rgba(190,210,255,.5)"; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(x, y+CELL); ctx.lineTo(x+CELL, y); ctx.moveTo(x, y+CELL*.5+CELL*.5-CELL*.5); ctx.lineTo(x+CELL*.5, y); ctx.moveTo(x+CELL*.5, y+CELL); ctx.lineTo(x+CELL, y+CELL*.5); ctx.stroke(); }
      else if (!mask.enc[q]){ ctx.fillStyle = "rgba(20,20,20,.58)"; ctx.fillRect(x, y, CELL, CELL); }
    }
    // patch grid + outlines of the 4 target blocks
    ctx.strokeStyle = "rgba(255,255,255,.22)"; ctx.lineWidth = 1; ctx.beginPath();
    for (let k = 1; k < GRID; k++){ ctx.moveTo(k*CELL, 0); ctx.lineTo(k*CELL, W); ctx.moveTo(0, k*CELL); ctx.lineTo(W, k*CELL); } ctx.stroke();
    ctx.strokeStyle = "#6f9bff"; ctx.lineWidth = 2.5;
    mask.boxes.forEach(([t,l,h,w]) => ctx.strokeRect(l*CELL+1, t*CELL+1, w*CELL-2, h*CELL-2));
  }
  photo.onload = draw;

  function resample(){ mask = sample(SCALES[cur]); stats(); draw(); }
  // the per-setting results
  (function table(){
    const t = $("#tImg"); t.innerHTML = "<thead><tr><th>Blocks</th><th>Objective</th><th>Linear</th><th>1% labels</th><th>k-NN</th><th>Δ linear</th></tr></thead>";
    const tb = el("tbody");
    S.forEach(s => {
      const rows = (s.l1 ? [["smooth ℓ1", s.l1]] : []).concat([["squared error", s.se], ["energy score", s.en]]);
      rows.forEach((r,i) => {
        const tr = el("tr", r[0] === "energy score" ? "ours" : "");
        tr.innerHTML = `<td>${i === 0 ? s.label + (s.sub ? ` <span class="muted">(${s.sub})</span>` : "") : ""}</td><td>${r[0]}</td><td>${r[1].lin.toFixed(1)}</td><td>${r[1].low.toFixed(1)}</td><td>${r[1].knn.toFixed(1)}</td><td>${r[0] === "energy score" ? (s.dLin >= 0 ? "+" : "−") + Math.abs(s.dLin).toFixed(1) : ""}</td>`;
        tb.appendChild(tr);
      });
    });
    t.appendChild(tb);
  })();
  const bars = $("#imgBars"); bars.innerHTML = "";
  const metrics = [["lin","Linear probe"],["low","1% of labels"],["knn","k-NN"]], fills = {};
  bars.appendChild(el("div","vs-legend",`<span><i class="sw" style="background:var(--mse)"></i>Squared error</span><span><i class="sw" style="background:var(--energy)"></i>Energy score</span>`));
  metrics.forEach(([k,l]) => {
    const row = el("div","vrow"); row.appendChild(el("div","vlabel",l + ' <span class="dir up" title="higher is better">↑</span>'));
    const bx = el("div","bars"); fills[k] = [];
    [["--mse","se"],["--energy","en"]].forEach(([c,who]) => {
      const b = el("div","bar"); b.innerHTML = `<div class="tr"><div class="fill" style="background:var(${c})"></div></div><span class="val">–</span>`;
      fills[k].push([$(".fill",b), $(".val",b), who]); bx.appendChild(b);
    });
    row.appendChild(bx); bars.appendChild(row);
  });
  let shown = 0;
  function set(i){
    cur = i; $$("button", sel).forEach((b,j) => b.classList.toggle("on", j === i));
    const s = S[i];
    metrics.forEach(([k]) => fills[k].forEach(([fl,v,who]) => { fl.style.width = (s[who][k] / 55 * 100) + "%"; v.textContent = s[who][k].toFixed(1); }));
    const big = $("#deltaBig"), from = shown, to = s.dLin, t0 = performance.now();
    big.classList.toggle("neg", to < 0);
    (function tick(t){ const p = Math.min(1, (t-t0)/700), v = from + (to-from)*(1-Math.pow(1-p,3)); big.textContent = (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(1); if (p < 1) requestAnimationFrame(tick); else shown = to; })(t0);
    $("#imgNote").textContent = i === 0 ? "At the default masking the energy score is slightly below squared error, the one setting where it does not help."
      : i === 1 ? "With larger blocks more of the image is open, and the energy score pulls ahead." : "From 25–30% to 35–40% hidden, squared error loses 13 points of linear top-1 and the energy score loses 6.5.";
    resample();
  }
  $("#resample").addEventListener("click", () => { auto = false; clearInterval(timer); resample(); });
  set(0);
  const sec = $("#images");
  if ("IntersectionObserver" in window && !reduce) new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting && auto && !timer){ timer = setInterval(() => { if (!auto){ clearInterval(timer); return; } set((cur+1) % S.length); }, 4200); }
    else if (!e.isIntersecting){ clearInterval(timer); timer = null; }
  }), {threshold:.3}).observe(sec);
})();

/* ───────── interactive centroid demo ───────── */
(function(){
  const cv = $("#cv"), ctx = cv.getContext("2d"), W = cv.width, H = cv.height, cx = W/2, cy = H/2 + 6, R = 185;
  // 40 masked contexts with plausible completions and relative likelihoods (illustrative, not model outputs)
  const CASES = [
    ["she drank a cup of [MASK], which is hot and smells good.", "coffee:4,tea:3,cocoa:2,milk:1"],
    ["we took a [MASK] to the airport this morning.", "taxi:3,flight:3,bus:2,car:2,cab:1"],
    ["she opened the [MASK] and let the cat in.", "door:5,window:3,gate:2"],
    ["the [MASK] barked at the mail carrier all afternoon.", "dog:6,puppy:2,hound:1,pup:1"],
    ["he plays [MASK] with his friends every weekend.", "football:3,chess:2,tennis:2,games:3,cards:1"],
    ["the [MASK] rose slowly over the quiet hills.", "sun:5,moon:3,mist:1"],
    ["i forgot to bring my [MASK] to the meeting.", "laptop:3,notes:3,phone:2,badge:1,wallet:1"],
    ["the chef added a pinch of [MASK] to the soup.", "salt:5,pepper:3,sugar:1,saffron:1"],
    ["they spent the summer by the [MASK].", "sea:4,lake:3,river:2,pool:1"],
    ["he parked the [MASK] outside the bakery.", "car:5,truck:2,van:2,bike:2"],
    ["the children built a [MASK] in the garden.", "fort:3,snowman:2,treehouse:2,den:1,sandcastle:1"],
    ["she wrote a long [MASK] to her grandmother.", "letter:6,email:3,poem:1,note:2"],
    ["the company will [MASK] its new phone next month.", "launch:5,release:3,unveil:2,ship:1"],
    ["we watched a [MASK] after dinner.", "movie:5,film:3,show:2,game:1,documentary:1"],
    ["the doctor told him to get more [MASK].", "sleep:4,rest:3,exercise:3,water:1"],
    ["a flock of [MASK] flew south for the winter.", "birds:5,geese:3,ducks:2,swallows:1"],
    ["she planted [MASK] along the garden fence.", "roses:3,flowers:4,tomatoes:2,herbs:1,tulips:2"],
    ["the museum is closed on [MASK].", "mondays:5,sundays:3,holidays:2,tuesdays:2"],
    ["he ordered a slice of [MASK] for dessert.", "cake:4,pie:3,cheesecake:2,tart:1"],
    ["the pilot announced a short [MASK].", "delay:5,stop:2,detour:1,turbulence:1"],
    ["i need to charge my [MASK] before we leave.", "phone:6,laptop:3,camera:1,car:1,watch:1"],
    ["the student handed in the [MASK] a day early.", "essay:4,homework:3,assignment:3,project:2"],
    ["thick [MASK] covered the whole valley at dawn.", "fog:4,snow:3,mist:3,clouds:2,frost:1"],
    ["they adopted a small [MASK] from the shelter.", "dog:4,kitten:3,puppy:3,cat:3,rabbit:1"],
    ["the singer lost her [MASK] halfway through the tour.", "voice:6,passport:1,guitar:1,band:1"],
    ["please turn off the [MASK] when you go out.", "lights:5,stove:2,fan:2,heater:1,tv:2"],
    ["the farmer sold his [MASK] at the local market.", "eggs:3,apples:2,vegetables:3,cheese:1,honey:1"],
    ["she tied her [MASK] before the race.", "shoes:5,hair:3,laces:3"],
    ["the old [MASK] creaked in the wind.", "door:3,gate:3,tree:2,sign:2,house:1"],
    ["he borrowed a [MASK] from the library.", "book:7,dvd:1,magazine:2"],
    ["we need more [MASK] to finish the bridge.", "steel:3,time:3,money:3,workers:2,concrete:2"],
    ["the baby finally fell [MASK].", "asleep:8,silent:1,ill:1"],
    ["the team celebrated their [MASK] all night.", "victory:5,win:4,title:2,promotion:1"],
    ["a strange [MASK] came from the basement.", "noise:5,smell:3,sound:4,light:1"],
    ["she poured the [MASK] into two glasses.", "wine:4,juice:3,water:3,milk:1,champagne:2"],
    ["the [MASK] was delayed by heavy rain.", "match:4,flight:3,train:3,concert:1,race:2"],
    ["he fixed the broken [MASK] with some glue.", "vase:3,chair:3,toy:2,cup:2,frame:1"],
    ["the scientist published her [MASK] last spring.", "findings:4,study:4,paper:3,book:2,results:2"],
    ["they hiked up the [MASK] before sunrise.", "mountain:5,hill:3,trail:3,volcano:1,ridge:1"],
    ["my neighbor is learning to play the [MASK].", "piano:4,guitar:4,violin:2,drums:2,flute:1"]
  ];
  // shuffled bag: every sentence appears exactly once per round, in random order, with no immediate repeat
  let bag = [];
  function nextCase(){
    if (!bag.length){
      bag = CASES.map((_,i) => i);
      for (let i = bag.length - 1; i > 0; i--){ const k = (Math.random()*(i+1))|0; [bag[i], bag[k]] = [bag[k], bag[i]]; }
      if (bag[bag.length-1] === caseIdx) bag.unshift(bag.pop());
    }
    return bag.pop();
  }
  let words, T, C, P, caseIdx = -1;
  function pickCase(i){
    if (i == null) i = nextCase();
    caseIdx = i; const [text, list] = CASES[i], pairs = list.split(",").map(x => x.split(":"));
    words = pairs.map(x => x[0]); P = pairs.map(x => +x[1]); const tot = P.reduce((a,b)=>a+b,0);
    // completions spread around the sphere, with a random rotation and a little jitter
    const turn = Math.random()*360, gap = 360 / words.length;
    const cs = {ctx: text, a: words.map((_,k) => turn + k*gap + (Math.random() - .5)*gap*.45)};
    T = cs.a.map(a => { a *= Math.PI/180; return {x: cx + R*Math.cos(a), y: cy + R*Math.sin(a)}; });
    C = {x: T.reduce((s,p,k)=>s+p.x*P[k]/tot,0), y: T.reduce((s,p,k)=>s+p.y*P[k]/tot,0)};
    $("#demoCtx").innerHTML = cs.ctx.replace("[MASK]","<mark>[MASK]</mark>") +
      `<small>${words.length} plausible completions · likelier ones drawn as targets more often (illustrative) · sentence ${i+1} of ${CASES.length}</small>`;
  }
  let obj = "mse", K = 8, beta = 1, playing = false, steps = 0, mse, samples, trails;
  const rnd = a => (Math.random()*2-1)*a;

  function reset(){
    steps = 0;
    const a = Math.random()*6.28; mse = {x: cx + R*.55*Math.cos(a), y: cy + R*.55*Math.sin(a)};
    samples = Array.from({length:K}, () => { const a = Math.random()*6.28, r = Math.random()*R*.18; return {x: cx + r*Math.cos(a), y: cy + r*Math.sin(a)}; });
    trails = samples.map(() => []); mtrail = [];
    draw(); readout();
  }
  let mtrail = [];
  function unit(dx, dy){ const d = Math.hypot(dx, dy) || 1e-6; return [dx/d, dy/d, d]; }
  function stepOnce(){
    let u = Math.random()*P.reduce((a,b)=>a+b,0), q = 0; while (q < P.length-1 && (u -= P[q]) > 0) q++;
    const y = T[q];
    if (obj === "mse"){
      mse.x += .025*(y.x - mse.x); mse.y += .025*(y.y - mse.y);
    } else {
      const sp = 3.2, nxt = samples.map((s,k) => {
        let [ux,uy,d] = unit(y.x - s.x, y.y - s.y);
        const wa = Math.pow(Math.max(d/R, .03), beta - 1);
        let gx = ux*wa, gy = uy*wa;
        if (K > 1){ let rx = 0, ry = 0;
          samples.forEach((o,j) => { if (j === k) return; const [vx,vy,e] = unit(s.x - o.x, s.y - o.y); const w = Math.pow(Math.max(e/R,.03), beta - 1); rx += vx*w; ry += vy*w; });
          gx += rx/K; gy += ry/K;   // 1/K normalisation: at beta = 2 the spread term cancels exactly, only the mean is scored
        }
        return {x: s.x + sp*gx, y: s.y + sp*gy};
      });
      // keep every sample inside the sphere: the optimum lies in the convex hull of the targets
      nxt.forEach(p => { const dx = p.x - cx, dy = p.y - cy, dd = Math.hypot(dx, dy); if (dd > R){ p.x = cx + dx/dd*R; p.y = cy + dy/dd*R; } });
      samples = nxt;
    }
    steps++;
  }
  function cov(pts){ return T.filter(t => pts.some(p => Math.hypot(p.x-t.x, p.y-t.y) < R*.17)).length; }
  function readout(){
    const pts = obj === "mse" ? [mse] : samples;
    const dc = Math.min(...pts.map(p => Math.hypot(p.x-C.x, p.y-C.y))) / R;
    const near = pts.reduce((s,p) => s + Math.min(...T.map(t => Math.hypot(p.x-t.x,p.y-t.y))), 0) / pts.length / R;
    $("#rCent").textContent = (obj === "mse" ? "" : "closest sample ") + dc.toFixed(2) + " R";
    $("#rCov").textContent = cov(pts) + " / " + T.length;
    $("#rNear").textContent = near.toFixed(2) + " R";
  }
  function dot(p, r, col, stroke){ ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 6.2832); ctx.fillStyle = col; ctx.fill(); if (stroke){ ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke(); } }
  function draw(){
    const bg = css("--card"), ink = css("--ink"), muted = css("--muted"), line = css("--line"), tg = css("--target"), ms = css("--mse"), en = css("--energy");
    ctx.clearRect(0,0,W,H); ctx.fillStyle = bg; ctx.fillRect(0,0,W,H);
    ctx.beginPath(); ctx.arc(cx, cy, R, 0, 6.2832); ctx.strokeStyle = line; ctx.lineWidth = 2; ctx.stroke();
    ctx.setLineDash([4,5]); ctx.strokeStyle = line; ctx.lineWidth = 1;
    T.forEach(t => { ctx.beginPath(); ctx.moveTo(C.x, C.y); ctx.lineTo(t.x, t.y); ctx.stroke(); });
    ctx.setLineDash([]);
    // centroid ring
    ctx.beginPath(); ctx.arc(C.x, C.y, 9, 0, 6.2832); ctx.strokeStyle = ink; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = muted; ctx.font = "600 12px sans-serif"; ctx.textAlign = "left"; ctx.fillText("centroid", C.x + 14, C.y + 4);
    // targets
    T.forEach((t,i) => {
      dot(t, 9, tg);
      ctx.fillStyle = ink; ctx.font = "600 14px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(words[i], t.x + (t.x < cx ? -4 : 4)*0, t.y + (t.y < cy ? -16 : 26));
    });
    // outputs
    if (obj === "mse"){
      mtrail.push({x:mse.x,y:mse.y}); if (mtrail.length > 80) mtrail.shift();
      mtrail.forEach((p,i) => { ctx.globalAlpha = i/mtrail.length*.35; dot(p, 3, ms); }); ctx.globalAlpha = 1;
      dot(mse, 10, ms, bg);
    } else {
      samples.forEach((s,k) => { const tr = trails[k] || (trails[k] = []); tr.push({x:s.x,y:s.y}); if (tr.length > 30) tr.shift();
        tr.forEach((p,i) => { ctx.globalAlpha = i/tr.length*.3; dot(p, 2.5, en); }); });
      ctx.globalAlpha = 1;
      samples.forEach(s => dot(s, 7, en, bg));
    }
    ctx.fillStyle = muted; ctx.font = "12px monospace"; ctx.textAlign = "left"; ctx.fillText("step " + steps, 14, H - 14);
  }
  let raf;
  function loop(){ if (!playing) return; for (let i = 0; i < 3; i++) stepOnce(); draw(); readout(); raf = requestAnimationFrame(loop); }
  function setPlay(p){ playing = p; $("#play").textContent = p ? "Pause" : "Train"; if (p){ cancelAnimationFrame(raf); loop(); } }
  function note(){
    const en = obj === "energy";
    $$(".ctl-en").forEach(n => n.hidden = !en);
    $("#pointNote").hidden = en;
    $("#demoNote").textContent = !en
      ? "Squared error has a unique minimizer, the mean of the completions. The output ends up between them, equally far from all, and matches none."
      : K === 1 ? "With K = 1 there is nothing to repel: the single sample is a point prediction again (at β = 1 it sits at the geometric median)."
      : beta >= 1.75 ? "As β → 2 the score only sees the mean of the samples: the spread terms cancel exactly (at β = 2 the score is the squared error of the sample mean), so nothing keeps the samples apart and the centroid reappears."
      : "The attraction term pulls each sample toward a target; the repulsion term pushes samples apart. They settle on distinct completions instead of the centroid. Raise β toward 2 and watch the repulsion lose its grip.";
  }
  $$(".seg button[data-obj]").forEach(b => b.addEventListener("click", () => {
    obj = b.dataset.obj; $$(".seg button[data-obj]").forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); });
    note(); reset();
  }));
  $("#k").addEventListener("input", e => { K = +e.target.value; $("#kOut").textContent = K; note(); reset(); });
  $("#beta").addEventListener("input", e => { beta = +e.target.value; $("#bOut").textContent = beta.toFixed(1); note(); reset(); });
  $("#play").addEventListener("click", () => setPlay(!playing));
  $("#newCase").addEventListener("click", () => { pickCase(); reset(); if (!playing) setPlay(true); });
  $("#reset").addEventListener("click", () => { setPlay(false); reset(); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", draw);
  $("#theme").addEventListener("click", () => setTimeout(draw, 30));
  pickCase(); note(); reset();
  onVisible(cv, () => { if (!reduce) setPlay(true); });
})();

/* ───────── progress bar, scrollspy, reveal ───────── */
(function(){
  const bar = $("#prog"), links = $$(".nav nav a"), secs = links.map(a => $(a.getAttribute("href"))).filter(Boolean);
  function onScroll(){
    const h = document.documentElement; bar.style.width = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight) * 100) + "%";
    let cur = null; secs.forEach(s => { if (s.getBoundingClientRect().top <= innerHeight * .45) cur = s.id; });
    links.forEach(a => a.classList.toggle("act", a.getAttribute("href") === "#" + cur));
  }
  addEventListener("scroll", onScroll, {passive:true}); onScroll();
  const targets = $$(".sec h2,.sec .lead,.bridge,.mult,.cov,.card,.fig,.table-wrap,.stat,.mod,.matrix,.verdict,.radar-wrap,.codebox,.cone");
  if (!("IntersectionObserver" in window) || reduce) return;
  targets.forEach(t => t.classList.add("rv"));
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting){ e.target.classList.add("in"); io.unobserve(e.target); } }), {threshold:.08});
  targets.forEach(t => io.observe(t));
})();

/* ───────── two-level matrix ───────── */
(function(){
  const host = $("#matrix"); if (!host) return;
  const cells = {}, V = $("#verdict");
  host.appendChild(el("div")); host.appendChild(el("div","mx-h","Objective: squared error")); host.appendChild(el("div","mx-h","Objective: energy score"));
  [["last","Target: last layer"],["top","Target: top-8 average"]].forEach(([t,l]) => {
    host.appendChild(el("div","mx-h",l));
    ["mse","en"].forEach(o => {
      const m = D.matrix.find(x => x.t === t && x.o === o), b = el("button","mx-c");
      b.innerHTML = `<span class="st ${m.state}">${{weak:"trains, weak",collapsed:"collapsed",centroid:"centroid at predictor",good:"distribution kept"}[m.state]}</span>
        <div class="nums"><span>${m.glue.toFixed(1)}<small>GLUE</small></span><span>${m.sq.toFixed(1)}<small>SQuAD F1</small></span><span>${m.gap}<small>gap</small></span></div>
        <div class="lab">spread of completions at the encoder: ${m.spread.toFixed(2)}</div><div class="sp"><i style="width:0"></i></div>`;
      b.onclick = () => show(m, b); host.appendChild(b); cells[t+o] = [m, b];
    });
  });
  function show(m, b){
    $$(".mx-c", host).forEach(x => x.classList.toggle("on", x === b));
    V.innerHTML = `<b>${m.name}</b>${m.say}`;
  }
  show(...cells.topen);
  onVisible(host, () => $$(".sp i", host).forEach((i,k) => { const m = Object.values(cells)[k][0]; i.style.width = (m.spread/.7*100) + "%"; }));
  V.insertAdjacentHTML("afterend", `<p class="note small" style="margin-top:10px">Naive T-JEPA (I-JEPA transferred unchanged, visible context and last-layer target): ${D.naive.say} GLUE ${D.naive.glue}, SQuAD F1 ${D.naive.sq}.</p>`);
})();

/* ───────── radar ───────── */
(function(){
  const host = $("#radar"); if (!host) return;
  const A = D.radar.axes, n = A.length, S = 520, c = S/2, R = 190, lo = 20, hi = 100, on = D.radar.models.map(() => true);
  const pt = (k, v, f=1) => { const a = -Math.PI/2 + k*2*Math.PI/n, r = (v-lo)/(hi-lo)*R*f; return [c + r*Math.cos(a), c + r*Math.sin(a)]; };
  function render(){
    let s = `<svg viewBox="0 0 ${S} ${S}" role="img" aria-label="Radar chart of per-task frozen linear probe scores">`;
    [40,60,80,100].forEach(v => { s += `<polygon points="${A.map((_,k) => pt(k,v).join(",")).join(" ")}" fill="none" stroke="var(--line)"/>`;
      s += `<text x="${c+4}" y="${c-(v-lo)/(hi-lo)*R-3}" font-size="10" fill="var(--muted)">${v}</text>`; });
    A.forEach((a,k) => { const [x,y] = pt(k,hi), [lx,ly] = pt(k,hi,1.13); s += `<line x1="${c}" y1="${c}" x2="${x}" y2="${y}" stroke="var(--line)"/><text x="${lx}" y="${ly+4}" text-anchor="middle" font-size="12" font-weight="600" fill="var(--ink)">${a}</text>`; });
    D.radar.models.forEach((m,i) => { if (!on[i]) return;
      const poly = m.v.map((v,k) => pt(k,v).join(",")).join(" "), e = m.n === "Energy T-JEPA";
      s += `<polygon points="${poly}" fill="var(${m.c})" fill-opacity="${e?.2:.07}" stroke="var(${m.c})" stroke-width="${e?3:2}" stroke-linejoin="round"/>`;
      m.v.forEach((v,k) => { const [x,y] = pt(k,v); s += `<circle cx="${x}" cy="${y}" r="3.4" fill="var(${m.c})"><title>${m.n} · ${A[k]}: ${v}</title></circle>`; }); });
    host.innerHTML = s + "</svg>";
  }
  const chips = $("#radarChips");
  D.radar.models.forEach((m,i) => { const b = el("button","chip-t",`<i style="background:var(${m.c})"></i>${m.n}`); b.onclick = () => { on[i] = !on[i]; b.classList.toggle("off", !on[i]); render(); }; chips.appendChild(b); });
  render();
})();

/* ───────── scorecard and Lean map ───────── */
(function(){
  const t = $("#score"); if (!t) return;
  const pill = v => `<span class="pill ${v === "n/a" ? "na" : v}">${v}</span>`;
  t.innerHTML = "<thead><tr>" + D.score.head.map(h => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
    D.score.rows.map(r => `<tr><td>${r[0]}</td><td>${pill(r[1])}</td><td>${pill(r[2])}</td><td>${r[3]}</td></tr>`).join("") + "</tbody>";
  const l = $("#tLean");
  l.innerHTML = "<thead><tr><th>Paper</th><th>Statement</th><th>Lean theorem</th></tr></thead><tbody>" +
    D.lean.map(r => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("") + "</tbody>";
})();

/* ───────── focus: dim every section except the one being read ───────── */
(function(){
  const secs = $$("main > section");
  let now = null, queued = false;
  function update(){
    queued = false;
    const h = document.documentElement, line = innerHeight * .45;
    let cur = secs[0];
    secs.forEach(s => { if (s.getBoundingClientRect().top <= line) cur = s; });
    if (h.scrollTop + innerHeight >= h.scrollHeight - 4) cur = secs[secs.length - 1];
    if (cur === now) return;
    now = cur;
    secs.forEach(s => s.classList.toggle("dim", s !== cur));
  }
  const queue = () => { if (!queued){ queued = true; requestAnimationFrame(update); } };
  addEventListener("scroll", queue, {passive:true}); addEventListener("resize", queue);
  update();
})();
})();
