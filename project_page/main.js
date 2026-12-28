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

/* ───────── JEPA primer: one training step, looped ───────── */
(function(){
  const svg = $("#jpSvg"); if (!svg) return;
  const NS = "http://www.w3.org/2000/svg";
  const STEPS = [
    ["Input", 1200, "An input split into pieces: image patches, words or video frames."],
    ["Mask", 1500, "Hide some pieces. Their positions become the targets."],
    ["Encode", 2200, "<b>Context encoder</b>: visible pieces → vectors. <b>Target encoder</b>: full input → target vectors."],
    ["Predict", 2400, "<b>Predictor</b>: context vectors → one predicted vector <b>ŝ</b> per hidden piece."],
    ["Compare", 2000, "<b>Loss</b>: distance between ŝ and target <b>s</b>, in embedding space. Usually squared error."],
    ["Update", 2600, "<b>Gradient</b> updates the predictor and context encoder. The target encoder gets none; it is an <b>EMA</b> copy."]
  ];
  const N = 4, S = 24, PITCH = 30, laneH = (N - 1)*PITCH + S;
  const TOP = 44, BOT = TOP + laneH + 42;
  const X = {tok:40, enc:96, encW:118, cv:246, pred:342, predW:118, pv:492, loss:618, lossW:172};
  const VW = 65;                                        // vector width: 5 cells
  const yc = (lane, i) => lane + i*PITCH + S/2;
  const LY = (TOP + laneH + BOT) / 2;
  const mk = (tag, at, parent) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; };
  const txt = (s, at, parent) => { const e = mk("text", at, parent); e.textContent = s; return e; };

  const defs = mk("defs", {});
  ["ag","ae","aa"].forEach(id => {
    const m = mk("marker", {id, viewBox:"0 0 10 10", refX:"8", refY:"5", markerWidth:"6", markerHeight:"6", orient:"auto-start-reverse"}, defs);
    mk("path", {d:"M0 0L10 5L0 10z", class:{ag:"lg-g", ae:"lg-e", aa:"lg-a"}[id]}, m);
  });
  const pat = mk("pattern", {id:"jpHatch", width:"6", height:"6", patternUnits:"userSpaceOnUse", patternTransform:"rotate(45)"}, defs);
  mk("line", {x1:"0", y1:"0", x2:"0", y2:"6", class:"hatch"}, pat);

  const hd = (s, x, y) => txt(s, {x, y, "text-anchor":"middle", class:"hd"});
  hd("visible", X.tok + S/2, TOP - 12); hd("full input", X.tok + S/2, BOT - 12);
  hd("context vectors", X.cv + VW/2, TOP - 12); hd("predicted ŝ", X.pv + VW/2, TOP - 12); hd("targets s", X.pv + VW/2, BOT - 12);

  const arrG = mk("g", {class:"arr"}), mid = lane => lane + laneH/2;
  [[TOP, X.tok + S + 4, X.enc - 4], [TOP, X.enc + X.encW + 2, X.cv - 6], [TOP, X.cv + VW + 4, X.pred - 4], [TOP, X.pred + X.predW + 2, X.pv - 6],
   [BOT, X.tok + S + 4, X.enc - 4], [BOT, X.enc + X.encW + 2, X.pv - 6]].forEach(([lane, a, b]) =>
    mk("path", {d:`M${a} ${mid(lane)} H${b}`, "marker-end":"url(#aa)"}, arrG));
  const links = mk("g", {class:"lk"});
  const pkG = mk("g", {});
  const pk = [...Array(10)].map(() => mk("circle", {r:"4.5", class:"pk", opacity:"0"}, pkG));

  const sub = ["₁","₂","₃","₄"];
  const tok = lane => [...Array(N)].map((_, i) => {
    const g = mk("g", {class:"tok"}), y = lane + i*PITCH;
    mk("rect", {x:X.tok, y, width:S, height:S, rx:"5"}, g);
    const h = mk("rect", {x:X.tok, y, width:S, height:S, rx:"5", class:"hz"}, g);
    return {g, h, t: txt("x" + sub[i], {x:X.tok + S/2, y:y + 16.5, "text-anchor":"middle"}, g)};
  });
  const tTop = tok(TOP), tBot = tok(BOT);

  const box = (cls, x, y, w, h, name, subl) => {
    const g = mk("g", {class:"box " + cls});
    mk("rect", {x, y, width:w, height:h, rx:"12"}, g);
    const L = name.split("\n");
    L.forEach((l, k) => txt(l, {x:x + w/2, y:y + h/2 - 2 + (k - (L.length-1)/2)*17, "text-anchor":"middle", class:"nm"}, g));
    subl.split("\n").forEach((l, k) => txt(l, {x:x + w/2, y:y + h/2 + 15 + (L.length-1)*8 + k*13, "text-anchor":"middle", class:"sb"}, g));
    return g;
  };
  const bCtx = box("b-ctx", X.enc, TOP - 6, X.encW, laneH + 12, "Context\nencoder", "trained");
  const bTgt = box("b-tgt", X.enc, BOT - 6, X.encW, laneH + 12, "Target\nencoder", "EMA, no gradient");
  const bPred = box("b-pred", X.pred, TOP - 6, X.predW, laneH + 12, "Predictor", "context + positions");
  const bLoss = mk("g", {class:"box b-loss"});
  mk("rect", {x:X.loss, y:LY - 50, width:X.lossW, height:100, rx:"12"}, bLoss);
  txt("Loss  D(ŝ, s)", {x:X.loss + X.lossW/2, y:LY - 26, "text-anchor":"middle", class:"nm"}, bLoss);
  const lossV = txt("–", {x:X.loss + X.lossW/2, y:LY + 4, "text-anchor":"middle", class:"lv"}, bLoss);
  mk("rect", {x:X.loss + 18, y:LY + 14, width:X.lossW - 36, height:7, rx:"3.5", class:"meter-bg"}, bLoss);
  const meter = mk("rect", {x:X.loss + 18, y:LY + 14, width:0, height:7, rx:"3.5", class:"meter"}, bLoss);
  const stepT = txt("", {x:X.loss + X.lossW/2, y:LY + 38, "text-anchor":"middle", class:"sb"}, bLoss);
  const sg = txt("⊘ stop-gradient", {x:(X.enc + X.encW + X.pv)/2, y:mid(BOT) - 7, "text-anchor":"middle", class:"hd"});

  const vec = (cls, x, lane) => [...Array(N)].map((_, i) => {
    const g = mk("g", {class:"vec " + cls}), y = yc(lane, i) - 8;
    const slot = mk("rect", {x:x - 3, y:y - 3, width:VW + 6, height:22, rx:"5", class:"slot"}, g);
    const cells = [...Array(5)].map((_, k) => mk("rect", {x:x + k*13.5, y, width:11, height:16, rx:"2.5", class:"c"}, g));
    return {g, slot, cells};
  });
  const vCtx = vec("v-ctx", X.cv, TOP), vPred = vec("v-pred", X.pv, TOP), vTgt = vec("v-tgt", X.pv, BOT);

  const gx = X.loss + X.lossW/2, gTop = 14;
  const grad = mk("path", {d:`M${gx} ${LY - 50} V${gTop} H${X.enc + X.encW/2} V${TOP - 10}`, class:"flow-g", "marker-end":"url(#ag)"});
  const grad2 = mk("path", {d:`M${X.pred + X.predW/2} ${gTop} V${TOP - 10}`, class:"flow-g", "marker-end":"url(#ag)"});
  const gLab = txt("gradient", {x:(X.pv + gx)/2 + 12, y:gTop - 4, "text-anchor":"middle", class:"lg lg-g"});
  const ema = mk("path", {d:`M${X.enc + X.encW/2} ${TOP + laneH + 7} V${BOT - 10}`, class:"flow-e", "marker-end":"url(#ae)"});
  const eLab = txt("EMA copy", {x:X.enc + X.encW/2 + 10, y:(TOP + laneH + BOT)/2 + 4, class:"lg lg-e"});
  svg.setAttribute("viewBox", `0 0 ${X.loss + X.lossW + 10} ${BOT + laneH + 10}`);

  // masks cycle through spans of one or two pieces
  const MASKS = [[2], [1,2], [3], [0,1], [1], [2,3]];
  let si = -1, mask = [], it = 0, mi = -1, loss = 1, t0 = 0, playing = !reduce, visible = true, raf = 0, cur = 0;
  const rnd = () => .25 + Math.random()*.75;
  function newInput(){
    mi = (mi + 1) % MASKS.length; mask = MASKS[mi];
    it = it >= 12 ? 1 : it + 1;
    loss = .12 + 1.05*Math.exp(-(it - 1)/3) + (Math.random() - .5)*.06;
    const ctx = [...Array(N)].map(() => [...Array(5)].map(rnd)), tgt = [...Array(N)].map(() => [...Array(5)].map(rnd));
    const pred = tgt.map(r => r.map(v => Math.min(1, Math.max(.12, v + (Math.random()*2 - 1)*.7*loss))));
    [[vCtx, ctx], [vPred, pred], [vTgt, tgt]].forEach(([V, A]) => V.forEach((v, i) => v.cells.forEach((c, k) => c.setAttribute("fill-opacity", A[i][k].toFixed(2)))));
    links.innerHTML = "";
    mask.forEach(i => [TOP, BOT].forEach(lane =>
      mk("path", {d:`M${X.pv + VW + 3} ${yc(lane, i)} C${X.loss - 26} ${yc(lane, i)} ${X.loss - 34} ${LY} ${X.loss} ${LY}`}, links)));
    stepT.textContent = `training step ${it}`;
  }
  const on = (e, b) => e.classList.toggle("on", b);
  const show = (e, v) => { e.classList.toggle("hide", v === 0); e.classList.toggle("dim", v === .5); };
  const E = x => x < .5 ? 2*x*x : 1 - Math.pow(-2*x + 2, 2)/2;
  function render(s, p){
    const m = i => mask.includes(i), after = (k, q) => s > k || (s === k && p >= q), masked = after(1, .25);
    tTop.forEach((t, i) => { const h = masked && m(i); t.g.classList.toggle("mk", h); show(t.h, h ? 1 : 0); show(t.t, h ? 0 : 1); });
    tBot.forEach((t, i) => { t.g.classList.toggle("tg", masked && m(i)); show(t.h, 0); });
    on(bCtx, s === 2 || s === 5); on(bTgt, s === 2); on(bPred, s === 3 || s === 5); on(bLoss, s === 4 || s === 5);
    vCtx.forEach((v, i) => { show(v.g, after(2, .62) ? 1 : 0); v.cells.forEach(c => c.style.display = m(i) ? "none" : ""); show(v.slot, m(i) ? 1 : 0); });
    vTgt.forEach((v, i) => { const sl = masked && m(i); show(v.g, after(2, .72) ? (m(i) ? 1 : .5) : sl ? 1 : 0); show(v.slot, sl ? 1 : 0);
      v.cells.forEach(c => c.style.opacity = after(2, .72) ? "" : 0); });
    vPred.forEach((v, i) => { const sl = masked && m(i); show(v.g, sl ? 1 : 0); show(v.slot, sl ? 1 : 0);
      v.cells.forEach(c => c.style.opacity = after(3, .9) ? "" : 0); });
    show(sg, after(2, .3) ? 1 : 0);
    show(links, after(4, 0) ? 1 : 0);
    if (after(4, .7)){ lossV.textContent = loss.toFixed(2); meter.setAttribute("width", Math.min(1, loss/1.2)*(X.lossW - 36)); }
    else { lossV.textContent = "–"; meter.setAttribute("width", 0); }
    const up = s === 5; [grad, grad2, ema].forEach(e => { show(e, up ? 1 : 0); e.classList.toggle("run", up && !reduce); }); show(gLab, up ? 1 : 0); show(eLab, up ? 1 : 0);
    const legs = [];
    if (s === 2 && p < .7){
      const q = E(p/.7);
      for (let i = 0; i < N; i++){
        if (!m(i)) legs.push(["p-ctx", X.tok + S, yc(TOP, i), X.cv + VW/2, yc(TOP, i), q]);
        legs.push(["p-tgt", X.tok + S, yc(BOT, i), X.pv + VW/2, yc(BOT, i), q]);
      }
    }
    if (s === 3 && p < .9){
      const cy = mid(TOP), cx = X.pred + X.predW/2;
      if (p < .45){ const q = E(p/.45); for (let i = 0; i < N; i++) if (!m(i)) legs.push(["p-ctx", X.cv + VW, yc(TOP, i), cx, cy, q]); }
      else { const q = E((p - .45)/.45); mask.forEach(i => legs.push(["p-pred", cx, cy, X.pv + VW/2, yc(TOP, i), q])); }
    }
    if (s === 4 && p < .7){
      const q = E(p/.7);
      mask.forEach(i => { legs.push(["p-pred", X.pv + VW + 3, yc(TOP, i), X.loss + 8, LY, q]); legs.push(["p-tgt", X.pv + VW + 3, yc(BOT, i), X.loss + 8, LY, q]); });
    }
    pk.forEach((c, k) => {
      const L = legs[k];
      if (!L || reduce){ c.setAttribute("opacity", 0); return; }
      const [cls, x0, y0, x1, y1, q] = L;
      c.setAttribute("class", "pk " + cls); c.setAttribute("cx", x0 + (x1 - x0)*q); c.setAttribute("cy", y0 + (y1 - y0)*q);
      c.setAttribute("opacity", q < .08 ? q/.08 : q > .92 ? (1 - q)/.08 : 1);
    });
    $$("#jpSteps button").forEach((b, k) => { b.classList.toggle("on", k === s); b.setAttribute("aria-selected", k === s); });
    if (s !== si){ $("#jpCap").innerHTML = STEPS[s][2]; si = s; }
  }

  const host = $("#jpSteps");
  STEPS.forEach(([name], k) => {
    const b = el("button", "", `<b>${k + 1}</b>${name}`); b.setAttribute("role", "tab");
    b.onclick = () => { setPlay(false); cur = k; render(k, 1); };
    host.appendChild(b);
  });
  function loop(t){
    if (!playing || !visible) return;
    let p = (t - t0) / STEPS[cur][1];
    if (p >= 1){ cur = (cur + 1) % STEPS.length; t0 = t; p = 0; if (cur === 0) newInput(); }
    render(cur, p); raf = requestAnimationFrame(loop);
  }
  function setPlay(v){
    playing = v; $("#jpPlay").textContent = v ? "Pause" : "Play";
    cancelAnimationFrame(raf);
    if (v){ t0 = performance.now(); raf = requestAnimationFrame(loop); }
  }
  $("#jpPlay").onclick = () => {
    if (!playing && cur === STEPS.length - 1){ cur = 0; newInput(); }
    setPlay(!playing);
  };
  newInput();
  if (reduce){ cur = STEPS.length - 1; render(cur, 1); $("#jpPlay").textContent = "Play"; }
  else render(0, 0);
  if ("IntersectionObserver" in window) new IntersectionObserver(es => es.forEach(e => {
    visible = e.isIntersecting;
    if (visible && playing){ cancelAnimationFrame(raf); t0 = performance.now(); raf = requestAnimationFrame(loop); }
  }), {threshold:.15}).observe(svg);
})();

/* ───────── method tabs ───────── */
(function(){
  const tabs = $$(".mtabs button"); if (!tabs.length) return;
  tabs.forEach(b => b.onclick = () => {
    tabs.forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-selected", x === b); });
    $$(".mpane").forEach(p => p.classList.toggle("on", p.id === b.dataset.tab));
  });
})();

/* ───────── Energy T-JEPA architecture, animated ───────── */
(function(){
  const svg = $("#arSvg"); if (!svg) return;
  const NS = "http://www.w3.org/2000/svg";
  const STEPS = [
    ["Mask", 1300, "Hide a span with <b>[MASK]</b>."],
    ["Encode", 1800, "<b>Context encoder</b> (BERT-base, 12 layers) reads the masked sentence."],
    ["Noise", 1600, "Draw <b>K</b> noise vectors <b>ε&nbsp;~&nbsp;N(0,&nbsp;I)</b>, one per sample."],
    ["Predict", 2100, "<b>Predictor</b> (4 layers) turns context + ε into <b>K samples</b> per masked token."],
    ["Target", 1800, "<b>Target encoder</b>, an EMA copy with no gradient, reads the full sentence."],
    ["Top-8 LN", 3000, "Take its <b>top 8 layers</b>, layer-norm each, average, layer-norm again: target <b>z*</b>."],
    ["Score", 3200, "<b>Energy score</b>: pull samples to z*, push them apart. Over training they cover the plausible words, not their centroid."],
    ["EMA", 1600, "Target encoder weights follow the context encoder by <b>EMA</b>."]
  ];
  const W = ["The","cat","sat","on","the","mat"], MASK = [2,3], TW = 62, TH = 20, TP = 23;
  const TT = 36, TB = 244, MT = 100, MB = 314;              // token columns; lane mid-lines
  const tyc = (y0, i) => y0 + i*TP + TH/2;
  const mk = (tag, at, parent) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); (parent || svg).appendChild(e); return e; };
  const txt = (s, at, parent) => { const e = mk("text", at, parent); e.textContent = s; return e; };
  const show = (e, v) => { e.classList.toggle("hide", v === 0); e.classList.toggle("dim", v === .5); };
  const E = x => x < .5 ? 2*x*x : 1 - Math.pow(-2*x + 2, 2)/2;
  const cl = x => Math.min(1, Math.max(0, x));

  const defs = mk("defs", {});
  ["be","ba"].forEach(id => {
    const m = mk("marker", {id, viewBox:"0 0 10 10", refX:"8", refY:"5", markerWidth:"6", markerHeight:"6", orient:"auto-start-reverse"}, defs);
    mk("path", {d:"M0 0L10 5L0 10z", class:{be:"lg-e", ba:"lg-a"}[id]}, m);
  });
  const hd = (s, x, y) => txt(s, {x, y, "text-anchor":"middle", class:"hd"});
  hd("masked input", 41, TT - 8); hd("full input", 41, TB - 8);

  // geometry of the top-8 → LN → mean → LN → z* pipeline
  const CH = {x:296, w:44, y0:250, p:17, h:13};             // 8 LN chips
  const chipY = j => CH.y0 + j*CH.p + CH.h/2;
  const MEAN = {x:368, w:48}, LNB = {x:428, w:38}, Z = {x:484, w:60};
  const ES = {x:650, y:80, w:240, h:270};

  // static wiring
  const arrG = mk("g", {class:"arr"});
  const arrow = d => mk("path", {d, "marker-end":"url(#ba)"}, arrG);
  arrow(`M74 ${MT} H89`); arrow(`M262 ${MT} H309`); arrow(`M470 ${MT} H501`); arrow(`M74 ${MB} H89`);
  arrow(`M${MEAN.x + MEAN.w} ${MB} H${LNB.x - 3}`); arrow(`M${LNB.x + LNB.w} ${MB} H${Z.x - 3}`);
  arrow(`M${Z.x + Z.w} ${MB} H${ES.x - 3}`); arrow(`M618 ${MT} H${ES.x - 3}`);
  txt("sg", {x:(Z.x + Z.w + ES.x)/2, y:MB - 7, "text-anchor":"middle", class:"lg lg-e"});
  const bus = mk("g", {class:"bus"});
  for (let j = 0; j < 8; j++){
    mk("path", {d:`M262 ${chipY(j)} H${CH.x}`}, bus);
    mk("path", {d:`M${CH.x + CH.w} ${chipY(j)} C${CH.x + CH.w + 16} ${chipY(j)} ${MEAN.x - 14} ${MB} ${MEAN.x} ${MB}`}, bus);
  }

  const pkG = mk("g", {});
  const pk = [...Array(12)].map(() => mk("circle", {r:"4.2", class:"pk", opacity:"0"}, pkG));

  // tokens
  const tok = y0 => W.map((w, i) => {
    const g = mk("g", {class:"tok"}), y = y0 + i*TP;
    mk("rect", {x:10, y, width:TW, height:TH, rx:"4"}, g);
    return {g, t: txt(w, {x:41, y:y + 14.5, "text-anchor":"middle"}, g)};
  });
  const tTop = tok(TT), tBot = tok(TB);

  // boxes
  const box = (cls, x, y, w, h, name) => {
    const g = mk("g", {class:"box " + cls});
    mk("rect", {x, y, width:w, height:h, rx:"12"}, g);
    if (name) txt(name, {x:x + w/2, y:y + 18, "text-anchor":"middle", class:"nm"}, g);
    return g;
  };
  const bars = (x0, y0, h, n, step, w, g, cls) => [...Array(n)].map((_, k) => mk("rect", {x:x0 + k*step, y:y0, width:w, height:h, rx:"2", class:"bar " + cls(k)}, g));
  const bCtx = box("b-ctx", 92, 28, 170, 144, "Context encoder");
  const ctxBars = bars(109, 50, 112, 12, 12, 8, bCtx, () => "lc");
  const bTgt = box("b-tgt", 92, 236, 170, 156, "Target encoder");
  const tgtBars = bars(109, 258, 124, 12, 12, 8, bTgt, k => k >= 4 ? "lt top" : "lt");
  const bPred = box("b-pred", 300, 28, 170, 144, "Predictor");
  const predBars = [mk("rect", {x:312, y:50, width:10, height:112, rx:"2", class:"bar lp"}, bPred),
    ...bars(372, 50, 112, 4, 16, 10, bPred, () => "lp"), mk("rect", {x:444, y:50, width:10, height:112, rx:"2", class:"bar lp"}, bPred)];
  const plus = mk("g", {class:"plus"}, bPred);
  mk("circle", {cx:347, cy:MT, r:"10"}, plus); txt("+", {x:347, y:MT + 5, "text-anchor":"middle"}, plus);
  const bEps = box("b-eps", 297, 184, 100, 26, ""); txt("ε ~ N(0, I)", {x:347, y:201, "text-anchor":"middle", class:"sb2"}, bEps);
  mk("path", {d:`M347 184 V${MT + 13}`, class:"arr-top", "marker-end":"url(#ba)"});

  // top-8 LN chips, mean, LN, z*
  hd("top-8", CH.x + CH.w/2, CH.y0 - 6);
  const chips = [...Array(8)].map((_, j) => {
    const g = mk("g", {class:"chip8"});
    mk("rect", {x:CH.x, y:CH.y0 + j*CH.p, width:CH.w, height:CH.h, rx:"3"}, g);
    txt("LN", {x:CH.x + CH.w/2, y:CH.y0 + j*CH.p + 10, "text-anchor":"middle"}, g);
    return g;
  });
  const bMean = box("b-tgt", MEAN.x, MB - 13, MEAN.w, 26, ""); txt("mean", {x:MEAN.x + MEAN.w/2, y:MB + 4, "text-anchor":"middle", class:"sb2"}, bMean);
  const bLN = box("b-tgt", LNB.x, MB - 13, LNB.w, 26, ""); txt("LN", {x:LNB.x + LNB.w/2, y:MB + 4, "text-anchor":"middle", class:"sb2"}, bLN);
  const zbox = mk("g", {class:"zbox"});
  mk("rect", {x:Z.x, y:MB - 19, width:Z.w, height:38, rx:"10"}, zbox); txt("z*", {x:Z.x + Z.w/2, y:MB + 6, "text-anchor":"middle", class:"nm"}, zbox);

  // K samples stack
  const cards = [0,1,2,3].map(k => {
    const g = mk("g", {class:"scard"});
    mk("rect", {x:505 + k*6, y:62 + k*6, width:94, height:58, rx:"9"}, g);
    return g;
  });
  txt("K samples", {x:570, y:98, "text-anchor":"middle", class:"nm"}, cards[3]);
  txt("ẑ₁ … ẑₖ", {x:570, y:114, "text-anchor":"middle", class:"sb2"}, cards[3]);

  // energy-score panel
  const bES = box("b-loss", ES.x, ES.y, ES.w, ES.h, "Energy score");
  txt("attract to z*, repel each other", {x:ES.x + ES.w/2, y:ES.y + 35, "text-anchor":"middle", class:"sb2"}, bES);
  const MODES = [["sat", 700, 190, true], ["lay", 832, 168], ["rested", 772, 296]];
  const cen = {x:(700 + 832 + 772)/3, y:(190 + 168 + 296)/3};
  MODES.forEach(([w, x, y, isT]) => {
    mk("circle", {cx:x, cy:y, r:isT ? 7 : 5, class:isT ? "mode tgt" : "mode"}, bES);
    txt(isT ? w + " = z*" : w, {x:x + 12, y:y + 4, class:"sb2"}, bES);
  });
  mk("path", {d:`M${cen.x-5} ${cen.y-5}l10 10m0 -10l-10 10`, class:"cen"}, bES);
  txt("centroid", {x:cen.x + 9, y:cen.y + 4, class:"sb2 cen-l"}, bES);
  const seed = [[-.6,.5],[.7,-.4],[.2,.8],[-.8,-.3],[.5,.6],[-.3,-.9]];
  const ESD = seed.map(([a, b], k) => {
    const [, mx, my] = MODES[k % 3];
    return {sx: cen.x + a*7, sy: cen.y + b*7, ex: mx - 6 - Math.abs(a)*12, ey: my + b*12, c: mk("circle", {r:"5", class:"esd"}, bES), l: mk("line", {class:"att"}, bES)};
  });

  const ema = mk("path", {d:"M177 173 V231", class:"flow-e", "marker-end":"url(#be)"});
  const eLab = txt("EMA", {x:186, y:206, class:"lg lg-e"});

  let si = -1, t0 = 0, playing = !reduce, visible = true, raf = 0, cur = 0;
  function render(s, p){
    const after = (k, q) => s > k || (s === k && p >= q), m = i => MASK.includes(i);
    tTop.forEach((t, i) => { const h = after(0, .3) && m(i); t.g.classList.toggle("mk", h); t.t.textContent = h ? "[MASK]" : W[i]; });
    tBot.forEach((t, i) => t.g.classList.toggle("tg", after(0, .3) && m(i)));
    bCtx.classList.toggle("on", s === 1); bPred.classList.toggle("on", s === 2 || s === 3); bTgt.classList.toggle("on", s === 4 || s === 7);
    bEps.classList.toggle("on", s === 2); bES.classList.toggle("on", s === 6);
    bMean.classList.toggle("on", s === 5 && p > .6 && p < .85); bLN.classList.toggle("on", s === 5 && p > .75);
    ctxBars.forEach((b, k) => b.classList.toggle("on", s === 1 && p*1.15 > k/12));
    // target: every layer runs, then the top 8 light up one by one and hand their output to an LN chip
    tgtBars.forEach((b, k) => {
      const run = s === 4 && p*1.3 > k/12 + .3, pick = s === 5 && k >= 4 && p < .62 && p > (k - 4)*.045;
      b.classList.toggle("on", run || pick || s === 7);
      b.classList.toggle("pick", pick);
    });
    chips.forEach((c, j) => { const a = after(5, .08 + j*.045 + .12); show(c, a ? 1 : 0); c.classList.toggle("on", s === 5 && a && p < .7); });
    predBars.forEach((b, k) => b.classList.toggle("on", s === 3 && p*1.3 > k/6));
    plus.classList.toggle("on", s === 2 || s === 3);
    cards.forEach((c, k) => show(c, after(3, .2 + k*.18) ? 1 : 0));
    show(bus, after(5, .1) ? 1 : 0);
    show(zbox, after(5, .9) ? 1 : 0);
    const q = s === 6 ? E(cl((p - .3)/.6)) : after(6, 1) ? 1 : 0, vis = after(6, .25);
    ESD.forEach(d => {
      const x = d.sx + (d.ex - d.sx)*q, y = d.sy + (d.ey - d.sy)*q;
      d.c.setAttribute("cx", x); d.c.setAttribute("cy", y); show(d.c, vis ? 1 : 0);
      d.l.setAttribute("x1", x); d.l.setAttribute("y1", y); d.l.setAttribute("x2", MODES[0][1]); d.l.setAttribute("y2", MODES[0][2]);
      show(d.l, s === 6 && p > .3 && p < .75 ? 1 : 0);
    });
    show(ema, s === 7 ? 1 : 0); ema.classList.toggle("run", s === 7 && !reduce); show(eLab, s === 7 ? 1 : 0);

    const legs = [];
    if (s === 1 && p < .75){ const e = E(p/.75); W.forEach((_, i) => { if (!m(i)) legs.push(["p-ctx", 72, tyc(TT, i), 177, MT, e]); }); }
    if (s === 2 && p < .9){ for (let k = 0; k < 4; k++){ const e = (p - k*.15)/.4; if (e > 0 && e < 1) legs.push(["p-eps", 347, 197, 347, MT, E(e)]); } }
    if (s === 3 && p < .5) legs.push(["p-ctx", 262, MT, 347, MT, E(p/.5)]);
    if (s === 3 && p >= .3 && p < .9){ for (let k = 0; k < 4; k++){ const e = (p - .3 - k*.08)/.35; if (e > 0 && e < 1) legs.push(["p-pred", 454, MT, 540 + k*6, 88 + k*6, E(e)]); } }
    if (s === 4 && p < .55){ const e = E(p/.55); W.forEach((_, i) => legs.push(["p-tgt", 72, tyc(TB, i), 177, MB, e])); }
    if (s === 5){
      for (let j = 0; j < 8; j++){                      // top layer j+5 → its LN chip
        const e = (p - .08 - j*.045)/.14;
        if (e > 0 && e < 1){ const bx = 109 + (j + 4)*12 + 4; legs.push(["p-tgt", bx, 300, CH.x + CH.w/2, chipY(j), E(e)]); }
      }
      if (p > .58 && p < .78){ const e = E((p - .58)/.2); for (let j = 0; j < 8; j += 2) legs.push(["p-tgt", CH.x + CH.w, chipY(j), MEAN.x + MEAN.w/2, MB, e]); }
      if (p > .76 && p < .92){ const e = E((p - .76)/.16); legs.push(["p-tgt", MEAN.x + MEAN.w, MB, Z.x + Z.w/2, MB, e]); }
    }
    if (s === 6 && p < .3){ const e = E(p/.3); legs.push(["p-pred", 618, MT, cen.x, cen.y, e]); legs.push(["p-tgt", Z.x + Z.w, MB, MODES[0][1], MODES[0][2], e]); }
    pk.forEach((c, k) => {
      const L = legs[k];
      if (!L || reduce){ c.setAttribute("opacity", 0); return; }
      const [cls, x0, y0, x1, y1, e] = L;
      c.setAttribute("class", "pk " + cls); c.setAttribute("cx", x0 + (x1 - x0)*e); c.setAttribute("cy", y0 + (y1 - y0)*e);
      c.setAttribute("opacity", e < .08 ? e/.08 : e > .92 ? (1 - e)/.08 : 1);
    });
    $$("#arSteps button").forEach((b, k) => { b.classList.toggle("on", k === s); b.setAttribute("aria-selected", k === s); });
    if (s !== si){ $("#arCap").innerHTML = STEPS[s][2]; si = s; }
  }
  const host = $("#arSteps");
  STEPS.forEach(([name], k) => {
    const b = el("button", "", `<b>${k + 1}</b>${name}`); b.setAttribute("role", "tab");
    b.onclick = () => { setPlay(false); cur = k; render(k, 1); };
    host.appendChild(b);
  });
  function loop(t){
    if (!playing || !visible) return;
    let p = (t - t0) / STEPS[cur][1];
    if (p >= 1){ cur = (cur + 1) % STEPS.length; t0 = t; p = 0; }
    render(cur, p); raf = requestAnimationFrame(loop);
  }
  function setPlay(v){
    playing = v; $("#arPlay").textContent = v ? "Pause" : "Play";
    cancelAnimationFrame(raf);
    if (v){ t0 = performance.now(); raf = requestAnimationFrame(loop); }
  }
  $("#arPlay").onclick = () => { if (!playing && cur === STEPS.length - 1) cur = 0; setPlay(!playing); };
  if (reduce){ cur = 6; render(6, 1); $("#arPlay").textContent = "Play"; } else render(0, 0);
  if ("IntersectionObserver" in window) new IntersectionObserver(es => es.forEach(e => {
    visible = e.isIntersecting;
    if (visible && playing){ cancelAnimationFrame(raf); t0 = performance.now(); raf = requestAnimationFrame(loop); }
  }), {threshold:.15}).observe(svg);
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
