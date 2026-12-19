{
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = p => (p * 100).toFixed(1) + "%";
const CORR = {blur:"Blur", noise:"Noise", lowres:"Low-res", jpeg:"JPEG", dark:"Dark", occlude:"Occlusion"};
const ALIAS = {plane:"airplane", aeroplane:"airplane", aircraft:"airplane", automobile:"car", boat:"ship", ape:"monkey", puppy:"dog", kitten:"cat", lorry:"truck"};
const COLOR = {v2:"var(--v2)", v1:"var(--v1)", v0:"var(--v0)"};
const HEX = {v2:"#f2c14e", v1:"#6aa8ff", v0:"#e879a6"};

let info = null, items = [], cur = -1, seq = 0, busy = false;
const saved = JSON.parse(localStorage.getItem("bench2") || "{}");
const set = {models: saved.models || ["v2", "v1", "v0"], corruption: saved.corruption || "lowres", severity: 0};
const save = () => localStorage.setItem("bench2", JSON.stringify({models: set.models, corruption: set.corruption}));
const key = () => [...set.models].sort().join(",") + "|" + set.corruption;
const spec = id => info.models.find(m => m.id === id) || {name: id, arch: ""};
const arch = id => spec(id).arch.replace("ConvNeXt-Tiny", "ConvNeXt-T").replace(", ", " ").replace(" px", "");
const label = r => r.abstain ? "unknown" : r.class;
const lead = () => set.models[0];
const sweep = it => it && it.sw[key()];
const at = (it, s = set.severity) => sweep(it)?.levels[s];

function guessClass(name) {
  for (const t of name.toLowerCase().split(/[^a-z]+/).filter(Boolean))
    for (const w of [t, t.replace(/s$/, "")]) {
      if (info.classes.includes(w)) return w;
      if (ALIAS[w]) return ALIAS[w];
    }
  return "";
}

/* ---------------- motion ---------------- */
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const still = () => calm.matches || document.hidden;      // hidden pages get no animation frames, so jump to the end
const EASE = "cubic-bezier(.22,1,.36,1)";
const ease = t => 1 - Math.pow(1 - t, 4);
function tween(ms, step) {
  if (still()) { step(1); return () => {}; }
  const t0 = performance.now(); let id;
  const f = now => { const t = Math.min(1, Math.max(0, (now - t0) / ms)); step(ease(t)); if (t < 1) id = requestAnimationFrame(f); };
  id = requestAnimationFrame(f);
  return () => cancelAnimationFrame(id);
}
/* text without a figure, or a figure that counts from its previous value */
function say(el, text, none = false) { el._stop?.(); el._v = el._to = null; el.classList.toggle("none", none); el.textContent = text; }
function count(el, to, fmt) {
  el._fmt = fmt;
  if (el._to === to) { el.innerHTML = fmt(el._v); return; }
  el._stop?.(); el.classList.remove("none");
  const from = el._v ?? 0; el._to = to;
  el._stop = tween(600, t => { el._v = from + (to - from) * t; el.innerHTML = el._fmt(el._v); });
}
/* lists are rebuilt on every render, so an entrance resumes at the age of what it shows */
function enter(el, born, delay = 0, from = {opacity: 0, transform: "translateY(8px)"}) {
  const age = performance.now() - born, ms = 380;
  if (still() || !born || age > ms + delay) return;
  el.animate([from, {opacity: 1, transform: "none"}], {duration: ms, delay, easing: EASE, fill: "backwards"}).currentTime = age;
}
function glide(box, el) {
  if (!el || !el.offsetWidth) return;
  let g = box.querySelector(":scope > .glide"); const fresh = !g;
  if (fresh) { g = document.createElement("i"); g.className = "glide"; g.style.transition = "none"; box.prepend(g); }
  g.style.width = el.offsetWidth + "px"; g.style.height = el.offsetHeight + "px";
  g.style.transform = `translate(${el.offsetLeft}px,${el.offsetTop}px)`;
  if (fresh) { g.offsetWidth; g.style.transition = ""; }
}
function reglide() {
  glide($("nav.group"), $("nav .row.on"));
  for (const s of ["#corr", "#sevs"]) glide($(s), $(s).querySelector("[aria-checked=true]"));
}
addEventListener("resize", reglide);
document.fonts?.ready.then(reglide);

/* ---------------- boot ---------------- */
async function boot() {
  try { info = await (await fetch("/api/models")).json(); }
  catch { $("#sys").textContent = "Server not reachable"; $("#sys").className = "sys down"; return; }
  $("#sys").textContent = `${info.device.toUpperCase()}, torch ${info.torch.split("+")[0]}`;
  $("#sys").className = "sys up";
  const avail = info.models.filter(m => m.available).map(m => m.id);
  const order = info.models.map(m => m.id);
  set.models = set.models.filter(m => avail.includes(m)).sort((a, b) => order.indexOf(a) - order.indexOf(b));
  if (!set.models.length && avail.length) set.models = [avail[0]];
  if (!info.corruptions.includes(set.corruption)) set.corruption = info.corruptions[0];
  renderAll();
}

/* ---------------- sidebar ---------------- */
function renderModels() {
  $("#models").innerHTML = info.models.map(m => {
    const on = set.models.includes(m.id);
    return `<button type="button" class="row ${on ? "" : "off"} ${m.available ? "" : "na"}" data-m="${esc(m.id)}" aria-pressed="${on}"
      title="${esc(m.available ? m.summary : "Weights not installed: " + m.install)}" ${m.available ? "" : "disabled"}>
      <span class="dot" style="--c:${COLOR[m.id] || "var(--dim)"}"></span>${esc(m.name)} <span class="a">${esc(arch(m.id))}</span>
      <span class="n">${m.stl10_test.toFixed(2)}</span></button>`;
  }).join("");
}
$("#models").onclick = e => {
  const b = e.target.closest("button[data-m]"); if (!b || b.disabled) return;
  const id = b.dataset.m, order = info.models.map(m => m.id);
  if (set.models.includes(id)) { if (set.models.length > 1) set.models = set.models.filter(x => x !== id); }
  else set.models = [...set.models, id].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  save(); renderAll(); runAll();
};
$("#q").oninput = () => renderTable();

/* ---------------- adding images ---------------- */
function add(files) {
  const imgs = [...files].filter(f => f && f.type.startsWith("image/"));
  if (!imgs.length) return;
  for (const f of imgs) {
    const name = f.webkitRelativePath || f.name || "pasted image";
    items.push({id: ++seq, file: f, name, url: URL.createObjectURL(f), truth: guessClass(name), sw: {}, err: {}, born: performance.now() + Math.min(imgs.indexOf(f), 12) * 35, scored: 0});
  }
  cur = items.length - imgs.length;
  renderAll(); runAll();
}
$("#file").onchange = e => { add(e.target.files); e.target.value = ""; };
let depth = 0;
document.addEventListener("dragenter", e => { e.preventDefault(); depth++; $("#veil").hidden = false; });
document.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; $("#veil").hidden = true; } });
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("drop", e => { e.preventDefault(); depth = 0; $("#veil").hidden = true; add(e.dataTransfer.files); });
document.addEventListener("paste", e => add([...e.clipboardData.items].filter(i => i.kind === "file").map(i => i.getAsFile())));
$("#clear").onclick = () => { items.forEach(i => URL.revokeObjectURL(i.url)); items = []; cur = -1; renderAll(); };

function remove(i) { URL.revokeObjectURL(items[i].url); items.splice(i, 1); cur = Math.min(cur, items.length - 1); renderAll(); }
function select(i) { if (i < 0 || i >= items.length) return; cur = i; renderAll(); runAll(); }
document.addEventListener("keydown", e => {
  if (e.key === "/" && !e.target.closest("input,select")) { e.preventDefault(); $("#q").focus(); return; }
  if (e.target.closest("input,select,textarea")) return;
  if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); select(cur + 1); }
  if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); select(cur - 1); }
  if ((e.key === "Delete" || e.key === "Backspace") && cur >= 0) { e.preventDefault(); remove(cur); }
});

/* ---------------- running ---------------- */
async function runAll() {
  if (busy || !info) return;
  busy = true;
  try {
    for (;;) {
      const k = key();
      const next = [items[cur], ...items].find(it => it && !it.sw[k] && !it.err[k]);
      if (!next) break;
      const fd = new FormData();
      fd.append("file", next.file, next.name.split("/").pop());
      fd.append("models", set.models.join(","));
      fd.append("corruption", set.corruption);
      next.running = true; renderTable(); progress();
      try {
        const r = await fetch("/api/sweep", {method: "POST", body: fd});
        const j = await r.json();
        if (!r.ok) throw new Error(j.error || r.statusText);
        next.sw[k] = j; next.scored = performance.now();
      } catch (e) { next.err[k] = e.message || "Request failed"; }
      next.running = false;
      if (items.includes(next)) renderAll();
    }
  } finally { busy = false; progress(); }
}
function progress() {
  const k = key(), done = items.filter(it => it.sw[k] || it.err[k]).length;
  $("#prog").style.transform = `scaleX(${items.length ? Math.max(.04, done / items.length) : 0})`;
  $("#prog").classList.toggle("run", busy && done < items.length);
}

/* ---------------- rendering ---------------- */
function renderAll() {
  if (!info) return;
  renderModels(); renderTitle(); renderStats(); renderChart(); renderProbs(); renderTable();
  $("#nimg").textContent = items.length;
  ["#csv", "#json", "#clear"].forEach(s => $(s).disabled = !items.length);
}

let titled = "";
function renderTitle() {
  const it = items[cur], t = it ? it.id : "";
  if (titled !== t) { titled = t; if (!still()) $("#title").animate([{opacity: 0, transform: "translateY(8px)"}, {opacity: 1, transform: "none"}], {duration: 380, easing: EASE}); }
  if (!it) { $("#title").innerHTML = `Drop an image <span>to compare the models</span>`; return; }
  const sw = sweep(it);
  const right = set.severity ? `${CORR[set.corruption]} ${set.severity}` : sw ? `${sw.width} × ${sw.height}` : "";
  $("#title").innerHTML = `${esc(it.name.split("/").pop())} <span>${esc(right)}</span>`;
}

let dealt = 0, shownAt = "";
function dealPrints(it) {
  const state = it ? `${it.id}|${set.corruption}|${set.severity}` : "";
  if (!it) { dealt = 0; shownAt = ""; return; }
  if (!still()) {
    const o = {duration: 560, easing: EASE, fill: "backwards"};
    if (dealt !== it.id) {
      $(".print.back").animate({transform: ["translate(48px,-16px) rotate(6deg)", "rotate(-8deg)"], opacity: [0, 1]}, o);
      $(".print.front").animate({transform: ["translate(72px,-24px) rotate(22deg)", "rotate(6deg)"], opacity: [0, 1]}, {...o, delay: 70});
    } else if (shownAt !== state) $("#pstress").animate({opacity: [.25, 1]}, {duration: 320, easing: EASE});
  }
  dealt = it.id; shownAt = state;
}

function renderStats() {
  const it = items[cur], lv = at(it), clean = at(it, 0);
  const prints = $("#prints");
  prints.classList.toggle("empty", !it);
  prints.classList.toggle("scanning", !!it && !lv && !it.err[key()]);
  prints.classList.toggle("locked", !!lv);
  dealPrints(it);
  if (!it) {
    say($("#pred"), "No image yet", true);
    $("#predsub").textContent = "Add images with the button above, drag them here or paste them";
    $("#pclean").removeAttribute("src"); $("#pstress").removeAttribute("src"); $("#ptag").textContent = "";
  } else {
    const shown = set.severity ? lv?.preview : it.url;
    const behind = set.severity ? it.url : at(it, 5)?.preview;
    if (shown) $("#pstress").src = shown; else $("#pstress").src = it.url;
    if (behind) $("#pclean").src = behind; else $("#pclean").removeAttribute("src");
    $("#ptag").textContent = set.severity ? `${CORR[set.corruption].toLowerCase()} ${set.severity}` : "clean";
    if (!lv) { say($("#pred"), it.err[key()] ? "Error" : "Looking", true); $("#predsub").textContent = it.err[key()] || "Running the models"; }
    else {
      const rs = lv.results, r = rs[0];
      const p = $("#pred");
      if (p.textContent !== label(r)) { say(p, label(r)); if (!still()) p.animate({opacity: [0, 1], transform: ["translateY(10px)", "none"]}, {duration: 380, easing: EASE}); }
      const labels = new Set(rs.map(label));
      let sub = `<span class="${r.abstain ? "down" : "up"}">${pct(r.probability)}</span> ${esc(r.model)}`;
      if (rs.length > 1) sub += labels.size === 1 ? `, all ${rs.length} agree`
        : `, <span class="down">${rs.slice(1).filter(x => label(x) !== label(r)).map(x => `${esc(x.model)} says ${esc(label(x))}`).join(", ")}</span>`;
      if (it.truth && label(r) !== it.truth) sub += `, true class ${esc(it.truth)}`;
      $("#predsub").innerHTML = sub;
    }
  }
  // agreement over all scored images at this severity
  const done = items.filter(i => at(i));
  if (set.models.length < 2) { say($("#agree"), "One model", true); $("#agreesub").textContent = "Select two or more models"; }
  else if (!done.length) { say($("#agree"), "Waiting", true); $("#agreesub").textContent = "No images scored yet"; }
  else {
    const n = done.filter(i => new Set(at(i).results.map(label)).size === 1).length;
    count($("#agree"), n, v => `${Math.round(v)} <small>of ${done.length}</small>`);
    $("#agreesub").textContent = set.severity ? `images at ${CORR[set.corruption].toLowerCase()} ${set.severity}` : "clean images";
  }
  // latency of the lead model
  const ms = done.map(i => at(i).results[0].ms);
  if (ms.length) {
    count($("#lat"), Math.round(ms.reduce((a, b) => a + b, 0) / ms.length), v => `${Math.round(v)} <small>ms</small>`);
    $("#latsub").textContent = `${lead()} per image, ${info.device.toUpperCase()}`;
  } else { say($("#lat"), "Waiting", true); $("#latsub").textContent = "per image"; }
}

/* robustness: share of images each model gets right at every severity */
function curves() {
  const done = items.filter(i => sweep(i));
  if (!done.length) return null;
  return set.models.map(m => {
    const acc = [], unk = [];
    for (let s = 0; s < 6; s++) {
      let ok = 0, ab = 0;
      for (const it of done) {
        const lv = sweep(it).levels, r = lv[s].results.find(x => x.model === m);
        const ref = it.truth || label(lv[0].results.find(x => x.model === m));
        if (label(r) === ref) ok++;
        if (r.abstain) ab++;
      }
      acc.push(ok / done.length); unk.push(ab / done.length);
    }
    return {m, acc, unk, n: done.length};
  });
}

function smooth(pts, lo = -1e9, hi = 1e9) {
  const c = v => Math.min(hi, Math.max(lo, v));
  let d = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const [x0, y0] = pts[i - 1] || pts[i], [x1, y1] = pts[i], [x2, y2] = pts[i + 1], [x3, y3] = pts[i + 2] || pts[i + 1];
    const t = 0.18;
    d += ` C${x1 + (x2 - x0) * t},${c(y1 + (y2 - y0) * t)} ${x2 - (x3 - x1) * t},${c(y2 - (y3 - y1) * t)} ${x2},${y2}`;
  }
  return d;
}

function renderChart() {
  if (!$("#corr button")) {
    $("#corr").innerHTML = info.corruptions.map(c => `<button type="button" role="radio" data-c="${c}">${CORR[c] || c}</button>`).join("");
    $("#sevs").innerHTML = [0, 1, 2, 3, 4, 5].map(s => `<button type="button" role="radio" data-s="${s}">${s ? s : "Clean"}</button>`).join("");
  }
  for (const b of $("#corr").querySelectorAll("button")) b.setAttribute("aria-checked", b.dataset.c === set.corruption);
  for (const b of $("#sevs").querySelectorAll("button")) b.setAttribute("aria-checked", +b.dataset.s === set.severity);
  reglide();
  $("#legend").innerHTML = set.models.map(m => `<span><i style="--c:${COLOR[m]}"></i>${esc(m)} accuracy</span>`).join("")
    + `<span class="g"><i></i>answers unknown, below the line</span>`;
  const cs = curves(), svg = $("#chart");
  if (!cs) {
    say($("#rfig"), "No curves yet", true);
    $("#rsub").textContent = "Accuracy as the images get worse";
    stopChart(); shown = null; drawEmpty(svg); return;
  }
  const L = cs.find(c => c.m === lead()), last = L.acc[5];
  count($("#rfig"), last * 100, v => `${v.toFixed(1)}% <small>${esc(lead())} at ${CORR[set.corruption].toLowerCase()} 5</small>`);
  const others = cs.filter(c => c !== L);
  if (others.length) {
    const w = others.reduce((a, b) => (a.acc[5] < b.acc[5] ? a : b));
    const d = (last - w.acc[5]) * 100;
    $("#rsub").innerHTML = `<span class="${d > 0.05 ? "up" : d < -0.05 ? "down" : ""}">${d > 0.05 ? "+" : ""}${d.toFixed(1)} pts</span> vs ${esc(w.m)}, over ${L.n} image${L.n > 1 ? "s" : ""}`;
  } else {
    const d = (last - L.acc[0]) * 100;
    $("#rsub").innerHTML = `<span class="${d < -0.05 ? "down" : ""}">${d.toFixed(1)} pts</span> vs clean, over ${L.n} image${L.n > 1 ? "s" : ""}`;
  }
  moveChart(svg, cs);
}

/* the curves move from the values on screen to the new ones; a new model rises from the zero line */
let shown = null, stopChart = () => {}, chartGoal = "";
function moveChart(svg, cs) {
  const goal = JSON.stringify([cs, set.severity]);
  if (shown && goal === chartGoal) return;
  chartGoal = goal; stopChart();
  const old = shown, zero = [0, 0, 0, 0, 0, 0], mix = (a, b, t) => b.map((v, i) => a[i] + (v - a[i]) * t);
  const from = cs.map(c => old?.cs.find(o => o.m === c.m) || {acc: zero, unk: zero});
  const s0 = old ? old.sev : set.severity, s1 = set.severity, um = scaleOf(cs);
  stopChart = tween(old ? 520 : 900, t => {
    shown = {cs: cs.map((c, i) => ({...c, acc: mix(from[i].acc, c.acc, t), unk: mix(from[i].unk, c.unk, t)})), sev: s0 + (s1 - s0) * t, um};
    draw(svg, shown);
  });
}
const scaleOf = cs => { const u = Math.max(0.25, ...cs.flatMap(c => c.unk)); return u <= 0.25 ? 0.25 : u <= 0.5 ? 0.5 : 1; };
const between = (a, s) => { const i = Math.min(4, Math.floor(s)); return a[i] + (a[i + 1] - a[i]) * (s - i); };

function drawEmpty(svg) {
  draw(svg, {cs: [], sev: set.severity, um: 0.25});
  svg.innerHTML += `<text x="50%" y="32%" text-anchor="middle" class="note">Add images to see where each model starts to fail</text>`;
}

function draw(svg, {cs, sev, um}) {
  const W = svg.clientWidth || 800, H = svg.clientHeight || 340, P = 44;
  const top = 12, mid = Math.round(H * 0.6), bot = H - 12;
  const X = i => P + (W - P) * (i + 0.5) / 6;
  const Ya = v => mid - 10 - (mid - 10 - top) * v;
  const Yu = v => mid + 10 + (bot - mid - 10) * v / um;
  let g = "";
  for (const v of [0, 0.25, 0.5, 0.75, 1]) g += `<line class="grid" x1="${P}" x2="${W}" y1="${Ya(v)}" y2="${Ya(v)}"/><text class="ax" x="${P - 10}" y="${Ya(v) + 4}" text-anchor="end">${v * 100}%</text>`;
  for (const v of [um / 2, um]) g += `<line class="grid" x1="${P}" x2="${W}" y1="${Yu(v)}" y2="${Yu(v)}"/><text class="ax" x="${P - 10}" y="${Yu(v) + 4}" text-anchor="end">${v * 100}%</text>`;
  g += `<line class="zero" x1="${P}" x2="${W}" y1="${Yu(0)}" y2="${Yu(0)}"/>`;
  g += `<line class="cursor" x1="${X(sev)}" x2="${X(sev)}" y1="${top}" y2="${bot}"/>`;
  for (const c of cs) g += `<path class="under ${c.m === lead() ? "hi" : ""}" d="${smooth(c.unk.map((v, i) => [X(i), Yu(v)]), Yu(0), Yu(um))}"/>`;
  for (const c of [...cs].reverse()) {
    g += `<path class="line" stroke="${HEX[c.m]}" d="${smooth(c.acc.map((v, i) => [X(i), Ya(v)]), Ya(1), Ya(0))}"/>`;
    g += `<circle class="pt" r="4.5" fill="${HEX[c.m]}" cx="${X(sev)}" cy="${Ya(between(c.acc, sev))}"/>`;
  }
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = g;
}
const chartObs = new ResizeObserver(() => { if (!info) return; if (shown) draw($("#chart"), shown); else drawEmpty($("#chart")); reglide(); });
chartObs.observe($("#chart"));

$("#corr").onclick = e => { const b = e.target.closest("button"); if (!b) return; set.corruption = b.dataset.c; save(); renderAll(); runAll(); };
$("#sevs").onclick = e => { const b = e.target.closest("button"); if (!b) return; set.severity = +b.dataset.s; renderAll(); };

function renderProbs() {
  const it = items[cur], lv = at(it);
  if (!lv) { $("#plist").innerHTML = `<p class="empty">${it ? "Running the models" : "Pick an image to see how sure each model is"}</p>`; $("#probsmeta").textContent = ""; return; }
  $("#probsmeta").textContent = set.severity ? `${CORR[set.corruption].toLowerCase()} ${set.severity}` : "clean";
  const rs = lv.results, base = rs[0].probs;
  let idx = base.map((p, i) => i).sort((a, b) => base[b] - base[a]).slice(0, 5);
  const ti = info.classes.indexOf(it.truth);
  if (ti >= 0 && !idx.includes(ti)) idx.push(ti);
  const was = {}, tops = {};
  for (const i of $("#plist").querySelectorAll("i[data-k]")) was[i.dataset.k] = getComputedStyle(i).transform;
  for (const r of $("#plist").querySelectorAll(".prow")) tops[r.dataset.ci] = r.offsetTop;
  $("#plist").innerHTML = idx.map((ci, n) => `
    <div data-ci="${ci}" class="prow ${n === 0 ? "top" : ""} ${ci === ti ? "truth" : ""}"><span class="cl">${esc(info.classes[ci])}</span>
      ${rs.map(r => `<div class="pb" title="${esc(r.model)}"><span class="t"><i data-k="${ci}|${esc(r.model)}" style="--c:${COLOR[r.model]};transform:scaleX(${r.probs[ci].toFixed(4)})"></i></span><span class="v">${pct(r.probs[ci])}</span></div>`).join("")}
    </div>`).join("");
  if (still()) return;
  for (const i of $("#plist").querySelectorAll("i[data-k]")) {
    const from = was[i.dataset.k] || "scaleX(0)", to = i.style.transform;
    i.animate({transform: [from, to]}, {duration: 600, easing: EASE});
  }
  for (const r of $("#plist").querySelectorAll(".prow")) {
    const d = tops[r.dataset.ci] - r.offsetTop;
    if (d) r.animate({transform: [`translateY(${d}px)`, "none"]}, {duration: 420, easing: EASE});
  }
}

function renderTable() {
  if (!info) return;
  const q = $("#q").value.trim().toLowerCase();
  $("#table thead").innerHTML = `<tr><th>Image</th><th>True class</th>${set.models.map(m => `<th>${esc(m)}</th>`).join("")}</tr>`;
  const opts = t => [`<option value="">not set</option>`, ...info.classes.map(c => `<option ${c === t ? "selected" : ""}>${c}</option>`)].join("");
  const rows = items.map((it, i) => [it, i]).filter(([it]) => !q || it.name.toLowerCase().includes(q));
  $("#table tbody").innerHTML = rows.map(([it, i]) => {
    const lv = at(it), k = key();
    const cells = set.models.map(m => {
      const r = lv?.results.find(x => x.model === m);
      if (!r) return `<td class="meta">${it.err[k] ? "error" : it.running ? "running" : "waiting"}</td>`;
      const bad = r.abstain || (it.truth && r.class !== it.truth);
      return `<td><span class="pr ${bad ? "bad" : ""}"><span class="dot" style="--c:${COLOR[m]}"></span>${esc(label(r))} <small>${pct(r.probability)}</small></span></td>`;
    }).join("");
    return `<tr data-i="${i}" aria-current="${i === cur}"><td><span class="thumb"><img src="${it.url}" alt=""><span>${esc(it.name.split("/").pop())}</span></span></td>
      <td><select data-t="${i}" aria-label="True class">${opts(it.truth)}</select></td>${cells}</tr>`;
  }).join("") || `<tr><td colspan="${2 + set.models.length}" class="empty">${items.length ? "No image matches the search" : "No images yet"}</td></tr>`;
  for (const tr of $("#table tbody").querySelectorAll("tr[data-i]")) {
    const it = items[+tr.dataset.i];
    enter(tr, it.born);
    if (it.scored) tr.querySelectorAll(".pr").forEach((c, n) => enter(c, it.scored, n * 60, {opacity: 0, transform: "translateX(-6px)"}));
  }
}
$("#table").onclick = e => { if (e.target.closest("select")) return; const tr = e.target.closest("tbody tr[data-i]"); if (tr) select(+tr.dataset.i); };
$("#table").onchange = e => { const s = e.target.closest("select[data-t]"); if (!s) return; items[+s.dataset.t].truth = s.value; renderAll(); };

/* ---------------- export ---------------- */
function rows() {
  const out = [];
  for (const it of items) {
    const sw = sweep(it); if (!sw) continue;
    for (const lv of sw.levels) for (const r of lv.results)
      out.push({image: it.name, true_class: it.truth, corruption: lv.severity ? sw.corruption : "none", severity: lv.severity,
        model: r.model, prediction: label(r), top_class: r.class, probability: +r.probability.toFixed(5),
        abstain: r.abstain, ood_score: r.ood_score, ms: r.ms});
  }
  return out;
}
function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type})); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const stamp = () => { const d = new Date(), p = n => String(n).padStart(2, "0"); return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`; };
$("#csv").onclick = () => {
  const r = rows(); if (!r.length) return;
  const cols = Object.keys(r[0]), q = v => { const s = v == null ? "" : String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  download(`bench-${stamp()}.csv`, [cols.join(","), ...r.map(x => cols.map(c => q(x[c])).join(","))].join("\n"), "text/csv");
};
$("#json").onclick = () => download(`bench-${stamp()}.json`, JSON.stringify(rows(), null, 2), "application/json");

/* label table cells for the stacked phone layout */
new MutationObserver(() => {
  for (const c of document.querySelectorAll(".stack td:not([data-l])")) {
    let i = 0, p = c; while ((p = p.previousElementSibling)) i += p.colSpan;
    c.dataset.l = c.closest("table").rows[0].cells[i]?.textContent || "";
  }
}).observe($("#table"), {childList: true, subtree: true});

/* ---------------- navigation: mark the section being viewed ---------------- */
const navs = [...document.querySelectorAll("nav .row[href^='#']")].map(a => ({a, el: $(a.getAttribute("href"))}));
let pinned = false;   // a clicked section stays marked until the user scrolls, also when the page is too short to reach it
function mark(n) {
  for (const x of navs) {
    x.a.classList.toggle("on", x === n);
    if (x === n) x.a.setAttribute("aria-current", "true"); else x.a.removeAttribute("aria-current");
  }
  $("#crumb").innerHTML = n.a.querySelector(".ico").outerHTML + esc(n.a.dataset.name);
  reglide();
}
function markHash() {
  const n = navs.find(x => x.a.getAttribute("href") === location.hash);
  if (n) { pinned = true; mark(n); }
}
function markScroll() {
  if (pinned) return;
  if (scrollY < 8) return mark(navs[0]);
  const line = innerHeight * .4;
  let best = navs[0], top = -Infinity;
  for (const n of navs.slice(1)) {
    const t = n.el.getBoundingClientRect().top;
    if (t <= line && t > top) { best = n; top = t; }    // side by side sections: the first one wins
  }
  mark(best);
}
for (const n of navs) n.a.addEventListener("click", () => { pinned = true; mark(n); });
for (const t of ["wheel", "touchmove", "pointerdown", "keydown"]) addEventListener(t, () => { pinned = false; }, {passive: true});
addEventListener("hashchange", markHash);
addEventListener("scroll", markScroll, {passive: true});
markHash();

boot();
}
