/* Sofra arayuzu: tek sayfa, derleme adimi yok.
   Guvenlik notu: sunucudan / modelden gelen butun metinler DOM'a textContent ile yazilir (innerHTML kullanilmaz). */
"use strict";

// ---------------------------------------------------------------- yardimcilar
const $ = (sel, root = document) => root.querySelector(sel);
const SVGNS = "http://www.w3.org/2000/svg";

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style" && typeof v === "object") {
        for (const [sk, sv] of Object.entries(v)) { if (sk.startsWith("--")) el.style.setProperty(sk, sv); else el.style[sk] = sv; }
      }
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (k === "dataset") Object.assign(el.dataset, v);
      else if (v === true) el.setAttribute(k, "");
      else el.setAttribute(k, v);
    }
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/** replaceChildren, ama null / false cocuklari atlar ("null" yazisi basilmasin). */
function setKids(el, ...kids) {
  el.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false));
  return el;
}

function svg(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}

const ICONS = {
  search: "M10.5 3a7.5 7.5 0 1 0 4.7 13.3l4.2 4.2 1.4-1.4-4.2-4.2A7.5 7.5 0 0 0 10.5 3zm0 2a5.5 5.5 0 1 1 0 11 5.5 5.5 0 0 1 0-11z",
  chevron: "M6.3 9.3 12 15l5.7-5.7-1.4-1.4L12 12.2 7.7 7.9z",
  back: "M14.7 6.3 9 12l5.7 5.7 1.4-1.4L11.8 12l4.3-4.3z",
  close: "M6.4 5 5 6.4 10.6 12 5 17.6 6.4 19l5.6-5.6 5.6 5.6 1.4-1.4-5.6-5.6L19 6.4 17.6 5 12 10.6z",
  plus: "M11 5h2v6h6v2h-6v6h-2v-6H5v-2h6z",
  upload: "M12 3 6.5 8.5l1.4 1.4L11 6.8V16h2V6.8l3.1 3.1 1.4-1.4zM5 18h14v2H5z",
  camera: "M9 4 7.5 6H4a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-3.5L15 4zm3 5a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9zm0 2a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z",
  check: "M12 2.5a9.5 9.5 0 1 0 0 19 9.5 9.5 0 0 0 0-19zm-1.3 13.6-3.9-3.9 1.4-1.4 2.5 2.5 5-5 1.4 1.4z",
  minus: "M12 2.5a9.5 9.5 0 1 0 0 19 9.5 9.5 0 0 0 0-19zM7.5 11h9v2h-9z",
  alert: "M12 2.6 1.8 20.5h20.4zM11 9.5h2v5.5h-2zm0 7h2v2h-2z",
  info: "M12 2.5a9.5 9.5 0 1 0 0 19 9.5 9.5 0 0 0 0-19zM11 7h2v2h-2zm0 4h2v6h-2z",
  refresh: "M12 4a8 8 0 1 0 7.7 10.2h-2.1A6 6 0 1 1 12 6c1.6 0 3 .6 4.1 1.7L13 11h7V4l-2.5 2.3A8 8 0 0 0 12 4z",
  sort: "M8 4 4 8h3v12h2V8h3zm8 16 4-4h-3V4h-2v12h-3z",
};
function icon(name, size = 16) {
  return svg("svg", { viewBox: "0 0 24 24", width: size, height: size, "aria-hidden": "true" }, svg("path", { d: ICONS[name], fill: "currentColor" }));
}

const nf0 = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 1 });
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : (d ? nf1 : nf0).format(n));
const fmtQty = (n) => new Intl.NumberFormat("tr-TR", { maximumFractionDigits: 2 }).format(n);
const fold = (s) => String(s || "").toLocaleLowerCase("tr").replace(/ç/g, "c").replace(/ğ/g, "g").replace(/ı/g, "i").replace(/ö/g, "o")
  .replace(/ş/g, "s").replace(/ü/g, "u").replace(/[âîû]/g, (c) => ({ "â": "a", "î": "i", "û": "u" }[c])).replace(/[^a-z0-9]+/g, " ").trim();
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `İstek başarısız (${r.status})`;
    try { const j = await r.json(); if (j && j.detail) msg = typeof j.detail === "string" ? j.detail : msg; } catch (e) { /* govde JSON degil */ }
    throw new Error(msg);
  }
  return r.json();
}

// ---------------------------------------------------------------- ipucu (tooltip)
const tipEl = $("#tooltip");
function tip(el, build) {
  const show = (x, y) => {
    tipEl.replaceChildren(...build());
    tipEl.hidden = false;
    const r = tipEl.getBoundingClientRect();
    tipEl.style.left = clamp(x + 14, 8, innerWidth - r.width - 8) + "px";
    tipEl.style.top = clamp(y - r.height - 12, 8, innerHeight - r.height - 8) + "px";
  };
  el.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  el.addEventListener("pointerleave", () => { tipEl.hidden = true; });
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); show(r.left + r.width / 2, r.top); });
  el.addEventListener("blur", () => { tipEl.hidden = true; });
}
const tipLines = (value, label) => [h("b", null, value), h("span", null, label)];

// ---------------------------------------------------------------- durum
const state = {
  catalog: [], byKey: new Map(), health: null,
  engine: localStorage.getItem("sofra-motor") || "grok",
  analysis: null,               // { url, w, h, items, scene, note, seconds, engine, file }
  busy: false, error: null,
  foods: { q: "", tip: "", sort: "ad" },
  recipes: { q: "", dish: "", open: null },
  classSort: { col: "n", dir: -1 }, classQ: "",
};
const SERIES = (i) => `var(--series-${((i - 1) % 8) + 1})`;
const TIP_AD = { turk_yemegi: "Türk yemeği", dunya_mutfagi: "Dünya mutfağı", ham_gida_temel: "Meyve · sebze · temel" };
const GUVEN = {
  yuksek: { cls: "good", ico: "check", ad: "Güven yüksek" },
  orta: { cls: "warn", ico: "minus", ad: "Güven orta" },
  dusuk: { cls: "low", ico: "alert", ad: "Güven düşük" },
};
function guvenBadge(g) {
  const s = GUVEN[g] || GUVEN.dusuk;
  return h("span", { class: `status ${s.cls}` }, icon(s.ico, 15), s.ad);
}
const MACROS = [
  { id: "p", ad: "Protein", kcal: 4, color: "var(--series-1)" },
  { id: "k", ad: "Karbonhidrat", kcal: 4, color: "var(--series-2)" },
  { id: "y", ad: "Yağ", kcal: 9, color: "var(--series-3)" },
];

// ---------------------------------------------------------------- analiz: oge modeli
const PIECE_RX = /^1\s+(adet|dilim|tane|parça|top|kare|lokma|şiş)/i;

function setFood(it, f) {
  it.key = f.key; it.ad = f.ad; it.source = "katalog";
  it.kcal100 = f.kcal_100g; it.p = f.protein_100g; it.y = f.yag_100g; it.k = f.karb_100g;
  it.portions = f.porsiyonlar || []; it.guven = f.guven;
  const piece = it.portions.findIndex((p) => PIECE_RX.test(p.etiket));
  const measured = !!(it.est && it.est.gram);
  // Olcumden gelen tahmin varsa gram olarak gosterilir; adet hesabi ona yakinsa (yuzde 20) adet daha okunur.
  const pieceOk = it.countEst > 0 && piece >= 0 && (!measured || Math.abs(it.countEst * it.portions[piece].gram - it.gramsEst) <= 0.2 * it.gramsEst);
  if (pieceOk) { it.unit = piece; it.qty = Math.max(1, Math.round(it.countEst)); }
  else if (measured) { it.unit = -1; it.qty = Math.round(it.gramsEst); }
  else if (it.gramsEst > 0 && it.portions.length) { it.unit = 0; it.qty = Math.max(0.25, Math.round((it.gramsEst / it.portions[0].gram) * 4) / 4); }
  else if (it.portions.length) { it.unit = 0; it.qty = 1; }
  else { it.unit = -1; it.qty = it.gramsEst || 100; }
}
function makeItem(raw, id) {
  const it = { id, box: raw.box || null, polygons: raw.polygons || [], score: raw.score, agree: raw.agree, alternatives: raw.alternatives || [],
               gramsEst: raw.grams || 0, countEst: raw.count || 0, est: raw.tahmin || null, olcum: raw.olcum || null, container: raw.container || 0 };
  const f = raw.key && state.byKey.get(raw.key);
  if (f) setFood(it, f);
  else {
    Object.assign(it, { key: null, ad: raw.ad || "Bilinmeyen", source: "model", kcal100: raw.kcal_100g_model || 0,
                        p: null, y: null, k: null, portions: [], unit: -1, qty: it.gramsEst || 100, guven: "dusuk" });
  }
  return it;
}
// Yemek ya da tabak capi degisince ayni olcumlerle (maske alani, kap geometrisi) gramlari sunucuda yeniden hesaplat.
async function reestimate(ctx, items) {
  const list = items.filter((it) => it.olcum);
  if (!list.length) return;
  try {
    const res = await api("/api/portion", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items: list.map((it) => ({ id: it.id, container: it.container, olcum: { ...it.olcum, key: it.key || "" } })), containers: ctx.a.containers || [] }) });
    const by = new Map(res.map((r) => [r.id, r.tahmin]));
    for (const it of list) {
      const t = by.get(it.id);
      if (!t) continue;
      it.est = t;
      if (!t.gram) continue;
      it.gramsEst = t.gram;
      const f = it.key && state.byKey.get(it.key);
      if (f) setFood(it, f); else { it.unit = -1; it.qty = Math.round(t.gram); }
    }
  } catch (e) { /* yeniden hesap yapilamazsa eldeki degerler kalir */ }
  rerenderItems(ctx);
}
async function saveTruth(ctx, btn, msg) {
  const a = ctx.a;
  const items = a.items.filter((it) => itemGrams(it) > 0).map((it) => ({ key: it.key || "", ad: it.ad, gercek_gram: Math.round(itemGrams(it) * 10) / 10,
    container: it.container || 0, olcum: it.olcum || null, tahmin: it.est || null }));
  if (!items.length) { msg.textContent = "Kaydedilecek öğe yok."; return; }
  btn.disabled = true;
  try {
    const fd = new FormData();
    fd.append("image", a.file);
    fd.append("data", JSON.stringify({ items, containers: a.containers || [], engine: a.engine || state.engine }));
    const r = await api("/api/feedback", { method: "POST", body: fd });
    msg.textContent = `Kaydedildi. Toplam ${r.toplam} tartılmış fotoğraf var.`;
  } catch (e) {
    msg.textContent = e.message || "Kaydedilemedi.";
  } finally { btn.disabled = false; }
}
function changeFood(ctx, it, f) {
  setFood(it, f); it.agree = false; it.alternatives = [];
  rerenderItems(ctx);
  reestimate(ctx, [it]);
}
const itemGrams = (it) => (it.unit >= 0 ? it.qty * it.portions[it.unit].gram : it.qty);
const itemKcal = (it) => (itemGrams(it) * (it.kcal100 || 0)) / 100;
function totals(items) {
  const t = { kcal: 0, p: 0, k: 0, y: 0, missing: 0 };
  for (const it of items) {
    const g = itemGrams(it);
    t.kcal += itemKcal(it);
    if (it.p == null) { t.missing++; continue; }
    t.p += (g * it.p) / 100; t.k += (g * it.k) / 100; t.y += (g * it.y) / 100;
  }
  return t;
}

// ---------------------------------------------------------------- analiz: gorunum
function renderAnaliz(root) {
  const a = state.analysis;
  if (!a) return renderLanding(root);
  const wrap = h("div", { class: "analysis" });
  const frame = h("div", { class: "stage-frame" + (state.busy ? " loading" : ""),
    style: { maxWidth: `min(100%, ${Math.round(a.w * 2)}px, calc(76vh * ${(a.w / a.h).toFixed(4)}))` } }, h("img", { src: a.url, alt: "Yüklenen yemek fotoğrafı" }));
  const overlay = svg("svg", { viewBox: `0 0 ${a.w || 100} ${a.h || 100}`, preserveAspectRatio: "none" });
  frame.append(overlay);
  if (state.busy) {
    const pill = h("div", { class: "scan-pill" }, h("span", { class: "spinner" }), h("span", { id: "scanText" }, "Fotoğraf çözümleniyor…"));
    frame.append(h("div", { class: "scan" }, pill));
  }
  const engineSel = h("select", { class: "select sm", "aria-label": "Tanıma motoru", onchange: (e) => setEngine(e.target.value) },
    (state.health?.motorlar || []).map((m) => h("option", { value: m.id, selected: m.id === state.engine }, m.ad)));
  const bar = h("div", { class: "stage-bar" },
    h("button", { class: "btn sm", type: "button", onclick: pickFile }, icon("upload"), "Yeni fotoğraf"),
    engineSel,
    h("button", { class: "btn sm ghost", type: "button", disabled: state.busy, onclick: () => analyze(a.file) }, icon("refresh"), "Yeniden çözümle"),
    a.seconds != null && !state.busy ? h("span", { class: "meta" }, `${sceneLabel(a.scene)} · ${fmt(a.seconds, 1)} sn`) : null);
  const stage = h("div", { class: "stage" }, frame, bar);
  if (a.note && !state.busy) stage.append(h("p", { class: "fine" }, a.note));

  const panel = h("aside", { class: "panel" });
  if (state.error) panel.append(h("div", { class: "notice err", role: "alert" }, icon("alert"), h("div", null, state.error)));
  if (!state.busy || a.items.length) {
    const totalCard = h("section", { class: "card total", "aria-label": "Toplam" });
    const list = h("ul", { class: "items" });
    panel.append(totalCard,
      h("div", { class: "items-head" }, h("h2", null, a.items.length ? `Tabaktakiler · ${a.items.length}` : "Tabaktakiler"),
        h("button", { class: "btn sm", type: "button", onclick: () => openPicker("Yemek ekle", addFood) }, icon("plus"), "Yemek ekle")),
      list);
    const scaleBox = h("div", { class: "scale-box" });
    panel.append(scaleBox,
      h("p", { class: "fine" }, "Gramlar fotoğraftan tahmin edilir ve bir aralıkla verilir; tartı kadar kesin değildir. Miktarı kendi tabağına göre düzelt. Kalori, miktar × 100 g değeri üzerinden hesaplanır."));
    const ctx = { totalCard, list, overlay, a, scaleBox };
    setKids(scaleBox, scaleCard(ctx));
    if (a.items.length && a.file && !state.busy) {               // tartilmis gercek gramlari kalibrasyon icin kaydet
      const gtMsg = h("span", { class: "gt-msg", role: "status" });
      const gtBtn = h("button", { class: "btn sm", type: "button", onclick: () => saveTruth(ctx, gtBtn, gtMsg) }, icon("check"), "Tartı ölçümü olarak kaydet");
      panel.append(h("section", { class: "gt" },
        h("p", null, "Yemekleri mutfak tartısıyla tarttıysan gramları yukarıda düzelt ve kaydet. Bu kayıtlar tahminin ne kadar tuttuğunu ölçmek ve ayarlamak için kullanılır; yalnızca bu bilgisayarda saklanır."),
        h("div", { class: "row" }, gtBtn, gtMsg)));
    }
    a.items.forEach((it, i) => list.append(itemRow(it, i, ctx)));
    if (!a.items.length && !state.busy && !state.error) {
      list.append(h("li", { class: "card empty" }, h("strong", null, "Yemek bulunamadı"), "Başka bir fotoğraf dene ya da yemeği elle ekle."));
    }
    drawRegions(ctx);
    drawTotal(ctx);
  }
  wrap.append(stage, panel);
  root.append(wrap);
}

function sceneLabel(s) {
  return { tek_yemek: "Tek yemek", tek_tabak_cok_yemek: "Tek tabakta birden çok yemek", sofra_cok_tabak: "Sofra, birden çok tabak", yemek_yok: "Yemek yok" }[s] || "Sonuç";
}

const KAP_AD = { duz_tabak: "Düz tabak", cukur_tabak: "Çukur tabak", kase: "Kase", tava: "Tava", tepsi: "Tepsi", bardak: "Bardak", fincan: "Fincan" };
const KAP_OLCEK = ["duz_tabak", "cukur_tabak", "kase", "tava", "tepsi"];

function polyCentroid(p) {
  let A = 0, cx = 0, cy = 0;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
    const f = p[j][0] * p[i][1] - p[i][0] * p[j][1];
    A += f; cx += (p[j][0] + p[i][0]) * f; cy += (p[j][1] + p[i][1]) * f;
  }
  return Math.abs(A) > 1e-9 ? [cx / (3 * A), cy / (3 * A)] : p[0];
}

function drawRegions(ctx) {
  const { overlay, a } = ctx;
  overlay.replaceChildren();
  const scale = Math.max(a.w, a.h) / 520;                      // rozet boyutu goruntu cozunurlugune gore
  const r = 13 * scale;
  const placed = [];
  (a.containers || []).forEach((k) => {                        // kap elipsleri: yalnizca olcek kartinda ustune gelince gorunur
    if (!KAP_OLCEK.includes(k.tur) || (!k.elips && !k.kose)) return;
    const g = svg("g", { class: "kap", "data-no": k.no });
    if (k.kose) {                                              // kare / dikdortgen kap
      const points = k.kose.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
      g.append(svg("polygon", { class: "halo", points }), svg("polygon", { class: "edge", points }));
    } else {
      const [cx, cy, d1, d2, ang] = k.elips;
      const at = { cx, cy, rx: d1 / 2, ry: d2 / 2, transform: `rotate(${ang} ${cx} ${cy})` };
      g.append(svg("ellipse", { class: "halo", ...at }), svg("ellipse", { class: "edge", ...at }));
    }
    overlay.append(g);
  });
  a.items.forEach((it, i) => {
    const polys = (it.polygons || []).filter((p) => p.length >= 3);
    if (!it.box && !polys.length) return;
    const color = SERIES(i + 1);
    const g = svg("g", { class: "region" + (polys.length ? " mask" : ""), "data-id": it.id });
    let cx, cy;
    if (polys.length) {                                        // maske: yemegin gercek siniri
      const d = polys.map((p) => "M" + p.map(([x, y]) => `${(x * a.w).toFixed(1)} ${(y * a.h).toFixed(1)}`).join("L") + "Z").join("");
      g.append(svg("path", { class: "halo", d }), svg("path", { class: "edge", d, stroke: color, fill: color }));
      const c = polyCentroid(polys[0]);
      cx = c[0] * a.w; cy = c[1] * a.h;
    } else {                                                   // maske yoksa kutu
      const [x1, y1, x2, y2] = it.box;
      const x = x1 * a.w, y = y1 * a.h, w = (x2 - x1) * a.w, hh = (y2 - y1) * a.h;
      g.append(svg("rect", { class: "halo", x, y, width: w, height: hh, rx: 10 * scale }),
        svg("rect", { class: "edge", x, y, width: w, height: hh, rx: 10 * scale, stroke: color, fill: color, "fill-opacity": 0 }));
      cx = x + r * 0.9; cy = y + r * 0.9;
    }
    while (placed.some(([px, py]) => Math.hypot(px - cx, py - cy) < r * 1.9)) cx += r * 2.2;   // ust uste binen rozetleri kaydir
    cx = clamp(cx, r + 2, a.w - r - 2); cy = clamp(cy, r + 2, a.h - r - 2);
    placed.push([cx, cy]);
    g.append(svg("circle", { cx, cy, r: r + 2 * scale, fill: "var(--surface)" }), svg("circle", { cx, cy, r, fill: color }));
    const t = svg("text", { x: cx, y: cy, "text-anchor": "middle", "dominant-baseline": "central", fill: (i % 8) === 3 ? "var(--on-series-4)" : "#fff" }, String(i + 1));
    t.style.fontSize = 14 * scale + "px";
    g.append(t);
    g.addEventListener("pointerenter", () => highlight(ctx, it.id));
    g.addEventListener("pointerleave", () => highlight(ctx, null));
    g.addEventListener("click", () => { const row = ctx.list.querySelector(`[data-id="${it.id}"]`); if (row) row.scrollIntoView({ block: "nearest", behavior: "smooth" }); });
    overlay.append(g);
  });
}
function showKap(ctx, no) {
  ctx.overlay.querySelectorAll(".kap").forEach((g) => g.classList.toggle("on", no != null && g.dataset.no === String(no)));
  ctx.overlay.classList.toggle("kap-mode", no != null);
}

// ---------------------------------------------------------------- analiz: gram tahmininin dokumu ve olcek
const TAHMIN_AD = { grok: "Grok tahmini", alan: "Alan hesabı", adet: "Adet hesabı", onsel: "Tipik porsiyon" };
function estimateBlock(it) {
  const t = it.est;
  if (!t || !t.gram) return null;
  const rows = (t.tahminler || []).map((e) => h("div", { class: "est-row" },
    h("span", { class: "n" }, TAHMIN_AD[e.kaynak] || e.kaynak),
    h("span", { class: "g" }, `${fmt(e.gram)} g`),
    h("span", { class: "w", title: "Bu kaynağın birleşik tahmindeki ağırlığı" }, h("i", { style: { width: Math.round((e.agirlik || 0) * 100) + "%" } })),
    h("span", { class: "pct" }, `%${Math.round((e.agirlik || 0) * 100)}`),
    h("span", { class: "d" }, e.aciklama || "")));
  const body = h("div", { class: "est-body" }, rows);
  const o = t.olcek;
  if (o && o.kaynak === "kap") {
    body.append(h("p", { class: "est-note" }, `Ölçek: ${(KAP_AD[o.kap_tur] || "kap").toLocaleLowerCase("tr")} ${fmt(o.cap_cm, 1)} cm (${o.cap_kaynak === "kullanici" ? "senin ölçün" : o.cap_kaynak === "varsayilan" ? "varsayılan" : "Grok tahmini"})` + (t.alan_cm2 ? ` · maske alanı ${fmt(t.alan_cm2)} cm²` : "")));
  } else if (o && o.kaynak === "sahne") {
    body.append(h("p", { class: "est-note" }, "Ölçek: bu öğenin kendi tabağı yok; sofradaki diğer tabaklardan kaba bir ölçek alındı."));
  } else {
    body.append(h("p", { class: "est-note" }, "Fotoğrafta ölçek alınabilecek bir tabak bulunamadı; alan hesabı yapılmadı."));
  }
  const warns = [...new Set((t.tahminler || []).flatMap((e) => e.uyari || []))];
  if (warns.length) body.append(h("p", { class: "est-note warn" }, icon("alert", 14), "Alan hesabı zayıf: " + warns.join("; ") + "."));
  return h("details", { class: "est" },
    h("summary", null, h("span", null, `Tahmin aralığı ${fmt(t.gram_dusuk)}–${fmt(t.gram_yuksek)} g`), h("span", { class: "how" }, "nasıl hesaplandı?")),
    body);
}
function scaleCard(ctx) {
  const ks = (ctx.a.containers || []).filter((k) => KAP_OLCEK.includes(k.tur));
  if (!ks.length) return null;
  const rows = ks.map((k) => {
    const names = ctx.a.items.filter((it) => it.container === k.no).map((it) => it.ad);
    const inp = h("input", { type: "number", inputmode: "decimal", min: "5", max: "120", step: "1", value: String(k.cap_cm), "aria-label": `${KAP_AD[k.tur]} çapı, santimetre` });
    inp.addEventListener("change", () => {
      const v = parseFloat(String(inp.value).replace(",", "."));
      if (!Number.isFinite(v) || v < 5 || v > 120) { inp.value = String(k.cap_cm); return; }
      k.cap_cm = v; k.cap_kaynak = "kullanici";
      reestimate(ctx, ctx.a.items);
    });
    const src = k.cap_kaynak === "kullanici" ? "senin ölçün" : k.cap_kaynak === "varsayilan" ? "varsayılan" : "Grok tahmini";
    const row = h("div", { class: "kap-row" },
      h("div", { class: "kap-name" }, h("b", null, KAP_AD[k.tur] || "Kap"), h("span", null, names.length ? names.join(", ") : "içinde tanınan yemek yok")),
      h("label", { class: "kap-in" }, inp, h("span", null, "cm")),
      h("span", { class: "kap-src" }, k.kesik ? src + " · kadraja sığmıyor" : src));
    row.addEventListener("pointerenter", () => showKap(ctx, k.no));
    row.addEventListener("pointerleave", () => showKap(ctx, null));
    inp.addEventListener("focus", () => showKap(ctx, k.no));
    inp.addEventListener("blur", () => showKap(ctx, null));
    return row;
  });
  return h("section", { class: "card scale", "aria-label": "Tabak ölçüsü" },
    h("h3", null, "Tabak ölçüsü"),
    h("p", null, "Alan hesabı tabağın çapına dayanır. Çapı biliyorsan düzelt; gramlar yeniden hesaplanır."),
    rows);
}
function highlight(ctx, id) {
  ctx.overlay.querySelectorAll(".region").forEach((g) => {
    const on = id != null && g.dataset.id === String(id);
    g.classList.toggle("active", on);
    g.classList.toggle("dim", id != null && !on);
  });
  ctx.list.querySelectorAll(".item").forEach((li) => li.classList.toggle("active", id != null && li.dataset.id === String(id)));
}

function drawTotal(ctx) {
  const t = totals(ctx.a.items);
  const parts = MACROS.map((m) => ({ ...m, g: t[m.id], kc: t[m.id] * m.kcal }));
  const sum = parts.reduce((s, p) => s + p.kc, 0);
  const bar = h("div", { class: "segbar", role: "img", "aria-label": "Makro dağılımı: " + parts.map((p) => `${p.ad} %${sum ? Math.round((p.kc / sum) * 100) : 0}`).join(", ") },
    parts.filter((p) => p.kc > 0).map((p) => h("i", { style: { width: (p.kc / sum) * 100 + "%", background: p.color } })));
  setKids(ctx.totalCard,
    h("div", { class: "label" }, "Toplam"),
    h("div", { class: "hero-num" }, h("b", null, fmt(t.kcal)), h("span", null, "kcal")),
    bar,
    h("div", { class: "macro-rows" }, parts.map((p) => h("div", { class: "macro-row" },
      h("span", { class: "swatch", style: { background: p.color } }), h("span", null, p.ad),
      h("span", { class: "g" }, `${fmt(p.g)} g`), h("span", { class: "pct" }, sum ? `%${Math.round((p.kc / sum) * 100)}` : "–")))),
    t.missing ? h("p", { class: "fine" }, `${t.missing} öğe katalog dışı: makroları bilinmiyor, toplamda yalnızca kalorisi var.`) : null);
}

function itemRow(it, i, ctx) {
  const kcalB = h("b", null, fmt(itemKcal(it)));
  const gramsEl = h("span", { class: "grams" });
  const qtyIn = h("input", { type: "number", inputmode: "decimal", min: "0", step: it.unit >= 0 ? "0.25" : "10", value: String(it.qty), "aria-label": "Miktar" });
  // gram birimindeyken porsiyon karsiligini, porsiyon birimindeyken gram karsiligini goster
  const gramsText = () => {
    const g = itemGrams(it);
    if (it.unit >= 0) return `≈ ${fmt(g)} g`;
    return it.portions.length && g > 0 ? `≈ ${nf1.format(g / it.portions[0].gram)} ${it.portions[0].etiket.replace(/^1\s+/, "")}` : "";
  };
  const refresh = () => {
    kcalB.textContent = fmt(itemKcal(it));
    gramsEl.textContent = gramsText();
    drawTotal(ctx);
  };
  const stepBy = (dir) => {
    const step = it.unit >= 0 ? (PIECE_RX.test(it.portions[it.unit].etiket) ? 1 : 0.25) : 10;
    it.qty = Math.max(0, Math.round((it.qty + dir * step) * 100) / 100);
    qtyIn.value = String(it.qty);
    refresh();
  };
  qtyIn.addEventListener("input", () => { const v = parseFloat(qtyIn.value.replace(",", ".")); it.qty = Number.isFinite(v) && v >= 0 ? v : 0; refresh(); });
  const unitSel = h("select", { class: "select sm", "aria-label": "Ölçü", onchange: (e) => {
    const prevG = itemGrams(it);
    it.unit = parseInt(e.target.value, 10);
    it.qty = it.unit >= 0 ? Math.max(0.25, Math.round((prevG / it.portions[it.unit].gram) * 4) / 4) : Math.round(prevG);
    rerenderItems(ctx);
  } },
    it.portions.map((p, idx) => h("option", { value: idx, selected: idx === it.unit }, `${p.etiket.replace(/^1\s+/, "")} (${p.gram} g)`)),
    h("option", { value: -1, selected: it.unit === -1 }, "gram"));
  const meta = h("div", { class: "item-meta" });
  if (it.source === "model") meta.append(h("span", { class: "chip outline" }, icon("info", 14), "Katalog dışı · model tahmini"));
  else if (it.score != null) meta.append(h("span", { class: "chip" }, `%${Math.round(it.score * 100)} emin`));
  if (it.agree) meta.append(h("span", { class: "status good" }, icon("check", 15), "İki model aynı fikirde"));
  const alts = (it.alternatives || []).filter((x) => state.byKey.has(x.key) && x.key !== it.key && (x.score == null || x.score >= 0.08)).slice(0, 3);
  if (alts.length && !it.agree) {
    meta.append(h("span", { class: "alt-label" }, "Şu da olabilir:"));
    alts.forEach((x) => meta.append(h("button", { class: "chip outline", type: "button", onclick: () => changeFood(ctx, it, state.byKey.get(x.key)) }, x.ad)));
  }
  const li = h("li", { class: "item", dataset: { id: it.id } },
    h("span", { class: "badge" + ((i % 8) === 3 ? " s4" : ""), style: { "--c": it.box ? SERIES(i + 1) : "var(--muted)" } }, String(i + 1)),
    h("div", { class: "item-main" },
      h("button", { class: "item-name", type: "button", title: "Yemeği değiştir", onclick: () => openPicker("Yemeği değiştir", (f) => changeFood(ctx, it, f)) }, it.ad, icon("chevron", 16)),
      meta,
      h("div", { class: "portion" },
        h("div", { class: "stepper" }, h("button", { type: "button", "aria-label": "Azalt", onclick: () => stepBy(-1) }, "−"), qtyIn, h("button", { type: "button", "aria-label": "Artır", onclick: () => stepBy(1) }, "+")),
        unitSel, gramsEl),
      estimateBlock(it)),
    h("div", { class: "item-side" },
      h("div", { class: "item-kcal" }, kcalB, h("span", null, "kcal")),
      h("button", { class: "x-btn", type: "button", "aria-label": `${it.ad} öğesini kaldır`, onclick: () => { ctx.a.items = ctx.a.items.filter((x) => x !== it); rerenderItems(ctx); } }, icon("close", 16))));
  li.addEventListener("pointerenter", () => highlight(ctx, it.id));
  li.addEventListener("pointerleave", () => highlight(ctx, null));
  gramsEl.textContent = gramsText();
  return li;
}
function rerenderItems(ctx) {
  ctx.list.replaceChildren(...ctx.a.items.map((it, i) => itemRow(it, i, ctx)));
  const head = ctx.list.parentElement.querySelector(".items-head h2");
  if (head) head.textContent = ctx.a.items.length ? `Tabaktakiler · ${ctx.a.items.length}` : "Tabaktakiler";
  if (ctx.scaleBox) setKids(ctx.scaleBox, scaleCard(ctx));
  drawRegions(ctx);
  drawTotal(ctx);
}
function addFood(f) {
  const a = state.analysis;
  if (!a) return;
  const it = { id: Date.now(), box: null, polygons: [], score: null, agree: false, alternatives: [], gramsEst: 0, countEst: 0, est: null, olcum: null, container: 0 };
  setFood(it, f);
  a.items.push(it);
  render();
}

function renderLanding(root) {
  const motor = (state.health?.motorlar || []).find((m) => m.id === state.engine);
  const desc = h("div", { class: "desc" }, motor ? motor.aciklama : "");
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Tanıma motoru" },
    (state.health?.motorlar || []).map((m) => h("button", { type: "button", "aria-pressed": String(m.id === state.engine), onclick: () => { setEngine(m.id); render(); } }, m.ad)));
  const dz = h("div", { class: "dropzone", tabindex: "0", role: "button", "aria-label": "Fotoğraf yükle",
    onclick: (e) => { if (e.target.closest("button")) return; pickFile(); },
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickFile(); } } },
    h("div", { class: "ico" }, icon("upload", 26)),
    h("p", null, h("strong", null, "Fotoğrafı buraya bırak"), " ya da bilgisayarından seç. Panodan yapıştırmak da olur."),
    h("div", { class: "row", style: { justifyContent: "center" } },
      h("button", { class: "btn primary", type: "button", onclick: pickFile }, icon("upload"), "Fotoğraf seç"),
      matchMedia("(pointer: coarse)").matches ? h("button", { class: "btn", type: "button", onclick: () => $("#fileCam").click() }, icon("camera"), "Fotoğraf çek") : null));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("over"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) analyze(f); });

  const hero = h("section", { class: "hero" },
    h("h1", null, "Tabağında ne var?"),
    h("p", { class: "lede" }, "Bir fotoğraf yükle; yemekleri ayıralım, kalorisini hesaplayalım. Tek yemek, karışık bir tabak ya da bütün bir sofra olabilir."),
    dz,
    h("div", { class: "engine" }, seg, desc));
  if (state.error) hero.append(h("div", { class: "notice err", role: "alert", style: { marginTop: "16px", textAlign: "left" } }, icon("alert"), h("div", null, state.error)));
  if (state.health && !state.health.grok && state.engine !== "yerel") {
    hero.append(h("div", { class: "notice", style: { marginTop: "16px", textAlign: "left" } }, icon("info"), h("div", null, "Grok anahtarı bulunamadı. Yerel modeli seçebilir ya da proje klasöründeki .env.txt dosyasına anahtarı koyabilirsin.")));
  }
  const samples = (state.health?.ornekler || []);
  if (samples.length) {
    hero.append(h("div", { class: "samples" }, h("h3", null, "Örnekle dene"),
      h("div", { class: "sample-row" }, samples.map((s) => h("button", { class: "sample", type: "button", onclick: () => analyzeUrl(s.url, s.ad) },
        h("img", { src: s.url, alt: "", loading: "lazy" }), h("span", null, s.ad))))));
  }
  root.append(hero);
}

function setEngine(id) { state.engine = id; try { localStorage.setItem("sofra-motor", id); } catch (e) { /* yok say */ } }
function pickFile() { $("#filePick").click(); }

async function analyzeUrl(url, name) {
  try {
    const blob = await (await fetch(url)).blob();
    analyze(new File([blob], (name || "ornek") + ".jpg", { type: blob.type || "image/jpeg" }));
  } catch (e) { state.error = "Örnek fotoğraf açılamadı."; render(); }
}

async function analyze(file) {
  if (!file || state.busy) return;
  if (!file.type.startsWith("image/")) { state.error = "Bu dosya bir fotoğraf değil."; render(); return; }
  const prev = state.analysis;
  const url = prev && prev.file === file ? prev.url : URL.createObjectURL(file);
  if (prev && prev.url !== url) URL.revokeObjectURL(prev.url);
  const dims = await new Promise((res) => { const im = new Image(); im.onload = () => res({ w: im.naturalWidth, h: im.naturalHeight }); im.onerror = () => res({ w: 100, h: 100 }); im.src = url; });
  state.analysis = { url, file, w: dims.w, h: dims.h, items: prev && prev.file === file ? prev.items : [], scene: null, note: "", seconds: null };
  state.busy = true; state.error = null;
  if (location.hash !== "#/analiz" && location.hash !== "") location.hash = "#/analiz"; else render();
  const t0 = performance.now();
  const timer = setInterval(() => {
    const el = $("#scanText"); if (!el) return;
    const s = Math.round((performance.now() - t0) / 1000);
    el.textContent = state.engine === "grok" && s >= 6 ? `Ayrıntılı çözümleme sürüyor… ${s} sn` : `Fotoğraf çözümleniyor… ${s} sn`;
  }, 1000);
  try {
    const fd = new FormData();
    fd.append("image", file); fd.append("engine", state.engine);
    const res = await api("/api/analyze", { method: "POST", body: fd });
    const a = state.analysis;
    a.items = (res.items || []).map((raw, i) => makeItem(raw, raw.id ?? i + 1));
    a.containers = res.containers || [];
    a.scene = res.scene; a.note = [res.note, res.warning].filter(Boolean).join(" "); a.seconds = res.seconds; a.engine = res.engine;
    $("#live").textContent = `${a.items.length} öğe bulundu.`;
  } catch (e) {
    state.error = e.message || "Çözümleme başarısız oldu.";
  } finally {
    clearInterval(timer); state.busy = false; render();
  }
}

// ---------------------------------------------------------------- yemek secici (pencere)
function openPicker(title, onPick) {
  const root = $("#modalRoot");
  const list = h("div", { class: "modal-list" });
  const input = h("input", { class: "input", type: "search", placeholder: "Yemek ara: mercimek, börek, baklava…", "aria-label": "Yemek ara", autocomplete: "off" });
  const close = () => { root.replaceChildren(); document.removeEventListener("keydown", onKey); };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  const draw = () => {
    const q = fold(input.value);
    const rows = state.catalog.filter((f) => f.kcal_100g != null && (!q || fold(f.ad).includes(q))).slice(0, 60);
    list.replaceChildren(...(rows.length ? rows.map((f) => h("button", { class: "pick", type: "button", onclick: () => { close(); onPick(f); } },
      f.gorsel ? h("img", { src: f.gorsel, alt: "", loading: "lazy" }) : h("span", { class: "noimg" }),
      h("span", null, h("span", { class: "n" }, f.ad), h("span", { class: "d", style: { display: "block" } }, f.porsiyonlar?.[0] ? `${f.porsiyonlar[0].etiket} · ${f.porsiyonlar[0].gram} g` : "")),
      h("span", { class: "k" }, `${fmt(f.kcal_100g)} kcal / 100 g`))) : [h("div", { class: "empty" }, h("strong", null, "Sonuç yok"), "Katalogda böyle bir yemek bulunamadı.")]));
  };
  input.addEventListener("input", draw);
  const back = h("div", { class: "modal-back", onclick: (e) => { if (e.target === back) close(); } },
    h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
      h("div", { class: "modal-head" },
        h("div", { class: "row" }, h("h2", null, title), h("button", { class: "x-btn", type: "button", "aria-label": "Kapat", onclick: close }, icon("close", 18))),
        h("div", { class: "field" }, icon("search", 18), input)),
      list));
  root.replaceChildren(back);
  document.addEventListener("keydown", onKey);
  draw();
  input.focus();
}

// ---------------------------------------------------------------- yemekler
function renderYemekler(root) {
  const st = state.foods;
  const grid = h("div", { class: "grid" });
  const count = h("span", { class: "muted" });
  const draw = () => {
    const q = fold(st.q);
    let rows = state.catalog.filter((f) => (!st.tip || f.tip === st.tip) && (!q || fold(f.ad).includes(q)));
    const by = { ad: (a, b) => fold(a.ad).localeCompare(fold(b.ad)), kcal: (a, b) => (b.kcal_100g || 0) - (a.kcal_100g || 0), porsiyon: (a, b) => (b.kcal_porsiyon || 0) - (a.kcal_porsiyon || 0) };
    rows = rows.slice().sort(by[st.sort]);
    count.textContent = `${rows.length} yemek`;
    grid.replaceChildren(...(rows.length ? rows.map(foodCard) : [h("div", { class: "card empty", style: { gridColumn: "1 / -1" } }, h("strong", null, "Sonuç yok"), "Aramayı ya da filtreyi değiştir.")]));
  };
  const chips = h("div", { class: "seg", role: "group", "aria-label": "Tür" },
    [["", "Tümü"], ["turk_yemegi", "Türk yemekleri"], ["dunya_mutfagi", "Dünya mutfağı"], ["ham_gida_temel", "Meyve · sebze · temel"]]
      .map(([v, t]) => h("button", { type: "button", "aria-pressed": String(st.tip === v), onclick: (e) => { st.tip = v; chips.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); draw(); } }, t)));
  root.append(
    h("div", { class: "page-head" }, h("div", null, h("h1", null, "Yemekler"),
      h("p", null, "Modelin tanıdığı yemekler ve kalori değerleri. Bir yemeğe tıklayınca değerin hangi kaynaktan geldiğini ve tipik tarifini görürsün."))),
    h("div", { class: "toolbar" },
      h("div", { class: "field" }, icon("search", 18), h("input", { class: "input", type: "search", placeholder: "Yemek ara", value: st.q, "aria-label": "Yemek ara", oninput: (e) => { st.q = e.target.value; draw(); } })),
      chips,
      h("select", { class: "select", "aria-label": "Sırala", onchange: (e) => { st.sort = e.target.value; draw(); } },
        [["ad", "Ada göre"], ["kcal", "100 g kalorisine göre"], ["porsiyon", "Porsiyon kalorisine göre"]].map(([v, t]) => h("option", { value: v, selected: st.sort === v }, t))),
      count),
    grid);
  draw();
}
function foodCard(f) {
  const p0 = f.porsiyonlar?.[0];
  return h("a", { class: "food", href: `#/yemek/${f.key}` },
    h("div", { class: "ph" }, f.gorsel ? h("img", { src: f.gorsel, alt: "", loading: "lazy" }) : null),
    h("div", { class: "body" },
      h("div", { class: "name" }, f.ad),
      h("div", { class: "kcal" }, h("b", null, fmt(f.kcal_porsiyon)), h("span", null, p0 ? `kcal · ${p0.etiket}` : "kcal")),
      h("div", { class: "sub" }, h("span", { class: "num" }, `${fmt(f.kcal_100g)} kcal / 100 g`), guvenBadge(f.guven))));
}

const KAYNAK_AD = { tarif: "Tariflerden hesap", turkomp: "TürKomp (resmi ölçüm)", model: "Model tahmini", hazir_tablo: "Hazır tablo (doğrulanmamış)", tarif_model_ort: "Tarif ve model ortalaması" };

async function renderYemek(root, key) {
  root.append(h("a", { class: "back", href: "#/yemekler" }, icon("back", 18), "Yemekler"));
  let f;
  try { f = await api(`/api/foods/${encodeURIComponent(key)}`); }
  catch (e) { root.append(h("div", { class: "card empty" }, h("strong", null, "Yemek bulunamadı"), e.message)); return; }
  const imgs = f.gorsel?.ornekler || [];
  const main = h("img", { src: imgs[0] || "", alt: f.ad });
  const thumbs = h("div", { class: "thumbs" }, imgs.map((u, i) => h("button", { type: "button", "aria-pressed": String(i === 0), "aria-label": `Örnek fotoğraf ${i + 1}`, onclick: (e) => {
    main.src = u; thumbs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); } }, h("img", { src: u, alt: "", loading: "lazy" }))));

  // porsiyon secimi -> kalori
  let grams = f.porsiyonlar?.[0]?.gram || 100;
  const kcalB = h("b"); const sub = h("span");
  const gIn = h("input", { class: "input sm", type: "number", min: "1", step: "10", value: String(grams), style: { width: "92px" }, "aria-label": "Gram" });
  const portionSeg = h("div", { class: "seg", role: "group", "aria-label": "Porsiyon" });
  const upd = () => { kcalB.textContent = fmt((grams * (f.kcal_100g || 0)) / 100); sub.textContent = `kcal · ${fmt(grams)} g`; };
  (f.porsiyonlar || []).forEach((p, i) => portionSeg.append(h("button", { type: "button", "aria-pressed": String(i === 0), onclick: (e) => {
    grams = p.gram; gIn.value = String(grams); portionSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === e.currentTarget))); upd(); } }, p.etiket)));
  gIn.addEventListener("input", () => { const v = parseFloat(gIn.value); if (v > 0) { grams = v; portionSeg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false")); upd(); } });
  upd();

  // makro: uzun bolmeli cubuk (kalorinin kaynagi)
  const parts = MACROS.map((m) => ({ ...m, g: f[{ p: "protein_100g", k: "karb_100g", y: "yag_100g" }[m.id]] })).filter((p) => p.g != null);
  const sum = parts.reduce((s, p) => s + p.g * p.kcal, 0);
  const macroCard = h("section", { class: "card card-pad" }, h("div", { class: "card-title" }, h("h2", null, "Kalori nereden geliyor"), h("span", { class: "hint" }, "100 gramda")));
  if (sum > 0) {
    macroCard.append(
      h("div", { class: "segbar tall", role: "img", "aria-label": parts.map((p) => `${p.ad} %${Math.round((p.g * p.kcal / sum) * 100)}`).join(", ") },
        parts.filter((p) => p.g > 0).map((p) => { const share = (p.g * p.kcal) / sum; const seg = h("i", { style: { width: share * 100 + "%", background: p.color }, tabindex: "0" }, share >= 0.13 ? `%${Math.round(share * 100)}` : "");
          tip(seg, () => tipLines(`%${Math.round(share * 100)} · ${fmt(p.g * p.kcal)} kcal`, `${p.ad}: 100 gramda ${fmt(p.g, 1)} g`)); return seg; })),
      h("div", { class: "legend" }, parts.map((p) => h("span", null, h("i", { class: "swatch", style: { background: p.color } }), p.ad, h("b", null, `${fmt(p.g, 1)} g`))),
        f.lif_100g != null ? h("span", null, "Lif", h("b", null, `${fmt(f.lif_100g, 1)} g`)) : null));
  } else macroCard.append(h("p", { class: "muted" }, "Bu yemek için makro değerleri yok."));

  // kaynak karsilastirmasi: yatay cubuklar, secilen kaynak vurgulu
  const src = f.kaynaklar || {};
  const rows = ["tarif", "turkomp", "model", "hazir_tablo", "tarif_model_ort"].filter((k) => src[k] && src[k].kcal != null).map((k) => ({ k, v: src[k].kcal, d: src[k] }));
  const max = Math.max(1, ...rows.map((r) => r.v));
  const srcCard = h("section", { class: "card card-pad" },
    h("div", { class: "card-title" }, h("h2", null, "Bu değer nereden geliyor?"), guvenBadge(f.guven)),
    h("p", { class: "soft", style: { marginBottom: "14px" } }, `Kullanılan değer: ${fmt(f.kcal_100g)} kcal / 100 g. Dayanak: ${f.dayanak || "–"}.`,
      src.tarif && src.tarif.p25 != null ? ` Tariflerin yarısı ${fmt(src.tarif.p25)}–${fmt(src.tarif.p75)} kcal arasında.` : ""),
    h("div", { class: "bars" }, rows.map((r) => {
      const note = r.k === "tarif" ? `${fmt(r.d.n)} tarif` : r.k === "turkomp" ? `${r.d.n} kayıt` : r.k === "hazir_tablo" ? (r.d.ad || "") : "";
      const track = h("div", { class: "bar-track", tabindex: "0" }, h("div", { class: "bar-fill" + (r.k === f.kaynak ? " accent" : ""), style: { width: (r.v / max) * 78 + "%" } }),
        h("span", { class: "bar-val" }, `${fmt(r.v)} `, h("small", null, "kcal")));
      tip(track, () => tipLines(`${fmt(r.v)} kcal / 100 g`, KAYNAK_AD[r.k] + (note ? ` · ${note}` : "") + (r.k === f.kaynak ? " · kullanılan değer" : "")));
      return h("div", { class: "bar-row" }, h("div", { class: "lab" }, KAYNAK_AD[r.k], note ? h("small", null, ` · ${note}`) : null), track);
    })),
    h("details", { class: "table-view" }, h("summary", null, "Tablo olarak göster"),
      h("div", { class: "table-wrap" }, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "Kaynak"), h("th", { class: "r" }, "kcal"), h("th", { class: "r" }, "Protein"), h("th", { class: "r" }, "Karb."), h("th", { class: "r" }, "Yağ"))),
        h("tbody", null, rows.map((r) => h("tr", null, h("td", null, KAYNAK_AD[r.k] + (r.k === f.kaynak ? " (kullanılan)" : "")), h("td", { class: "r" }, fmt(r.v)),
          h("td", { class: "r" }, fmt(r.d.protein, 1)), h("td", { class: "r" }, fmt(r.d.karb, 1)), h("td", { class: "r" }, fmt(r.d.yag, 1)))))))));

  const right = h("div", { class: "stack" },
    h("div", null,
      h("div", { class: "row" }, h("span", { class: "chip" }, f.tip_ad), h("span", { class: "chip outline" }, f.grup_ad)),
      h("h1", { style: { marginTop: "10px" } }, f.ad),
      h("div", { class: "kcal-hero" }, kcalB, sub),
      h("div", { class: "row", style: { marginTop: "10px" } }, portionSeg, h("label", { class: "row muted", style: { gap: "6px" } }, gIn, "gram"))),
    macroCard, srcCard);

  if (f.ornek_tarif && f.ornek_tarif.malzemeler?.length) {
    const t = f.ornek_tarif;
    right.append(h("section", { class: "card card-pad" },
      h("div", { class: "card-title" }, h("h2", null, "Tipik tarif"), h("span", { class: "hint" }, `${fmt(t.kisi)} kişilik · ${fmt(t.kcal_porsiyon)} kcal / porsiyon`)),
      h("p", { class: "soft", style: { marginBottom: "10px" } }, t.baslik, " · bu yemeğin tarifleri içinde kalorisi ortancaya en yakın olan."),
      ingredientTable(t.malzemeler.map((m) => ({ raw: m.metin, canonical: m.malzeme, grams: m.gram, kcal: m.kcal }))),
      h("p", { style: { marginTop: "12px" } }, h("a", { class: "link", href: `#/tarifler?dish=${encodeURIComponent(f.key)}` }, "Bu yemeğin bütün tariflerini gör"))));
  }
  const g = f.gorsel || {};
  right.append(h("section", { class: "card card-pad" },
    h("div", { class: "card-title" }, h("h2", null, "Eğitim verisinde")),
    h("dl", { class: "kv" },
      h("dt", null, "Tekil fotoğraf"), h("dd", null, fmt(g.n)),
      h("dt", null, "Kutu etiketi olan"), h("dd", null, fmt(g.kutulu)),
      f.model ? [h("dt", null, "Test setinde doğru tanınma"), h("dd", null, `%${fmt(f.model.recall, 1)}`)] : null)));

  root.append(h("div", { class: "detail" }, h("div", { class: "gallery" }, h("div", { class: "main" }, imgs.length ? main : null), imgs.length > 1 ? thumbs : null), right));
}

const METHOD_AD = { kutle: "gram yazılı", hacim: "ml yazılı", bardak: "bardak ölçüsü", kasik: "kaşık ölçüsü", birim: "adet / birim", sabit: "sabit ölçü",
  not_birim: "parantezdeki gram", not_toplam: "parantezdeki gram", varsayilan: "miktar yazılmamış, varsayılan", yaglama: "yağlama payı",
  bulama: "bulama payı", haslama_suyu: "haşlama suyu (sayılmaz)", un_tahmini: "aldığı kadar: tahmin", kizartma_yagi: "emilen kızartma yağı" };
function ingredientTable(lines) {
  const total = lines.reduce((s, l) => s + (l.kcal || 0), 0);
  return h("div", { class: "table-wrap" }, h("table", null,
    h("thead", null, h("tr", null, h("th", null, "Malzeme (tarifte yazdığı gibi)"), h("th", null, "Eşleşen"), h("th", { class: "r" }, "Gram"), h("th", { class: "r" }, "kcal"))),
    h("tbody", null, lines.map((l) => h("tr", null,
      h("td", null, l.raw, l.method && METHOD_AD[l.method] && !["kutle", "bardak", "kasik", "birim"].includes(l.method) ? h("div", { class: "method" }, METHOD_AD[l.method]) : null),
      h("td", { class: "soft" }, l.canonical || h("span", { class: "muted" }, "çözülemedi")),
      h("td", { class: "r" }, l.grams == null ? "–" : fmt(l.grams)), h("td", { class: "r" }, l.kcal == null ? "–" : fmt(l.kcal))))),
    h("tfoot", null, h("tr", null, h("td", { colspan: "3" }, "Toplam"), h("td", { class: "r" }, fmt(total))))));
}

// ---------------------------------------------------------------- tarifler
function renderTarifler(root, params) {
  const st = state.recipes;
  if (params.has("q")) st.q = params.get("q");
  st.dish = params.get("dish") || "";
  const list = h("div", { class: "recipes" });
  const info = h("p", { class: "muted", style: { margin: "0 2px 12px" } });
  const dishFood = st.dish && state.byKey.get(st.dish);
  const run = async () => {
    if (!st.q.trim() && !st.dish) { info.textContent = ""; list.replaceChildren(h("div", { class: "card empty" }, h("strong", null, "Bir tarif ara"), "Örneğin: karnıyarık, mercimek çorbası, ıslak kek.")); return; }
    try {
      const rows = await api(`/api/recipes/search?q=${encodeURIComponent(st.q)}&dish=${encodeURIComponent(st.dish)}&limit=40`);
      info.textContent = rows.length ? `${rows.length} tarif gösteriliyor; güveni yüksek olanlar önce.` : "";
      list.replaceChildren(...(rows.length ? rows.map(recipeRow) : [h("div", { class: "card empty" }, h("strong", null, "Tarif bulunamadı"), "Başka bir sözcük dene.")]));
    } catch (e) { list.replaceChildren(h("div", { class: "notice err", role: "alert" }, icon("alert"), h("div", null, e.message))); }
  };
  root.append(
    h("div", { class: "page-head" }, h("div", null, h("h1", null, "Tarifler"),
      h("p", null, "257 bin tarifin her biri için kalori, malzemeler tek tek grama çevrilerek hesaplandı. Bir tarifi açınca hesabın dökümünü görürsün."))),
    h("div", { class: "toolbar" },
      h("div", { class: "field", style: { maxWidth: "460px" } }, icon("search", 18), h("input", { class: "input", type: "search", placeholder: "Tarif ara", value: st.q, "aria-label": "Tarif ara",
        oninput: debounce((e) => { st.q = e.target.value; run(); }, 260) })),
      dishFood ? h("span", { class: "chip on" }, dishFood.ad, h("a", { href: "#/tarifler", "aria-label": "Filtreyi kaldır", style: { display: "inline-grid", color: "inherit" } }, icon("close", 14))) : null),
    info, list);
  run();
}
function recipeRow(r) {
  const box = h("div", { class: "recipe" });
  let open = null;
  const btn = h("button", { type: "button", "aria-expanded": "false", onclick: async () => {
    if (open) { open.remove(); open = null; btn.setAttribute("aria-expanded", "false"); return; }
    open = h("div", { class: "open" }, h("p", { class: "muted", style: { padding: "12px 0" } }, "Yükleniyor…"));
    box.append(open); btn.setAttribute("aria-expanded", "true");
    try {
      const d = await api(`/api/recipes/${encodeURIComponent(r.id)}`);
      const bits = [];
      if (d.servings) bits.push(`${fmt(d.servings)} kişilik`);
      bits.push(`toplam ${fmt(d.total_kcal)} kcal`);
      bits.push(`protein ${fmt(d.protein)} g · karbonhidrat ${fmt(d.carb)} g · yağ ${fmt(d.fat)} g`);
      setKids(open,
        h("p", { class: "soft", style: { padding: "12px 0 8px" } }, bits.join(" · ")),
        d.site_kcal ? h("p", { class: "fine", style: { margin: "0 0 10px" } }, `Tarifin yayımlandığı sitenin verdiği değer: ${fmt(d.site_kcal)} kcal / porsiyon.`) : null,
        ingredientTable(d.lines));
    } catch (e) { open.replaceChildren(h("div", { class: "notice err" }, icon("alert"), h("div", null, e.message))); }
  } },
    h("div", null, h("div", { class: "t" }, r.title),
      h("div", { class: "m" }, guvenBadge(r.confidence), r.servings ? h("span", null, `${fmt(r.servings)} kişilik`) : h("span", null, "kişi sayısı yok"), h("span", null, `${r.n_lines} malzeme`))),
    h("div", { class: "k" }, h("b", null, r.kcal_serving ? fmt(r.kcal_serving) : fmt(r.total_kcal)), h("span", null, r.kcal_serving ? "kcal / porsiyon" : "kcal toplam")));
  box.append(btn);
  return box;
}

// ---------------------------------------------------------------- veri seti
function katNot(kat) {
  const by = Object.fromEntries((kat || []).map((c) => [c.kategori, c.oran_medyan]));
  if (by["Çorba"] == null || by["Et"] == null) return "";
  return ` Kişi başı tabakla yenen yemeklerde fark küçük (çorba ${fmt(by["Çorba"], 2)}, et yemeği ${fmt(by["Et"], 2)} kat); börek, kurabiye ve şerbetli tatlıda siteler dilim ya da adet kalorisi verdiği için karşılaştırma aynı şeyi ölçmüyor.`;
}

async function renderVeri(root) {
  let d;
  try { d = await api("/api/dataset"); } catch (e) { root.append(h("div", { class: "card empty" }, h("strong", null, "Veri özeti yüklenemedi"), e.message)); return; }
  const g = d.gorsel || {}, t = d.tarif || {}, m = d.model || {}, val = d.dogrulama || {};
  const guv = t.guven || {};
  const tile = (l, v, s) => h("div", { class: "card tile" }, h("div", { class: "l" }, l), h("div", { class: "v" }, v), s ? h("div", { class: "s" }, s) : null);
  root.append(
    h("div", { class: "page-head" }, h("div", null, h("h1", null, "Veri seti"),
      h("p", null, "Uygulamanın dayandığı verinin durumu: tarifler, kalori hesabı, fotoğraflar ve ilk modelin başarısı."))),
    h("div", { class: "tiles" },
      tile("Tarif", fmt(t.toplam), `${fmt(t.satir?.satir)} malzeme satırı`),
      tile("Kalorisi güvenle hesaplanan", fmt((guv.yuksek || 0) + (guv.orta || 0)), `yüksek ${fmt(guv.yuksek)} · orta ${fmt(guv.orta)}`),
      tile("Tanınan yemek sınıfı", fmt(g.classes), `${fmt((d.yemek?.tip || {}).turk_yemegi)} Türk yemeği`),
      tile("Tekil fotoğraf", fmt(g.kept_images), `${fmt(g.files_total)} dosyadan`),
      tile("İlk tahmin doğruluğu", m.test_top1 != null ? `%${fmt(m.test_top1, 1)}` : "–", m.test_top3 != null ? `ilk üçte %${fmt(m.test_top3, 1)}` : "")));

  // kalori hesabi
  const cov = t.satir ? (t.satir.grama_cevrilen / t.satir.satir) * 100 : null;
  const v1 = val.guven_yuksek || val.tum;
  const calCard = h("section", { class: "card card-pad" }, h("div", { class: "card-title" }, h("h2", null, "Kalori hesabı")),
    h("dl", { class: "kv" },
      h("dt", null, "Grama çevrilebilen malzeme satırı"), h("dd", null, cov != null ? `%${fmt(cov, 1)}` : "–"),
      h("dt", null, "Malzeme tablosu"), h("dd", null, `${fmt(d.malzeme_tablosu?.n)} malzeme`),
      h("dt", null, "Besin değeri TürKomp'tan gelen satır payı"), h("dd", null, d.malzeme_tablosu?.kaynak_satir_payi?.turkomp != null ? `%${fmt(d.malzeme_tablosu.kaynak_satir_payi.turkomp, 1)}` : "–"),
      h("dt", null, "Kişi sayısı bilinen tarif"), h("dd", null, fmt(t.kisi_sayisi_olan))),
    v1 ? h("p", { class: "soft", style: { marginTop: "14px" } },
      `Sağlama: ${fmt(v1.n)} tarifte hesaplanan porsiyon kalorisi, tarifin yayımlandığı sitenin verdiği değerle karşılaştırıldı. Hesap ortanca olarak sitenin ${fmt(v1.oran_medyan, 2)} katı; tariflerin %${fmt(v1.icinde_33, 0)}'i ±%33 içinde, %${fmt(v1.icinde_2x, 0)}'i iki kat içinde.`,
      katNot(val.kategori)) : null,
    val.kategori?.length ? h("details", { class: "table-view" }, h("summary", null, "Kategoriye göre göster"),
      h("div", { class: "table-wrap" }, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "Kategori"), h("th", { class: "r" }, "Tarif"), h("th", { class: "r" }, "Hesap / site (ortanca)"))),
        h("tbody", null, val.kategori.map((c) => h("tr", null, h("td", null, c.kategori), h("td", { class: "r" }, fmt(c.n)), h("td", { class: "r" }, fmt(c.oran_medyan, 2)))))))) : null);

  // fotograf seti: bolme (ince bolmeli cubuk + rakamlar)
  const sp = g.split || {};
  const spParts = [["train", "Eğitim", "var(--series-1)"], ["val", "Doğrulama", "var(--series-2)"], ["test", "Test", "var(--series-3)"]].map(([k, ad, c]) => ({ ad, c, n: sp[k] || 0 }));
  const spSum = spParts.reduce((s, p) => s + p.n, 0) || 1;
  const ex = g.excluded || {};
  const imgCard = h("section", { class: "card card-pad" }, h("div", { class: "card-title" }, h("h2", null, "Fotoğraf seti")),
    h("p", { class: "soft", style: { marginBottom: "12px" } }, `${fmt(g.files_total)} dosya → ${fmt(g.unique_images)} tekil görsel → ${fmt(g.kept_images)} kullanılan. Aynı fotoğrafın kopyaları tek kayda indirildi ve hep aynı bölüme düşüyor.`),
    h("div", { class: "segbar", role: "img", "aria-label": spParts.map((p) => `${p.ad} ${fmt(p.n)}`).join(", ") }, spParts.map((p) => h("i", { style: { width: (p.n / spSum) * 100 + "%", background: p.c } }))),
    h("div", { class: "split-rows" }, spParts.map((p) => h("div", null, h("span", { class: "swatch", style: { background: p.c } }), h("span", null, p.ad), h("b", { class: "num" }, fmt(p.n))))),
    h("dl", { class: "kv", style: { marginTop: "14px" } },
      h("dt", null, "Kutu etiketi olan görsel"), h("dd", null, fmt(g.with_box)),
      h("dt", null, "Sınıf başına görsel (en az · ortanca · en çok)"), h("dd", null, `${fmt(g.per_class?.min)} · ${fmt(g.per_class?.median)} · ${fmt(g.per_class?.max)}`),
      h("dt", null, "Dışlanan: yazarların elediği"), h("dd", null, fmt(ex.yazar_temizliginde_elenmis || 0)),
      h("dt", null, "Dışlanan: iki sınıfta birden geçen"), h("dd", null, fmt(ex.etiket_celiskisi || 0)),
      h("dt", null, "Kısa kenar (ortanca)"), h("dd", null, `${fmt(g.short_side?.median)} piksel`)));
  root.append(h("div", { class: "two", style: { marginBottom: "16px" } }, calCard, imgCard));

  // model
  if (m.test_top1 != null) {
    const conf = m.top_confusions || [];
    root.append(h("section", { class: "card card-pad", style: { marginBottom: "16px" } },
      h("div", { class: "card-title" }, h("h2", null, "İlk model"), h("span", { class: "hint" }, m.model || "")),
      h("p", { class: "soft", style: { marginBottom: "12px" } }, `Test seti: ${fmt(m.test)} fotoğraf, ${fmt(m.classes)} sınıf. İlk tahmin %${fmt(m.test_top1, 1)}, ilk üç %${fmt(m.test_top3, 1)}, ilk beş %${fmt(m.test_top5, 1)} doğru. Fotoğrafın tamamını tek yemek sayar; birden çok yemeği ayırmak için segmentasyon modeli gerekiyor.`),
      conf.length ? h("div", { class: "table-wrap" }, h("table", null,
        h("thead", null, h("tr", null, h("th", null, "En çok karışan çiftler: gerçek"), h("th", null, "Modelin dediği"), h("th", { class: "r" }, "Adet"), h("th", { class: "r" }, "Sınıfın payı"))),
        h("tbody", null, conf.slice(0, 10).map((c) => h("tr", null, h("td", null, state.byKey.get(c.gercek)?.ad || c.gercek), h("td", null, state.byKey.get(c.tahmin)?.ad || c.tahmin),
          h("td", { class: "r" }, fmt(c.adet)), h("td", { class: "r" }, `%${fmt(c.gercek_orani, 1)}`)))))) : null));
  }

  // siniflar tablosu (siralanabilir; cubuk + rakam)
  const rows = d.siniflar || [];
  const maxN = Math.max(1, ...rows.map((r) => r.n));
  const body = h("tbody");
  const cs = state.classSort;
  const drawRows = () => {
    const q = fold(state.classQ);
    const list = rows.filter((r) => !q || fold(r.ad).includes(q)).slice().sort((a, b) => {
      const va = a[cs.col], vb = b[cs.col];
      return (typeof va === "string" ? fold(va).localeCompare(fold(vb)) : (va ?? -1) - (vb ?? -1)) * cs.dir;
    });
    body.replaceChildren(...list.map((r) => {
      const bar = h("div", { class: "mini", tabindex: "0" }, h("i", { style: { width: (r.n / maxN) * 120 + "px" } }), h("span", null, fmt(r.n)));
      tip(bar, () => tipLines(`${fmt(r.n)} fotoğraf`, `${r.ad}: eğitim ${fmt(r.train)}, doğrulama ${fmt(r.val)}, test ${fmt(r.test)}`));
      return h("tr", null, h("td", null, h("a", { class: "link", href: `#/yemek/${r.key}` }, r.ad)), h("td", { class: "soft" }, TIP_AD[r.tip] || r.tip), h("td", null, bar),
        h("td", { class: "r" }, fmt(r.kutulu)), h("td", { class: "r" }, r.recall == null ? "–" : `%${fmt(r.recall, 1)}`));
    }));
  };
  const th = (label, col, cls) => h("th", { class: cls || "" }, h("button", { type: "button", onclick: () => { cs.dir = cs.col === col ? -cs.dir : (col === "ad" ? 1 : -1); cs.col = col; drawRows(); } }, label, icon("sort", 13)));
  root.append(h("section", { class: "card card-pad" },
    h("div", { class: "card-title" }, h("h2", null, "Sınıflar"),
      h("div", { class: "field", style: { maxWidth: "240px" } }, icon("search", 16), h("input", { class: "input sm", type: "search", placeholder: "Sınıf ara", value: state.classQ, "aria-label": "Sınıf ara", style: { paddingLeft: "34px" }, oninput: (e) => { state.classQ = e.target.value; drawRows(); } }))),
    h("div", { class: "table-wrap" }, h("table", null,
      h("thead", null, h("tr", null, th("Sınıf", "ad"), h("th", null, "Tür"), th("Fotoğraf", "n"), th("Kutulu", "kutulu", "r"), th("Testte doğru", "recall", "r"))), body))));
  drawRows();

  root.append(h("section", { class: "card card-pad", style: { marginTop: "16px" } }, h("div", { class: "card-title" }, h("h2", null, "Bilinen sınırlar")),
    h("ul", { class: "plain" },
      h("li", null, "Türk yemeği fotoğraflarının çoğu 256 piksel; telefon fotoğraflarıyla arasında fark var. Gerçek sofralardan çekilmiş fotoğraf toplanmalı."),
      h("li", null, "Fotoğraflar tek yemek içeriyor; birden çok yemeğin maskesi (segmentasyon etiketi) henüz yok."),
      h("li", null, "Kalori değerleri tahmindir: tarifler ev ölçüleriyle yazılmış, porsiyon büyüklüğü kişiden kişiye değişir."),
      h("li", null, "Birbirine çok benzeyen sınıflar (çorbalar, börek türleri) fotoğraftan güvenle ayrılamıyor."))));
}

// ---------------------------------------------------------------- yonlendirme
const view = $("#view");
let renderSeq = 0;
async function render() {
  const seq = ++renderSeq;
  const [path, query] = (location.hash.replace(/^#\/?/, "") || "analiz").split("?");
  const params = new URLSearchParams(query || "");
  const [page, arg] = path.split("/");
  const tab = page === "yemek" ? "yemekler" : page;
  document.querySelectorAll(".tabs a").forEach((a) => (a.dataset.tab === tab ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
  const root = document.createDocumentFragment();
  const holder = h("div");
  if (page === "yemekler") renderYemekler(holder);
  else if (page === "yemek") await renderYemek(holder, decodeURIComponent(arg || ""));
  else if (page === "tarifler") renderTarifler(holder, params);
  else if (page === "veri") await renderVeri(holder);
  else renderAnaliz(holder);
  if (seq !== renderSeq) return;                                   // bu sirada baska bir sayfaya gecildi
  root.append(...holder.childNodes);
  view.replaceChildren(root);
  tipEl.hidden = true;
}
window.addEventListener("hashchange", () => { render(); scrollTo(0, 0); });

$("#filePick").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) analyze(f); });
$("#fileCam").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) analyze(f); });
document.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/")); if (f) analyze(f); });
$("#themeToggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem("sofra-tema", next); } catch (e) { /* yok say */ }
});

(async function init() {
  try {
    const [health, cat] = await Promise.all([api("/api/health"), api("/api/catalog")]);
    state.health = health; state.catalog = cat; state.byKey = new Map(cat.map((f) => [f.key, f]));
    const ids = (health.motorlar || []).map((m) => m.id);
    if (!ids.includes(state.engine)) state.engine = ids[0] || "grok";
    if (!health.grok && health.yerel && state.engine !== "yerel") state.engine = "yerel";
  } catch (e) {
    state.error = "Sunucuya ulaşılamadı: " + e.message;
  }
  render();
})();
