// Small SVG charts: hover readout on every mark and a table view for every chart.
export const C = {blue: '#338ced', orange: '#e76624', aqua: '#00a888', ink: '#efefef', ink2: '#a3a3a3', grid: '#303030', surface: '#191919'};
const NS = 'http://www.w3.org/2000/svg';
export const el = (t, a = {}, ...kids) => { const e = document.createElement(t); for (const k in a) k === 'class' ? e.className = a[k] : k.startsWith('on') ? e.addEventListener(k.slice(2), a[k]) : a[k] !== undefined && e.setAttribute(k, a[k]); e.append(...kids.filter(k => k !== null && k !== undefined)); return e; };
const s = (t, a = {}, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt !== undefined) e.textContent = txt; return e; };
export const num = (v, d = 1) => v === null || v === undefined || Number.isNaN(v) ? 'n/a' : Number(v).toLocaleString('en', {maximumFractionDigits: d, minimumFractionDigits: 0});
export const si = v => { const a = Math.abs(v); return a >= 1e9 ? num(v / 1e9, 2) + ' GW' : a >= 1e6 ? num(v / 1e6, 1) + ' MW' : a >= 1e3 ? num(v / 1e3, 1) + ' kW' : num(v, 0) + ' W'; };

const tipEl = () => document.getElementById('tip');
export function tip(ev, title, rows) {
  const t = tipEl(); t.replaceChildren(el('b', {}, title), ...rows.map(r => el('div', {}, r[0] + ' ', el('span', {}, r[1]))));
  t.hidden = false; const w = t.offsetWidth, h = t.offsetHeight;
  t.style.left = Math.min(ev.clientX + 14, innerWidth - w - 8) + 'px'; t.style.top = Math.max(8, Math.min(ev.clientY + 14, innerHeight - h - 8)) + 'px';
}
export const untip = () => { tipEl().hidden = true; };

function ticks(lo, hi, n = 5) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p, st = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p, o = [];
  for (let v = Math.ceil(lo / st - 1e-9) * st; v <= hi + st * 1e-6; v += st) o.push(Math.abs(v) < st * 1e-6 ? 0 : v); return o;
}
const watched = new Map();
const ro = new ResizeObserver(es => es.forEach(e => { const f = watched.get(e.target); if (f && e.contentRect.width > 40 && Math.abs(e.contentRect.width - (f.w || 0)) > 2) { f.w = e.contentRect.width; f.draw(); } }));
function mount(host, draw, head, body) {
  const old = host._table; let box = host.querySelector(':scope>.plot');
  if (!box) { box = el('div', {class: 'plot'}); host.replaceChildren(box); }
  host._table = old || false;
  const render = () => { box.replaceChildren(); if (host._table) { const t = el('table', {}, el('tr', {}, ...head.map(h => el('th', {}, h)))); body().slice(0, 400).forEach(r => t.append(el('tr', {}, ...r.map(c => el('td', {}, String(c)))))); box.append(el('div', {class: 'scroll tall'}, t)); } else draw(box);
    box.append(el('button', {class: 'tbtn', type: 'button', onclick: () => { host._table = !host._table; render(); }}, host._table ? 'Show chart' : 'Show table')); };
  watched.set(host, {draw: render, w: host.clientWidth}); ro.observe(host); render();
}
const legend = items => el('div', {class: 'legend'}, ...items.map(i => el('span', {class: 'swatch'}, (() => { const k = el('i', {class: i.line ? 'l' : ''}); k.style.background = i.color; return k; })(), i.name)));

// series: [{name,color,points:[[x,y,meta]],line,dots}]
export function xy(host, o) {
  const all = o.series.flatMap(q => q.points); if (!all.length) { host.replaceChildren(el('p', {class: 'hint'}, o.empty || 'No experiments of this kind yet. Start research to fill this chart.')); return; }
  const fx = o.fx || (v => num(v, 2)), fy = o.fy || (v => num(v, 2));
  mount(host, box => {
    const W = Math.max(box.clientWidth || host.clientWidth, 260), H = o.h || 240, m = {l: 52, r: 16, t: 12, b: 42}, svg = s('svg', {viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': o.label || ''});
    const lx = v => o.xlog ? Math.log10(v) : v; const xs = all.map(p => lx(p[0])).concat((o.refs || []).filter(r => r.x !== undefined).map(r => lx(r.x))), ys = all.map(p => p[1]).filter(v => v !== null);
    let x0 = o.x0 !== undefined ? lx(o.x0) : Math.min(...xs), x1 = o.x1 !== undefined ? lx(o.x1) : Math.max(...xs); if (x0 === x1) { x0 -= .5; x1 += .5; }
    let y0 = o.y0 !== undefined ? o.y0 : Math.min(...ys), y1 = o.y1 !== undefined ? o.y1 : Math.max(...ys); if (y0 === y1) y1 = y0 + 1;
    if (o.y1 === undefined) { const t = ticks(y0, y1), st = t[1] - t[0]; y1 = Math.max(y1, Math.ceil(y1 / st - 1e-9) * st); }
    const X = v => m.l + (lx(v) - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    ticks(y0, y1).forEach(v => { svg.append(s('line', {x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: C.grid}), s('text', {x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end'}, (o.ty || fy)(v))); });
    const xt = o.xlog ? Array.from({length: Math.floor(x1) - Math.ceil(x0) + 1}, (_, i) => 10 ** (Math.ceil(x0) + i)) : ticks(x0, x1, W < 420 ? 4 : 7); let last = -99;
    xt.forEach(v => { const px = X(v), lab = (o.tx || fx)(v); if (px - last < lab.length * 7 + 12 || px > W - m.r + 2) return; last = px; svg.append(s('line', {x1: px, x2: px, y1: H - m.b, y2: H - m.b + 4, stroke: C.grid}), s('text', {x: px, y: H - m.b + 17, 'text-anchor': 'middle'}, lab)); });
    svg.append(s('text', {x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle'}, o.xl));
    (o.refs || []).forEach(r => { if (r.y !== undefined) svg.append(s('line', {x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: C.ink2, 'stroke-width': 1.5, 'stroke-dasharray': '6 4'}), s('text', {x: W - m.r, y: Y(r.y) - 5, 'text-anchor': 'end', class: 'v'}, r.name));
      else { const px = X(r.x), right = px < W * .6; svg.append(s('line', {x1: px, x2: px, y1: m.t, y2: H - m.b, stroke: C.ink2, 'stroke-width': 1.5, 'stroke-dasharray': '6 4'}), s('text', {x: px + (right ? 6 : -6), y: m.t + 10, 'text-anchor': right ? 'start' : 'end', class: 'v'}, r.name)); } });
    const hit = [];
    o.series.forEach(q => { const p = q.points.filter(a => a[1] !== null);
      if (q.line) svg.append(s('path', {d: p.map((a, i) => (i && !(o.gap && a[0] - p[i - 1][0] > o.gap) ? 'L' : 'M') + X(a[0]).toFixed(1) + ' ' + Y(a[1]).toFixed(1)).join(''), fill: 'none', stroke: q.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round'}));
      p.forEach(a => { hit.push({x: X(a[0]), y: Y(a[1]), q, a}); if (q.dots) svg.append(s('circle', {cx: X(a[0]), cy: Y(a[1]), r: q.r || 4, fill: q.color, stroke: C.surface, 'stroke-width': 1, 'fill-opacity': q.op || 1})); }); });
    const mark = s('circle', {r: 6, fill: 'none', stroke: C.ink, 'stroke-width': 2, visibility: 'hidden'}); svg.append(mark);
    const near = ev => { const b = svg.getBoundingClientRect(), k = W / b.width, px = (ev.clientX - b.left) * k, py = (ev.clientY - b.top) * k; let g = null, d = 1e9; for (const h of hit) { const e = (h.x - px) ** 2 + (h.y - py) ** 2 * (o.series.some(q => q.line) ? .15 : 1); if (e < d) { d = e; g = h; } } return d < 3600 ? g : null; };
    svg.addEventListener('pointermove', ev => { const g = near(ev); if (!g) { mark.setAttribute('visibility', 'hidden'); untip(); return; } mark.setAttribute('visibility', 'visible'); mark.setAttribute('cx', g.x); mark.setAttribute('cy', g.y);
      const same = o.series.some(q => q.line) ? hit.filter(h => h.a[0] === g.a[0]) : [g]; tip(ev, (o.xname ? o.xname + ' ' : '') + fx(g.a[0]), same.map(h => [fy(h.a[1]), h.q.name])); });
    svg.addEventListener('pointerleave', () => { untip(); mark.setAttribute('visibility', 'hidden'); });
    if (o.click) { svg.style.cursor = 'pointer'; svg.addEventListener('click', ev => { const g = near(ev); if (g) o.click(g.a); }); }
    if (o.series.length > 1) box.append(legend(o.series)); box.append(el('div', {class: 'hint', style: 'margin:0'}, o.yl), svg);
  }, [o.xl, 'Series', o.yl], () => o.series.flatMap(q => q.points.map(a => [fx(a[0]), q.name, a[1] === null ? 'n/a' : fy(a[1])])));
}

// rows: [{label,value,note,color}]
export function bars(host, o) {
  if (!o.rows.length) { host.replaceChildren(el('p', {class: 'hint'}, o.empty || 'Nothing recorded yet.')); return; }
  const f = o.f || (v => num(v, 2));
  mount(host, box => {
    const W = Math.max(box.clientWidth || host.clientWidth, 260), rh = 30, lw = Math.min(W * .56, 270), H = o.rows.length * rh + (o.ref ? 22 : 6), mx = o.max || Math.max(...o.rows.map(r => r.value), 1e-9), svg = s('svg', {viewBox: `0 0 ${W} ${H}`, height: H, role: 'img', 'aria-label': o.label || ''}), X = v => lw + v / mx * (W - lw - 58), y0 = o.ref ? 18 : 0;
    o.rows.forEach((r, i) => { const y = y0 + i * rh, w = Math.max(X(r.value || 0) - lw, 0), g = s('g', {tabindex: 0}); const max = Math.floor(lw / 6.1);
      g.append(s('rect', {x: 0, y, width: W, height: rh, fill: 'transparent'}), s('text', {x: lw - 10, y: y + 19, 'text-anchor': 'end', class: 'v'}, r.label.length > max ? r.label.slice(0, max - 1) + '\u2026' : r.label), s('path', {d: w < 1 ? `M${lw} ${y + 7}h1.5v16h-1.5z` : `M${lw} ${y + 7}h${Math.max(w - 4, 0)}q4 0 4 4v8q0 4 -4 4h${-Math.max(w - 4, 0)}z`, fill: r.color || C.blue}), s('text', {x: lw + w + 7, y: y + 19, class: 'v'}, r.value === null ? 'none' : f(r.value)));
      const show = ev => tip(ev.clientX ? ev : {clientX: g.getBoundingClientRect().left + lw, clientY: g.getBoundingClientRect().top}, r.label, [[r.value === null ? 'none' : f(r.value), r.note || '']]); g.addEventListener('pointermove', show); g.addEventListener('focus', show); g.addEventListener('pointerleave', untip); g.addEventListener('blur', untip); if (r.click) { g.style.cursor = 'pointer'; g.addEventListener('click', r.click); } svg.append(g); });
    if (o.ref) svg.append(s('line', {x1: X(o.ref.v), x2: X(o.ref.v), y1: 14, y2: H, stroke: C.ink2, 'stroke-width': 1.5, 'stroke-dasharray': '6 4'}), s('text', {x: X(o.ref.v), y: 10, 'text-anchor': 'middle', class: 'v'}, o.ref.name));
    if (o.legend) box.append(legend(o.legend)); box.append(svg);
  }, ['Item', 'Value', 'Note'], () => o.rows.map(r => [r.label, r.value === null ? 'none' : f(r.value), r.note || '']));
}
export {legend};
