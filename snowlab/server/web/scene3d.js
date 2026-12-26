// 3-D view of a stored simulation.  True scale in metres.  x = along the wind, y = up, z = across the wind.
import * as THREE from './vendor/three.module.min.js';
import {OrbitControls} from './vendor/OrbitControls.js';

const dec8 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const dec16 = s => new Uint16Array(dec8(s).buffer);
export function unpack(f) { const d = dec8(f.data), k = (f.hi - f.lo) / 255; return {shape: f.shape, raw: d, lo: f.lo, hi: f.hi, at: (t, i, j) => f.lo + k * d[(t * f.shape[1] + i) * f.shape[2] + j]}; }

// Diverging blue-grey-red for signed fields, single-hue ramps for magnitudes.
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const RAMP = {
  div: ['#8fc4ff', '#338ced', '#1f4f86', '#383838', '#7d3130', '#dc3c3d', '#ffa9a3'].map(hex),
  seq: ['#191919', '#123a5e', '#1b64be', '#338ced', '#9ccbff'].map(hex),
};
export function color(ramp, u) { const r = RAMP[ramp], x = Math.min(Math.max(u, 0), 1) * (r.length - 1), i = Math.min(Math.floor(x), r.length - 2), f = x - i; return r[i].map((v, k) => Math.round(v + (r[i + 1][k] - v) * f)); }
export const VAR = {
  T: {ramp: 'div', unit: '\u00b0C', name: 'Temperature', lo: -12, hi: 12}, dT: {ramp: 'div', unit: 'K', name: 'Change from undisturbed air', lo: -10, hi: 10},
  rh: {ramp: 'seq', unit: '%', name: 'Relative humidity', lo: 0, hi: 110}, w: {ramp: 'div', unit: 'm/s', name: 'Vertical wind', lo: -10, hi: 10}, qc: {ramp: 'seq', unit: 'g/kg', name: 'Cloud water', lo: 0, hi: 1},
};

function label(text) {
  const c = document.createElement('canvas'), g = c.getContext('2d'), F = '600 34px "Segoe UI",system-ui,Arial,sans-serif'; g.font = F;
  c.width = Math.ceil(g.measureText(text).width) + 28; c.height = 52; g.font = F; g.fillStyle = 'rgba(11,11,11,.78)'; g.beginPath(); g.roundRect(0, 0, c.width, c.height, 12); g.fill(); g.fillStyle = '#efefef'; g.textBaseline = 'middle'; g.fillText(text, 14, 27);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: t, depthTest: false, transparent: true, sizeAttenuation: false})); s.scale.set(c.width / 2100, c.height / 2100, 1); s.renderOrder = 10; return s;
}
const puff = (() => { let t; return () => { if (t) return t; const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d'), r = g.createRadialGradient(32, 32, 0, 32, 32, 32); r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(.5, 'rgba(255,255,255,.45)'); r.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = r; g.fillRect(0, 0, 64, 64); return t = new THREE.CanvasTexture(c); }; })();

export const LAYERS = [['particles', 'Precipitation'], ['slice', 'Heat map'], ['levels', 'Melting levels'], ['wind', 'Wind'], ['clouds', 'Cloud (assumed)'], ['terrain', 'Terrain']];

export class View {
  constructor(host) {
    this.host = host; this.show = Object.fromEntries(LAYERS.map(l => [l[0], true])); this.var = 'T'; this.groups = {};
    this.r = new THREE.WebGLRenderer({antialias: true, powerPreference: 'high-performance'}); this.r.setPixelRatio(Math.min(devicePixelRatio, 2)); host.prepend(this.r.domElement);
    this.r.domElement.setAttribute('aria-label', '3-D view of the simulated atmosphere. Drag to orbit, scroll to zoom.'); this.r.domElement.setAttribute('role', 'img');
    this.s = new THREE.Scene(); this.s.background = new THREE.Color('#0a1420'); this.cam = new THREE.PerspectiveCamera(42, 1, 2, 400000);
    this.ctl = new OrbitControls(this.cam, this.r.domElement); this.ctl.enableDamping = true; this.ctl.maxPolarAngle = Math.PI * .54;
    this.s.add(new THREE.HemisphereLight(0xcfe2ff, 0x2a3326, 1.5)); const sun = new THREE.DirectionalLight(0xfff2dd, 1.6); sun.position.set(-3000, 5000, 2500); this.s.add(sun);
    this.root = new THREE.Group(); this.s.add(this.root);
    new ResizeObserver(() => this.size()).observe(host); this.size();
  }
  size() { const w = this.host.clientWidth, h = this.host.clientHeight; if (!w || !h) return; this.r.setSize(w, h); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); }
  group(k) { let g = this.groups[k]; if (g) { g.traverse(o => { o.geometry?.dispose?.(); if (o.material) { if (o.material.map && o.material.map !== puff()) o.material.map.dispose(); o.material.dispose(); } }); g.removeFromParent(); } g = this.groups[k] = new THREE.Group(); g.visible = this.show[k] !== false; return g; }
  toggle(k, on) { this.show[k] = on; if (this.groups[k]) this.groups[k].visible = on; }

  terrain(t) {
    const g = this.group('terrain'); this.s.add(g); const base = t.near[50][50];
    const mesh = (a, half, drop, inner) => {
      const n = a.length, geo = new THREE.PlaneGeometry(2 * half, 2 * half, n - 1, n - 1); geo.rotateX(-Math.PI / 2); const P = geo.attributes.position, col = new Float32Array(P.count * 3), c = new THREE.Color(), lo = new THREE.Color('#2f4a35'), mid = new THREE.Color('#6b6a4c'), hi = new THREE.Color('#a9a9a4');
      for (let i = 0; i < P.count; i++) { const v = a[Math.floor(i / n)][i % n] - base, x = P.getX(i), z = P.getZ(i); P.setY(i, v - drop); if (inner && Math.hypot(x, z) < inner) P.setY(i, -40); v < 500 ? c.lerpColors(lo, mid, Math.max(0, v) / 500) : c.lerpColors(mid, hi, Math.min(1, (v - 500) / 1500)); c.toArray(col, i * 3); }
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.computeVertexNormals(); return new THREE.Mesh(geo, new THREE.MeshLambertMaterial({vertexColors: true}));
    };
    const H = t.near_half_km * 1000; g.add(mesh(t.near, H, .5), mesh(t.wide, t.wide_half_km * 1000, 12, H * .7));
  }

  load(d) {
    this.d = d; this.T = Object.fromEntries(Object.keys(VAR).map(k => [k, unpack(d[k])])); this.p = d.particles.map(q => ({n: q.n, x: dec16(q.x16), z: dec16(q.z), y: dec8(q.y), f: dec8(q.f)}));
    const P = d.profile, top = d.top, W = d.field, half = d.Lx / 2; let mu = 0, mv = 0; P.z.forEach((z, i) => { if (z <= top) { mu += P.u[i]; mv += P.v[i]; } });
    this.heading = Math.atan2(mv, mu); this.root.rotation.y = this.heading;          // the slice is aligned with the mean wind
    // field outline and device
    const f = this.group('field'); this.root.add(f); const sq = (y, o, col = 0xffffff) => { const q = W / 2; const l = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints([[-q, -q], [q, -q], [q, q], [-q, q]].map(a => new THREE.Vector3(a[0], y, a[1]))), new THREE.LineBasicMaterial({color: col, transparent: true, opacity: o})); f.add(l); };
    const pad = new THREE.Mesh(new THREE.PlaneGeometry(W, W), new THREE.MeshBasicMaterial({color: 0xfbb315, transparent: true, opacity: .35, side: THREE.DoubleSide, depthWrite: false})); pad.rotation.x = -Math.PI / 2; pad.position.y = 3; f.add(pad); sq(3.5, 1, 0xfbb315);
    const edge = []; for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) edge.push(new THREE.Vector3(a * W / 2, 0, b * W / 2), new THREE.Vector3(a * W / 2, top, b * W / 2)); const el = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(edge), new THREE.LineDashedMaterial({color: 0xfbb315, dashSize: 25, gapSize: 25, transparent: true, opacity: .45})); el.computeLineDistances(); f.add(el);
    const dev = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({color: 0xffffff})); dev.position.set(-W / 2 - 2, 3.5, 0); f.add(dev); this.near = label('1 m device, to scale'); this.near.position.set(-W / 2 - 2, 6, 0); this.near.center.set(.5, 0); f.add(this.near);
    const l0 = label(`Target ${W} \u00d7 ${W} m`); l0.position.set(0, -60, 0); l0.center.set(.5, 1); f.add(l0); this.home = l0; this.far = undefined;
    // levels
    const lv = this.group('levels'); this.root.add(lv);
    const plane = (y, col, txt) => { if (!(y > 0) || y > top * 1.6) return; const m = new THREE.Mesh(new THREE.PlaneGeometry(d.Lx, 700), new THREE.MeshBasicMaterial({color: col, transparent: true, opacity: .13, side: THREE.DoubleSide, depthWrite: false})); m.rotation.x = -Math.PI / 2; m.position.y = y; const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({color: col})); e.rotation.x = -Math.PI / 2; e.position.y = y; const t = label(`${txt} ${Math.round(y)} m`); t.position.set(-half - 30, y, 350); t.center.set(1, .5); lv.add(m, e, t); };
    plane(P.fzl, 0x8fc4ff, 'Freezing level'); plane(P.wbz, 0x338ced, 'Snow starts to melt'); if (P.bl_top < Math.min(P.wbz, top) - 60) plane(P.bl_top, 0xd28e05, 'Boundary layer top');
    // wind arrows at true direction relative to the slice
    const wd = this.group('wind'); this.root.add(wd); for (let y = 100; y <= top; y += Math.max(200, top / 10)) { const i = P.z.findIndex(z => z >= y); if (i < 0) break; const u = P.u[i], v = P.v[i], sp = Math.hypot(u, v); if (sp < .2) continue; const a = Math.atan2(v, u) - this.heading; wd.add(new THREE.ArrowHelper(new THREE.Vector3(Math.cos(a), 0, -Math.sin(a)), new THREE.Vector3(half + 70, y, 0), 30 + sp * 16, 0xefefef, 36, 22)); }
    const wl = label(`Wind, up to ${Math.max(...P.z.map((z, i) => z <= top ? Math.hypot(P.u[i], P.v[i]) : 0)).toFixed(0)} m/s`); wl.position.set(half + 70, 20, 0); wl.center.set(0, 1.2); wd.add(wl); const wi = P.z.findIndex(z => z >= top); this.wtop = wi < 0 ? 5 : Math.hypot(P.u[wi], P.v[wi]);
    // cloud deck: where the falling snow is assumed to come from
    const cl = this.group('clouds'); this.root.add(cl); let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647; const n = 420, pos = new Float32Array(n * 3); for (let i = 0; i < n; i++) { pos[3 * i] = (rnd() - .5) * d.Lx * 1.25; pos[3 * i + 1] = top * .8 + rnd() ** 1.4 * top * .22; pos[3 * i + 2] = (rnd() - .5) * 900; }
    const cg = new THREE.BufferGeometry(); cg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); this.cloud = new THREE.Points(cg, new THREE.PointsMaterial({map: puff(), size: 330, color: 0xc9d3dd, transparent: true, opacity: .16, depthWrite: false})); this.cloud0 = pos.slice(); cl.add(this.cloud);
    const ct = label('Snow-bearing cloud (assumed)'); ct.position.set(0, top * 1.12, 0); cl.add(ct);
    // slice
    const sl = this.group('slice'); this.root.add(sl); this.tex = new THREE.DataTexture(new Uint8Array(d.nx * d.nz * 4), d.nx, d.nz); this.tex.magFilter = this.tex.minFilter = THREE.LinearFilter; this.tex.colorSpace = THREE.SRGBColorSpace;
    const sm = new THREE.Mesh(new THREE.PlaneGeometry(d.Lx, top), new THREE.MeshBasicMaterial({map: this.tex, transparent: true, opacity: .62, side: THREE.DoubleSide, depthWrite: false})); sm.position.set(0, top / 2, -W / 2 - 2); sl.add(sm); this.sm = sm;
    // particles
    const pg = this.group('particles'); this.root.add(pg); const N = Math.max(...this.p.map(q => q.n)) + 3000; const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3)); g.setAttribute('frozen', new THREE.BufferAttribute(new Float32Array(N), 1)); this.pg = g;
    const mat = new THREE.ShaderMaterial({transparent: true, depthWrite: false, uniforms: {px: {value: this.r.getPixelRatio()}}, vertexShader: 'attribute float frozen;varying float f;uniform float px;void main(){f=frozen;vec4 m=modelViewMatrix*vec4(position,1.);gl_Position=projectionMatrix*m;gl_PointSize=px*clamp((frozen>.05?2.2:1.5)*(1.+900./-m.z),1.6,9.);}', fragmentShader: 'varying float f;void main(){float r=length(gl_PointCoord-.5);if(r>.5)discard;vec3 c=mix(vec3(.2,.55,.93),vec3(.97,.98,1.),smoothstep(0.,1.,f));gl_FragColor=vec4(c,(f>.05?.95:.7)*smoothstep(.5,.3,r));}'});
    const pt = new THREE.Points(g, mat); pt.frustumCulled = false; pg.add(pt); this.seek(0);
    if (!this.posed) { this.pose('column'); this.posed = true; }
  }
  pose(k) { const d = this.d; if (!d) return; const t = d.top, h = this.heading, at = (x, y, z) => new THREE.Vector3(x, y, z).applyAxisAngle(new THREE.Vector3(0, 1, 0), h), narrow = Math.max(1, 1.45 / this.cam.aspect);
    const v = {column: [at(t * .55, t * .62, t * 1.72 * narrow), at(-40, t * .53, 0)], field: [at(d.field * 1.7, d.field * 1.05, d.field * 3.2 * narrow), at(0, d.field * .5, 0)], region: [new THREE.Vector3(5000, 7500, 26000), new THREE.Vector3(0, 1500, -14000)]}[k]; this.cam.position.copy(v[0]); this.ctl.target.copy(v[1]); this.ctl.update(); }
  paint(k) {
    const f = this.T[this.var], v = VAR[this.var], [, nx, nz] = f.shape, o = this.tex.image.data; this.lut ??= {}; const L = this.lut[this.var] ??= Array.from({length: 256}, (_, b) => color(v.ramp, (f.lo + (f.hi - f.lo) * b / 255 - v.lo) / (v.hi - v.lo)));
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const c = L[f.raw[(k * nx + i) * nz + j]], q = (j * nx + i) * 4; o[q] = c[0]; o[q + 1] = c[1]; o[q + 2] = c[2]; o[q + 3] = 255; } this.tex.needsUpdate = true;
  }
  seek(t) {                                                        // t in frames; motion between stored frames is extrapolated
    const d = this.d; if (!d) return; this.t = t; const k = Math.min(Math.floor(t), d.t.length - 1), dt = (t - k) * (d.t[1] - d.t[0]);
    if (k !== this.k || this.var !== this.kv) { this.k = k; this.kv = this.var; this.paint(k); }
    const q = this.p[k], P = this.pg.attributes.position.array, F = this.pg.attributes.frozen.array, prof = d.profile; let m = 0;
    for (let i = 0; i < q.n; i++) { const f = q.f[i] / 255, y = q.z[i] / 65535 * d.top - (f > .5 ? 1.2 : f > .05 ? 2.2 : 5.5) * dt; if (y < 0) continue; const a = Math.min(Math.round(y / 100), prof.z.length - 1), U = Math.hypot(prof.u[a], prof.v[a]); let x = q.x[i] / 65535 * d.Lx + U * dt; x = x % d.Lx; P[3 * m] = x - d.Lx / 2; P[3 * m + 1] = y; P[3 * m + 2] = (q.y[i] / 255 - .5) * d.field; F[m++] = f; }
    if (this.close) {                                              // close to the field: draw a denser sample of the same rain/snow mix
      const box = d.field * 1.3, h = d.field * 1.3, s = (d.t[k] + dt), near = []; for (let i = 0; i < q.n; i++) if (q.z[i] / 65535 * d.top < 250 && Math.abs(q.x[i] / 65535 * d.Lx - d.Lx / 2) < Math.max(150, d.field)) near.push(q.f[i] / 255);
      const U = Math.hypot(prof.u[0], prof.v[0]), n = Math.min(3000, near.length * 25); for (let i = 0; i < n; i++) { const r = a => { const v = Math.sin(i * a + a) * 43758.5453; return v - Math.floor(v); }, f = near[i % near.length], v = f > .5 ? 1.2 : f > .05 ? 2.2 : 5.5, w = (a, L) => ((a % L) + L) % L; P[3 * m] = w(r(12.9898) * box + U * s, box) - box / 2; P[3 * m + 1] = h - w(r(78.233) * h + v * s, h); P[3 * m + 2] = (r(37.719) - .5) * box; F[m++] = f; }
    }
    this.pg.setDrawRange(0, m); this.pg.attributes.position.needsUpdate = this.pg.attributes.frozen.needsUpdate = true;
    const s = (d.t[k] + dt) * this.wtop, L = d.Lx * 1.25, c = this.cloud.geometry.attributes.position; for (let i = 0; i < c.count; i++) c.array[3 * i] = ((this.cloud0[3 * i] + s + L / 2) % L + L) % L - L / 2; c.needsUpdate = true;
  }
  draw() { this.ctl.update(); const far = this.cam.position.length(); this.close = far < 900; if (this.sm) this.sm.material.opacity = this.close ? .18 : .62; if (this.near) this.near.visible = this.close; if (far > 15000 !== this.far) { this.far = far > 15000; this.root.traverse(o => { if (o.isSprite && o !== this.near) o.visible = !this.far || o === this.home; }); } this.r.render(this.s, this.cam); }
}
