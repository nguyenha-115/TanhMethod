'use strict';
const $ = (s, root = document) => root.querySelector(s);

function tex(el, s, display = false) {
  if (window.katex) {
    try { katex.render(s, el, { displayMode: display, throwOnError: false }); return; }
    catch (e) { /* rơi xuống dạng chữ */ }
  }
  el.textContent = s;
}

async function api(path, body) {
  if (window.pyApi) return window.pyApi(path, body);   // bản tĩnh (Firebase): Python chạy trong trình duyệt
  const opt = body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

const method = () => document.querySelector('input[name=method]:checked').value;

//  PDE có sẵn + xem trước
let presets = [];
async function loadPresets() {
  presets = await api('/api/examples');
  const sel = $('#preset');
  presets.forEach((p, i) => sel.add(new Option(p.name, i)));
  sel.addEventListener('change', () => {
    const p = presets[sel.value];
    if (!p) return;
    $('#pde').value = p.pde;
    document.querySelector(`input[name=method][value=${p.method}]`).checked = true;
    $('#M').value = '';
    $('#solvefor').value = '';
    preview();
  });
  // nút thử nhanh ở màn hình trống
  const quick = $('#quick');
  presets.slice(0, 8).forEach((p, i) => {
    const b = Object.assign(document.createElement('button'), { type: 'button', textContent: p.name });
    b.addEventListener('click', () => {
      sel.value = i;
      sel.dispatchEvent(new Event('change'));
      solve();
    });
    quick.append(b);
  });
}

function chip(key, value) {
  const c = Object.assign(document.createElement('span'), { className: 'chip' });
  c.append(Object.assign(document.createElement('span'), { className: 'k', textContent: key }),
    Object.assign(document.createElement('b'), { textContent: value }));
  return c;
}

let previewTimer;
async function preview() {
  const text = $('#pde').value.trim();
  const box = $('#preview'), info = $('#preview-info');
  info.innerHTML = '';
  if (!text) { box.className = 'preview muted'; box.textContent = 'Bản xem trước phương trình'; return; }
  try {
    const r = await api('/api/parse', { pde: text });
    box.className = 'preview';
    tex(box, r.latex, true);
    const fmt = a => a.length ? a.join(', ') : '—';
    info.append(chip('cấp', r.order), chip('tham số', fmt(r.params)),
      chip('M tanh', fmt(r.balance)), chip('M sech', fmt(r.balance_sech)));
  } catch (e) {
    box.className = 'preview error';
    box.textContent = e.message;
  }
}

//  chữ có công thức
function rich(el, s) {
  String(s).split('$').forEach((seg, i) => {
    if (i % 2) { const m = document.createElement('span'); tex(m, seg); el.append(m); return; }
    seg.split(/(\*\*[^*]+\*\*|`[^`]+`)/).forEach(part => {
      if (!part) return;
      if (part.startsWith('**')) { const b = document.createElement('b'); b.textContent = part.slice(2, -2); el.append(b); }
      else if (part.startsWith('`')) { const c = document.createElement('code'); c.textContent = part.slice(1, -1); el.append(c); }
      else el.append(part);
    });
  });
  return el;
}

function block(b) {
  const el = (tag, cls) => Object.assign(document.createElement(tag), cls ? { className: cls } : {});
  if (b.t === 'p') return rich(el('p'), b.v);
  if (b.t === 'math') { const d = el('div', 'math'); tex(d, b.v, true); return d; }
  if (b.t === 'eqs') {
    const d = el('div', 'eqs');
    b.v.forEach(v => { const e = el('div', 'math'); tex(e, v, true); d.append(e); });
    return d;
  }
  if (b.t === 'table') {
    const wrap = el('div', 'table-wrap'), tb = el('table');
    const hr = tb.createTHead().insertRow();
    b.head.forEach(h => rich(hr.appendChild(el('th')), h));
    const body = tb.createTBody();
    b.rows.forEach(r => {
      const tr = body.insertRow();
      if (r.some(c => String(c).startsWith('**'))) tr.className = 'kept';
      r.forEach(c => rich(tr.insertCell(), c));
    });
    wrap.append(tb);
    if (b.rows.length <= 12) return wrap;
    const det = el('details', 'long-table');
    det.append(rich(el('summary'), `Xem bảng đầy đủ (${b.rows.length} dòng)`), wrap);
    return det;
  }
  return rich(el('p'), JSON.stringify(b));
}

// lời giải viết liền một mạch, không chia bước
function renderSteps(steps) {
  const box = $('#steps');
  box.innerHTML = '';
  box.hidden = !steps.length;
  steps.forEach(s => s.blocks.forEach(b => box.append(block(b))));
}

//  tab
let currentTab = 'steps';
let currentTabAfterSolve = 'steps';                  // ?tab=solutions để mở thẳng tab nghiệm
function showTab(name) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.tab === name));
  $('#steps').hidden = name !== 'steps' || !$('#steps').childElementCount;
  $('#solutions').hidden = name !== 'solutions';
}
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));

//  kết quả theo phương pháp
const NAMES = { tanh: 'tanh', sech: 'sech' };
let runs = [];

function runCount(run) {
  return run.data ? run.data.solutions.length : 0;
}

function runText(run) {
  if (run.status === 'timeout') return `quá thời gian (${run.timeout} s)`;
  const n = runCount(run);
  return n ? `${n} nghiệm` : run.data.error ? 'dừng giữa chừng' : 'không có nghiệm';
}

function buildRunSelect() {
  const seg = $('#run-select');
  seg.innerHTML = '';
  seg.hidden = runs.length < 2;
  if (seg.hidden) return;
  seg.append(Object.assign(document.createElement('span'), { className: 'seg-label', textContent: 'Phương pháp:' }));
  runs.forEach(run => {
    const b = Object.assign(document.createElement('button'), { type: 'button', className: 'seg-btn' });
    b.dataset.method = run.method;
    b.title = runText(run);
    const count = Object.assign(document.createElement('span'), {
      className: 'count' + (runCount(run) ? ' has' : ''),
      textContent: run.status === 'timeout' ? '⏱' : runCount(run),
    });
    b.append(NAMES[run.method], count);
    b.addEventListener('click', () => showRun(run.method));
    seg.append(b);
  });
}

function showRun(m) {
  const run = runs.find(r => r.method === m);
  document.querySelectorAll('#run-select .seg-btn')
    .forEach(b => b.classList.toggle('active', b.dataset.method === m));
  const note = $('#run-note'), d = run.data;
  note.innerHTML = '';
  note.hidden = true;
  if (runs.length > 1 && run.status === 'timeout') {
    note.hidden = false; note.className = 'note error';
    rich(note, `**${NAMES[m]}** quá thời gian ${run.timeout} s: hệ phương trình quá lớn để sympy giải. `
      + 'Thử tăng giới hạn thời gian hoặc nhập M nhỏ hơn.');
  } else if (runs.length > 1 && d.error) {
    note.hidden = false; note.className = 'note warn';
    rich(note, `**${NAMES[m]}** dừng giữa chừng: ${d.error}`);
  }
  renderSteps(d ? d.steps : []);
  $('#solutions').innerHTML = '';
  const sols = d ? d.solutions : [];
  $('#sol-count').textContent = sols.length;
  if (!sols.length) {
    $('#solutions').append(rich(Object.assign(document.createElement('p'), { className: 'muted' }),
      `Phương pháp ${NAMES[m]} không cho nghiệm.`));
  }
  sols.forEach((s, i) => renderSolution(s, i));
  showTab(currentTab);
}

//  giải
function setStatus(cls, text) {
  const status = $('#status');
  status.hidden = false;
  status.className = 'status ' + cls;
  status.innerHTML = '';
  rich(status, text);
}

async function solve() {
  const btn = $('#solve'), status = $('#status');
  const t0 = performance.now(), auto = method() === 'auto';
  btn.disabled = true;
  $('.btn-label', btn).textContent = 'Đang giải…';
  $('#empty').hidden = true;
  $('#result-head').hidden = true;
  status.hidden = false;
  status.className = 'status busy';
  status.innerHTML = '';
  const label = document.createElement('span');
  status.append(Object.assign(document.createElement('span'), { className: 'spinner' }), label);
  if (auto) {
    const run = Object.assign(document.createElement('span'), { className: 'running' });
    ['tanh', 'sech'].forEach(n => run.append(Object.assign(document.createElement('span'), { textContent: n })));
    status.append(run);
  }
  const tick = () => {
    label.textContent = `${auto ? 'Đang chạy song song 2 phương pháp' : 'Đang giải'}… `
      + `${((performance.now() - t0) / 1000).toFixed(0)} s`;
  };
  tick();
  const timer = setInterval(tick, 500);
  $('#solutions').innerHTML = '';
  $('#steps').innerHTML = '';
  $('#run-note').hidden = true;
  $('#tabs').hidden = true;
  try {
    const r = await api('/api/solve', {
      pde: $('#pde').value, method: method(), M: $('#M').value,
      timeout: $('#timeout').value, solve_for: $('#solvefor').value, solver: $('#solver').value,
      verify: $('#verify').checked,
    });
    runs = r.auto ? r.runs : [{ method: r.method, status: 'ok', data: r }];
    status.hidden = true;
    if (r.auto) {
      // số nghiệm từng phương pháp đã hiện trên thanh chọn phương pháp; chỉ báo khi không có nghiệm
      if (!runs.some(x => runCount(x))) setStatus('warn', 'Không phương pháp nào cho nghiệm; thử nhập M khác.');
    } else if (r.error) {
      setStatus('error', `Dừng giữa chừng: ${r.error}`);
    } else if (!r.solutions.length) {
      setStatus('warn', 'Không tìm được nghiệm dạng đa thức theo hàm cơ sở này. Thử phương pháp khác hoặc đổi M.');
    }
    showHead(r);
    buildRunSelect();
    currentTab = currentTabAfterSolve;
    currentTabAfterSolve = 'steps';
    showRun(r.auto ? r.default : r.method);
    $('#tabs').hidden = !r.auto && !r.steps.length;
  } catch (e) {
    setStatus('error', e.message);
  } finally {
    $('.btn-label', btn).textContent = 'Giải';
    clearInterval(timer);
    btn.disabled = false;
  }
}

function showHead(r) {
  if (!r.pde_latex) return;
  $('#result-head').hidden = false;
  tex($('#rh-tex'), r.pde_latex, true);
  const meta = $('#rh-meta');
  meta.innerHTML = '';
  if (!r.auto) {
    meta.append(chip('phương pháp', NAMES[r.method]), chip('', `${r.solutions.length} nghiệm`));
  }
  if (r.time_total !== undefined) meta.append(chip('⏱', `${r.time_total} s`));
}

function renderSolution(s, i) {
  const node = $('#sol-tpl').content.firstElementChild.cloneNode(true);
  $('.sol-num', node).textContent = `Nghiệm ${i + 1}`;
  const badge = $('.badge', node);
  if (s.verified === true) { badge.textContent = '✓ thỏa PDE'; badge.classList.add('good'); }
  else if (s.verified === false) { badge.textContent = '✗ chưa kiểm chứng được'; badge.classList.add('bad'); }
  else badge.remove();
  if (s.same_as) {                                    // chỉ có ở chế độ tự động
    const dup = document.createElement('span');
    dup.className = 'badge ' + (s.same_as.length ? 'dup' : 'new');
    dup.textContent = s.same_as.length
      ? 'trùng ' + s.same_as.map(r => `${r.name} #${r.index}`).join(', ')
      : 'chỉ phương pháp này tìm ra';
    $('.sol-head', node).insertBefore(dup, $('.copy', node));
  }
  tex($('.sol-tex', node), 'u(x,t) = ' + s.latex, true);
  const cl = $('.cond-list', node);
  s.cond.forEach(c => { const d = document.createElement('div'); tex(d, c); cl.append(d); });
  $('.copy', node).addEventListener('click', e => {
    navigator.clipboard.writeText(s.text);
    e.target.textContent = 'Đã chép';
    setTimeout(() => { e.target.textContent = 'Sao chép'; }, 1200);
  });

  const vals = $('.vals', node);
  s.symbols.forEach(name => {
    const lab = document.createElement('label');
    const inp = document.createElement('input');
    Object.assign(inp, { type: 'number', step: 'any', value: name === 'Delta' ? 0 : 1 });
    inp.dataset.name = name;
    lab.append(name + ' = ', inp);
    vals.append(lab);
  });
  const cp = $('.cmp-param', node);
  s.symbols.forEach(name => cp.add(new Option(name, name)));
  if (s.symbols.includes('c1')) cp.value = 'c1';
  if (!s.symbols.length) $('[data-view=cmp]', node).disabled = true;
  $('#solutions').append(node);
  new Plot(node, s.text).load();
}

const SNAP_COLORS = ['--ink', '#10b981', '#f59e0b', '#ef4444', '--accent'];
const CMP_COLORS = ['--accent', '#f59e0b', '#10b981', '#ef4444', '--accent-2'];

const plots = new Set();
class Plot {
  constructor(node, expr) {
    this.node = node; this.expr = expr;
    plots.add(this);
    this.canvas = $('canvas', node);
    this.slider = $('.tslider', node);
    this.data = null; this.frame = 0; this.playing = null; this.mode = 'anim';
    this.view = null; this.home = null; this.hover = null; this.drag = null; this.req = 0;
    const cv = this.canvas;

    $('.redraw', node).addEventListener('click', () => this.load());
    node.querySelectorAll('.plot-controls input, .cmp-controls input').forEach(inp =>
      inp.addEventListener('keydown', e => { if (e.key === 'Enter') this.load(); }));
    $('.cmp-param', node).addEventListener('change', () => this.load());
    this.slider.addEventListener('input', () => { this.stop(); this.frame = +this.slider.value; this.draw(); });
    $('.play', node).addEventListener('click', () => (this.playing ? this.stop() : this.play()));
    node.querySelectorAll('.view-seg .seg-btn').forEach(b =>
      b.addEventListener('click', () => this.setMode(b.dataset.view)));
    $('.zin', node).addEventListener('click', () => this.zoomCenter(1 / 1.6));
    $('.zout', node).addEventListener('click', () => this.zoomCenter(1.6));
    $('.zreset', node).addEventListener('click', () => this.reset());

    cv.addEventListener('wheel', e => {
      if (!this.view || !this.box) return;
      e.preventDefault();
      const p = this.pos(e);
      const axes = e.shiftKey ? 'x' : e.altKey ? 'y' : 'xy';
      this.zoomAt(p, Math.exp(e.deltaY * 0.0015), axes);
    }, { passive: false });
    cv.addEventListener('pointerdown', e => {
      if (!this.view || e.button !== 0) return;
      cv.setPointerCapture(e.pointerId);
      this.drag = { ...this.pos(e), x: [...this.view.x], y: [...this.view.y] };
      cv.classList.add('dragging');
    });
    cv.addEventListener('pointermove', e => {
      const p = this.pos(e);
      this.hover = p;
      const d = this.drag, b = this.box;
      if (d && b) {
        const kx = (d.x[1] - d.x[0]) / (b.W - b.l - b.r), ky = (d.y[1] - d.y[0]) / (b.H - b.t - b.b);
        const dx = (p.px - d.px) * kx, dy = (p.py - d.py) * ky;
        this.view.x = d.x.map(v => v - dx);
        this.view.y = d.y.map(v => v + dy);
      }
      this.draw();
    });
    const end = () => {
      if (!this.drag) return;
      this.drag = null; cv.classList.remove('dragging'); this.maybeRefetch();
    };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
    cv.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
    cv.addEventListener('dblclick', () => this.reset());
    new ResizeObserver(() => this.draw()).observe(cv);
    const v = new URLSearchParams(location.search).get('view');   // ?view=snap|cmp
    if (v) this.setMode(v, false);
  }

  pos(e) {
    const r = this.canvas.getBoundingClientRect();
    return { px: e.clientX - r.left, py: e.clientY - r.top };
  }

  values() {
    const v = {};
    this.node.querySelectorAll('.vals input').forEach(i => { v[i.dataset.name] = parseFloat(i.value); });
    return v;
  }

  sets() {
    const base = this.values();
    if (this.mode !== 'cmp') return [base];
    const name = $('.cmp-param', this.node).value;
    const list = $('.cmp-vals', this.node).value.split(/[,;\s]+/).map(Number).filter(Number.isFinite).slice(0, 5);
    this.cmp = { name, list: list.length ? list : [base[name]] };
    return this.cmp.list.map(v => ({ ...base, [name]: v }));
  }

  // keep = true: giữ khung nhìn hiện tại, chỉ tính lại dữ liệu quanh khung đó (khi zoom/kéo)
  async load(keep = false) {
    const id = ++this.req;
    const L = Math.max(1, +$('.L', this.node).value || 15);
    const body = { expr: this.expr, sets: this.sets(), L, T: $('.T', this.node).value, nt: 61 };
    if (keep && this.view) {
      const w = this.view.x[1] - this.view.x[0];
      body.x0 = this.view.x[0] - w * 0.5; body.x1 = this.view.x[1] + w * 0.5;
    }
    try {
      const data = await api('/api/plot', body);
      if (id !== this.req) return;                     // đã có yêu cầu mới hơn
      this.data = data; this.err = null;
      if (!keep || !this.home) {
        const ys = data.series.flatMap(s => s.frames.flat()).filter(v => v !== null).sort((a, b) => a - b);
        if (ys.length) {
          // dùng min/max thật; chỉ cắt bằng phân vị 1%–99% khi nghiệm kỳ dị (giá trị vọt quá xa)
          let lo = ys[Math.floor(ys.length * 0.01)], hi = ys[Math.ceil(ys.length * 0.99) - 1];
          const span = Math.max(hi - lo, 1e-9), mn = ys[0], mx = ys[ys.length - 1];
          if (mx <= hi + 3 * span) hi = mx;
          if (mn >= lo - 3 * span) lo = mn;
          if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
          const pad = (hi - lo) * 0.1;
          this.home = { x: [-L, L], y: [lo - pad, hi + pad] };
          this.view = { x: [...this.home.x], y: [...this.home.y] };
        } else {
          this.err = 'Với các giá trị tham số này, nghiệm không có giá trị thực.';
        }
      }
      this.slider.max = data.t.length - 1;
      this.frame = Math.min(this.frame, data.t.length - 1);
    } catch (e) {
      if (id !== this.req) return;
      this.data = null; this.err = e.message;
    }
    this.draw();
  }

  // tính lại khi khung nhìn ra ngoài vùng đã có dữ liệu, hoặc zoom vào đủ sâu cần độ phân giải cao hơn
  maybeRefetch() {
    if (!this.data || !this.view) return;
    const x = this.data.x, a = x[0], b = x[x.length - 1], [v0, v1] = this.view.x;
    if (v0 < a || v1 > b || (v1 - v0) < 0.35 * (b - a)) {
      clearTimeout(this.fetchTimer);
      this.fetchTimer = setTimeout(() => this.load(true), 200);
    }
  }

  zoomAt({ px, py }, f, axes) {
    const b = this.box, v = this.view;
    if (axes.includes('x')) {
      const cx = v.x[0] + (px - b.l) / (b.W - b.l - b.r) * (v.x[1] - v.x[0]);
      const w = (v.x[1] - v.x[0]) * f;
      if (w > 1e-6 && w < 2e4) v.x = [cx + (v.x[0] - cx) * f, cx + (v.x[1] - cx) * f];
    }
    if (axes.includes('y')) {
      const cy = v.y[0] + (b.H - b.b - py) / (b.H - b.t - b.b) * (v.y[1] - v.y[0]);
      const h = (v.y[1] - v.y[0]) * f;
      if (h > 1e-9 && h < 1e9) v.y = [cy + (v.y[0] - cy) * f, cy + (v.y[1] - cy) * f];
    }
    this.draw();
    this.maybeRefetch();
  }

  zoomCenter(f) {
    if (!this.view || !this.box) return;
    const b = this.box;
    this.zoomAt({ px: (b.l + b.W - b.r) / 2, py: (b.t + b.H - b.b) / 2 }, f, 'xy');
  }

  reset() {
    if (!this.home) return;
    this.view = { x: [...this.home.x], y: [...this.home.y] };
    const x = this.data ? this.data.x : [0];
    if (Math.abs(x[0] - this.home.x[0]) > 1e-9 || Math.abs(x[x.length - 1] - this.home.x[1]) > 1e-9) this.load(true);
    this.draw();
  }

  setMode(m, fetch = true) {
    const btn = $(`.view-seg [data-view="${m}"]`, this.node);
    if (m === this.mode || !btn || btn.disabled) return;
    const prev = this.mode;
    this.stop();
    this.mode = m;
    this.node.querySelectorAll('.view-seg .seg-btn').forEach(b => b.classList.toggle('active', b.dataset.view === m));
    $('.cmp-controls', this.node).hidden = m !== 'cmp';
    $('.time-row', this.node).hidden = m === 'snap';
    if (!fetch) return;
    if (m === 'cmp' || prev === 'cmp') this.load(); else this.draw();
  }

  play() {
    if (!this.data) return;
    if (this.frame >= this.data.t.length - 1) this.frame = 0;
    $('.play', this.node).textContent = '❚❚';
    this.playing = setInterval(() => {
      this.frame++;
      if (this.frame >= this.data.t.length - 1) this.stop();
      this.slider.value = this.frame;
      this.draw();
    }, 70);
  }

  stop() {
    clearInterval(this.playing); this.playing = null;
    $('.play', this.node).textContent = '▶';
  }

  draw() {
    const cv = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = cv.clientWidth, H = cv.clientHeight;
    if (!W) return;
    cv.width = W * dpr; cv.height = H * dpr;
    const g = cv.getContext('2d');
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);
    const css = getComputedStyle(document.body);
    const col = c => (c.startsWith('--') ? css.getPropertyValue(c).trim() : c);
    const ink = col('--ink'), muted = col('--muted'), grid = col('--grid'), accent = col('--accent');
    const surface = col('--surface');
    g.font = '12px "Be Vietnam Pro", system-ui, sans-serif';

    if (this.err || !this.data || !this.view) {
      g.fillStyle = muted; g.textAlign = 'center'; g.textBaseline = 'middle';
      g.fillText(this.err || 'Đang vẽ…', W / 2, H / 2);
      return;
    }
    const m = { l: 54, r: 14, t: 12, b: 30 };
    this.box = { ...m, W, H };
    const { x, t, series } = this.data;
    const [x0, x1] = this.view.x;
    const [y0, y1] = this.view.y;
    const sx = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    const sy = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    const inBox = p => p && p.px >= m.l && p.px <= W - m.r && p.py >= m.t && p.py <= H - m.b;
    const clip = () => { g.save(); g.beginPath(); g.rect(m.l, m.t, W - m.l - m.r, H - m.t - m.b); g.clip(); };

    // ---- lưới + nhãn trục
    g.strokeStyle = grid; g.lineWidth = 1; g.fillStyle = muted;
    for (const v of ticks(y0, y1, 5)) {
      g.beginPath(); g.moveTo(m.l, sy(v)); g.lineTo(W - m.r, sy(v)); g.stroke();
      g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(fmtNum(v), m.l - 6, sy(v));
    }
    for (const v of ticks(x0, x1, 8)) {
      g.beginPath(); g.moveTo(sx(v), m.t); g.lineTo(sx(v), H - m.b); g.stroke();
      g.textAlign = 'center'; g.textBaseline = 'top'; g.fillText(fmtNum(v), sx(v), H - m.b + 7);
    }
    g.textAlign = 'right'; g.textBaseline = 'bottom'; g.fillText('x', W - m.r - 2, H - m.b - 3);
    g.textAlign = 'left'; g.textBaseline = 'top'; g.fillText('u', m.l + 5, m.t + 3);

    const line = (ys, color, width, dash) => {
      clip();
      g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash || []); g.lineJoin = 'round';
      g.beginPath();
      let pen = false;
      ys.forEach((v, i) => {
        if (v === null) { pen = false; return; }
        pen ? g.lineTo(sx(x[i]), sy(v)) : g.moveTo(sx(x[i]), sy(v));
        pen = true;
      });
      g.stroke(); g.restore();
    };
    const fill = ys => {                                 // tô nhạt vùng giữa đường cong và trục u = 0
      const base = sy(Math.min(Math.max(0, y0), y1));
      const grad = g.createLinearGradient(0, m.t, 0, H - m.b);
      grad.addColorStop(0, accent); grad.addColorStop(1, 'transparent');
      clip(); g.globalAlpha = 0.14; g.fillStyle = grad;
      let start = null, prev = null;
      const close = () => {
        if (start !== null) { g.lineTo(sx(x[prev]), base); g.lineTo(sx(x[start]), base); g.closePath(); g.fill(); }
        start = null;
      };
      ys.forEach((v, i) => {
        if (v === null) { close(); return; }
        if (start === null) { g.beginPath(); g.moveTo(sx(x[i]), base); g.lineTo(sx(x[i]), sy(v)); start = i; }
        else g.lineTo(sx(x[i]), sy(v));
        prev = i;
      });
      close(); g.restore();
    };

    const legend = [];                                   // [{color, label, dash}]
    let shown = [];                                      // [{ys, color}] dùng cho chú thích khi rê chuột
    const f = this.frame;

    if (this.mode === 'snap') {
      const n = t.length - 1;
      const idx = [...new Set([0, 0.25, 0.5, 0.75, 1].map(k => Math.round(k * n)))];
      idx.forEach((i, k) => {
        const c = col(SNAP_COLORS[k % SNAP_COLORS.length]);
        line(series[0].frames[i], c, 1.8);
        legend.push({ color: c, label: `t = ${fmtNum(t[i])}` });
        shown.push({ ys: series[0].frames[i], color: c });
      });
    } else if (this.mode === 'cmp') {
      series.forEach((s, k) => {
        const c = col(CMP_COLORS[k % CMP_COLORS.length]);
        if (f > 0) line(s.frames[0], c, 1, [2, 4]);
        line(s.frames[f], c, 2.2);
        const sp = s.speed !== null ? `,  v ≈ ${fmtNum(s.speed)}` : '';
        legend.push({ color: c, label: `${this.cmp.name} = ${fmtNum(this.cmp.list[k])}${sp}` });
        shown.push({ ys: s.frames[f], color: c });
      });
    } else {
      const s = series[0];
      fill(s.frames[f]);
      if (f > 0) line(s.frames[0], muted, 1.25, [4, 4]);
      line(s.frames[f], accent, 2.5);
      shown.push({ ys: s.frames[f], color: accent });
      if (s.speed !== null) legend.push({ color: accent, label: `v ≈ ${fmtNum(s.speed)}` });
    }

    // ---- chú giải góc trên bên phải
    if (legend.length) {
      g.font = '12px "Be Vietnam Pro", system-ui, sans-serif';
      const lw = Math.max(...legend.map(it => g.measureText(it.label).width)) + 40, lh = 18;
      const lx = W - m.r - lw - 8, ly = m.t + 8;
      g.save();
      g.globalAlpha = 0.88; g.fillStyle = surface;
      roundRect(g, lx, ly, lw, legend.length * lh + 8, 8); g.fill();
      g.restore();
      legend.forEach((it, k) => {
        const yy = ly + 4 + lh * k + lh / 2;
        g.strokeStyle = it.color; g.lineWidth = 2.2; g.setLineDash(it.dash || []);
        g.beginPath(); g.moveTo(lx + 8, yy); g.lineTo(lx + 28, yy); g.stroke(); g.setLineDash([]);
        g.fillStyle = ink; g.textAlign = 'left'; g.textBaseline = 'middle';
        g.fillText(it.label, lx + 34, yy);
      });
    }

    // ---- rê chuột: đọc giá trị
    if (inBox(this.hover) && !this.drag) {
      const p = this.hover, n = x.length;
      const xv = x0 + (p.px - m.l) / (W - m.l - m.r) * (x1 - x0);
      const i = Math.round((xv - x[0]) / (x[n - 1] - x[0]) * (n - 1));
      let text = `x = ${fmtNum(xv)}`;
      {
        g.save(); g.strokeStyle = muted; g.setLineDash([3, 3]); g.lineWidth = 1;
        g.beginPath(); g.moveTo(p.px, m.t); g.lineTo(p.px, H - m.b); g.stroke(); g.restore();
        const us = [];
        shown.forEach(s => {
          const u = i >= 0 && i < n ? s.ys[i] : null;
          if (u === null) return;
          us.push(fmtNum(u));
          if (u >= y0 && u <= y1) {
            g.fillStyle = s.color; g.beginPath(); g.arc(sx(x[i]), sy(u), 3.5, 0, 2 * Math.PI); g.fill();
          }
        });
        text += `,  u = ${us.length ? us.join(' / ') : '—'}`;
      }
      const tw = g.measureText(text).width + 14;
      g.save(); g.globalAlpha = 0.9; g.fillStyle = surface;
      roundRect(g, m.l + 6, H - m.b - 28, tw, 22, 6); g.fill(); g.restore();
      g.fillStyle = ink; g.textAlign = 'left'; g.textBaseline = 'middle';
      g.fillText(text, m.l + 13, H - m.b - 17);
    }

    if (this.mode === 'anim' || this.mode === 'cmp') {
      $('.tlabel', this.node).textContent = `t = ${t[f].toFixed(2)}` + (f > 0 ? '   (nét đứt: t = 0)' : '');
    }
  }
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

function ticks(a, b, n) {
  const step0 = (b - a) / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map(k => k * p).find(s => s >= step0);
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
const fmtNum = v => (Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(1) : +v.toFixed(3) + '';

// ------------------------------------------------------------ khởi động
$('#pde').addEventListener('input', () => { clearTimeout(previewTimer); previewTimer = setTimeout(preview, 350); });
$('#pde').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) solve(); });
$('#solve').addEventListener('click', solve);
loadPresets().catch(e => setStatus('error', e.message));

// giao diện sáng / tối
$('#theme').addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  root.dataset.theme = dark ? 'light' : 'dark';
  localStorage.setItem('theme', root.dataset.theme);
  plots.forEach(p => { if (p.node.isConnected) p.draw(); else plots.delete(p); });
});

// Link dạng ?pde=u_t%2B6*u*u_x%2Bu_xxx&method=tanh&M=2 sẽ tự điền và giải ngay.
{
  const q = new URLSearchParams(location.search);
  if (q.get('pde')) {
    $('#pde').value = q.get('pde');
    const m = document.querySelector(`input[name=method][value="${q.get('method')}"]`);
    if (m) m.checked = true;
    if (q.get('M')) $('#M').value = q.get('M');
    if (q.get('solve_for')) $('#solvefor').value = q.get('solve_for');
    if (q.get('tab')) currentTabAfterSolve = q.get('tab');
    preview();
    solve();
  }
}
