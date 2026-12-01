// Fusion illustration, leakage toy, result and ablation charts. Result values come from data/results.json,
// which is extracted from the tables of the paper.
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];

// inside a frame, outside links must leave the frame
if (document.documentElement.classList.contains('embed')) $$('a[href^="http"]').forEach(a => { a.target = '_blank'; a.rel = 'noopener'; });

// ---------------------------------------------------------------- theme
$('#theme').addEventListener('click', () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === 'dark'
    : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'light' : 'dark';
});

// ---------------------------------------------------------------- three experts, one sum
const CLASSES = ['normal', 'mild stage', 'dementia'];
const softmax = z => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
function drawBars(id, p) {
  const host = $(`[data-bars="${id}"]`);
  if (!host.children.length) host.innerHTML = CLASSES.map(c => `<div class="bar"><span>${c}</span><span><b></b></span><span></span></div>`).join('');
  [...host.children].forEach((row, i) => { row.querySelector('b').style.width = `${100 * p[i]}%`; row.lastElementChild.textContent = `${(100 * p[i]).toFixed(0)} %`; });
}
function fusion() {
  const logits = id => {
    const f = $(`#ex-${id}`), k = +$('[data-k="cls"]', f).value, c = +$('[data-k="conf"]', f).value / 10;
    return CLASSES.map((_, i) => (i === k ? c : 0));
  };
  const p1 = +$('#p1').value / 100, p2 = +$('#p2').value / 100;
  $('#p1v').textContent = p1.toFixed(2); $('#p2v').textContent = p2.toFixed(2);
  const zc = logits('cnn'), zl = logits('clin'), zr = [1 - p1, p1 * p2, p1 * (1 - p2)].map(Math.log);
  drawBars('cnn', softmax(zc)); drawBars('roi', softmax(zr)); drawBars('clin', softmax(zl));
  drawBars('all', softmax(zc.map((v, i) => v + zr[i] + zl[i])));
}
$('#fusion').addEventListener('input', fusion); fusion();

// ---------------------------------------------------------------- leakage toy
const TONES = ['#5f7fb8', '#8a6fb0', '#4f9a93', '#a5804f', '#9a5f77', '#6d8f56', '#7f7f95', '#4f86a6', '#8f7a4a', '#5d8a8f', '#7a6aa0', '#9c6b55'];
const SCANS = [4, 3, 5, 2, 4, 3, 4, 2, 5, 3, 3, 2].flatMap((n, s) => Array.from({ length: n }, () => s));
let mode = 'scan';
const shuffled = a => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [b[i], b[j]] = [b[j], b[i]]; } return b; };
function split() {
  const target = Math.round(SCANS.length / 5); let test = new Set();
  if (mode === 'scan') test = new Set(shuffled(SCANS.map((_, i) => i)).slice(0, target));
  else for (const s of shuffled([...new Set(SCANS)])) { if (test.size >= target - 1) break; SCANS.forEach((t, i) => t === s && test.add(i)); }
  const seen = new Set(SCANS.filter((_, i) => !test.has(i)));
  const tile = (s, i, isTest) => `<span class="tile${isTest && seen.has(s) ? ' seen' : ''}" style="background:${TONES[s]}" title="subject ${String.fromCharCode(65 + s)}">${String.fromCharCode(65 + s)}</span>`;
  $('#train').innerHTML = SCANS.map((s, i) => (test.has(i) ? '' : tile(s, i, false))).join('');
  $('#test').innerHTML = SCANS.map((s, i) => (test.has(i) ? tile(s, i, true) : '')).join('');
  const leaked = [...test].filter(i => seen.has(SCANS[i])).length;
  $('#splitmsg').innerHTML = leaked
    ? `<strong>${leaked} of ${test.size} test scans</strong> belong to a subject who is also in the training data (outlined).`
    : `None of the ${test.size} test scans belongs to a subject seen in training.`;
}
$$('[data-split]').forEach(b => b.addEventListener('click', () => {
  mode = b.dataset.split; $$('[data-split]').forEach(o => o.setAttribute('aria-pressed', o === b)); split();
}));
$('#shuffle').addEventListener('click', split); split();

// ---------------------------------------------------------------- charts
const tip = Object.assign(document.createElement('div'), { className: 'hover', hidden: true }); document.body.append(tip);
function hoverable(root) {
  $$('g.r', root).forEach(g => {
    const show = (x, y) => { tip.innerHTML = g.dataset.tip; tip.hidden = false; tip.style.left = `${Math.min(x + 14, innerWidth - tip.offsetWidth - 8)}px`; tip.style.top = `${Math.min(y + 14, innerHeight - tip.offsetHeight - 8)}px`; };
    g.addEventListener('pointermove', e => show(e.clientX, e.clientY));
    g.addEventListener('focus', () => { const r = g.getBoundingClientRect(); show(r.left + 120, r.top); });
    g.addEventListener('pointerleave', () => (tip.hidden = true)); g.addEventListener('blur', () => (tip.hidden = true));
  });
}
addEventListener('scroll', () => (tip.hidden = true), { passive: true });
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
const pText = p => (p ? (p.startsWith('<') ? `p ${p}` : `p = ${p}`) : '');
const D = await fetch('data/results.json').then(r => r.json());

function dots() {
  const cohort = $('#f-cohort').value, set = $('#f-set').value, metric = $('#f-metric').value, label = $('#f-metric').selectedOptions[0].textContent;
  const rows = D[set].filter(r => r.cohort === cohort).sort((a, b) => b[metric][0] - a[metric][0]);
  const host = $('#dots'), W = Math.max(320, host.clientWidth), narrow = W < 560, L = narrow ? 168 : 250, R = 56, H = 28, top = 8;
  const lo = Math.floor(Math.min(...rows.map(r => r[metric][0] - r[metric][1])) / 10) * 10, hi = Math.ceil(Math.max(...rows.map(r => r[metric][0] + r[metric][1])) / 10) * 10;
  const x = v => L + ((v - lo) / (hi - lo)) * (W - L - R), height = top + rows.length * H + 34;
  let s = `<svg viewBox="0 0 ${W} ${height}" width="${W}" height="${height}" role="group" aria-label="${label} of every method on ${cohort}">`;
  for (let v = lo; v <= hi; v += 10) s += `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${height - 30}"/><text x="${x(v)}" y="${height - 14}" text-anchor="middle">${v}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${height}" text-anchor="middle">${label} (%)</text>`;
  rows.forEach((r, i) => {
    const y = top + i * H + H / 2, [m, sd] = r[metric], ours = r.kind === 'ours', col = ours ? 'var(--strong)' : 'var(--faint)';
    const d = r.delta ? `<br>ΔAUC (HBM-Net − this) ${r.delta[0].toFixed(3)} [${r.delta[1].toFixed(3)}, ${r.delta[2].toFixed(3)}], ${pText(r.p)}` : '';
    const name = narrow ? r.name.replace('ROI features', 'ROI').replace('demographics', 'demo.') : r.name;
    s += `<g class="r" tabindex="0" data-tip="${esc(`<b>${r.name}</b><br>${label} ${m.toFixed(1)} ± ${sd.toFixed(1)} %${d}`)}" aria-label="${esc(`${r.name}: ${label} ${m} plus or minus ${sd} percent`)}">`;
    s += `<rect class="hit" x="0" y="${y - H / 2}" width="${W}" height="${H}" rx="5"/><text class="name${ours ? ' ours' : ''}" x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(name)}</text>`;
    s += `<line x1="${x(m - sd)}" x2="${x(m + sd)}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
    s += r.kind === 'tabular' ? `<rect x="${x(m) - 5}" y="${y - 5}" width="10" height="10" fill="var(--page)" stroke="${col}" stroke-width="2"/>` : `<circle cx="${x(m)}" cy="${y}" r="${ours ? 7 : 5.5}" fill="${col}" stroke="var(--page)" stroke-width="2"/>`;
    s += `<text class="name${ours ? ' ours' : ''}" x="${W - 6}" y="${y + 4}" text-anchor="end">${m.toFixed(1)}</text></g>`;
  });
  host.innerHTML = s + '</svg>'; hoverable(host);
  const keys = ['accuracy', 'precision', 'recall', 'f1', 'specificity', 'auc'];
  $('#table').innerHTML = `<thead><tr><th>Method</th>${['Accuracy', 'Precision', 'Recall', 'F1', 'Specificity', 'AUC', 'ΔAUC [95 % CI]', 'p'].map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>` +
    rows.map(r => `<tr><td>${esc(r.name)}</td>${keys.map(k => `<td>${r[k][0].toFixed(1)} ± ${r[k][1].toFixed(1)}</td>`).join('')}<td>${r.delta ? `${r.delta[0].toFixed(3)} [${r.delta[1].toFixed(3)}, ${r.delta[2].toFixed(3)}]` : '–'}</td><td>${r.p ? esc(r.p) : '–'}</td></tr>`).join('') + '</tbody>';
}

function ablation(cohort) {
  const rows = D.ablation.filter(r => r.cohort === cohort && r.delta);
  const host = $(`#ab-${CSS.escape(cohort)}`), W = Math.max(300, host.clientWidth), L = W < 440 ? 160 : Math.min(230, W * 0.5), R = 54, H = 30, top = 8;
  const lim = 0.1, x = v => L + ((v + lim) / (2 * lim * 0.85)) * (W - L - R) * 0.92, height = top + rows.length * H + 34;
  let s = `<svg viewBox="0 0 ${W} ${height}" width="${W}" height="${height}" role="group" aria-label="Ablation on ${cohort}">`;
  for (const v of W < 440 ? [-0.08, 0] : [-0.08, -0.04, 0, 0.04]) s += `<line class="${v ? 'grid' : 'zero'}" x1="${x(v)}" x2="${x(v)}" y1="${top}" y2="${height - 30}"/><text x="${x(v)}" y="${height - 14}" text-anchor="middle">${v.toFixed(2)}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${height}" text-anchor="middle">Δ pooled AUC</text>`;
  rows.forEach((r, i) => {
    const [d, lo, hi] = r.delta, v = -d, a = -hi, b = -lo, y = top + i * H + H / 2, sig = parseFloat(r.p.replace('<', '')) < 0.05 || r.p.startsWith('<');
    const col = sig ? 'var(--strong)' : 'var(--faint)', name = r.name.replace(/ \(.*\)$/, '');
    s += `<g class="r" tabindex="0" data-tip="${esc(`<b>${r.name}</b><br>AUC ${r.auc[0].toFixed(1)} ± ${r.auc[1].toFixed(1)} %<br>variant − full ${v.toFixed(3)} [${a.toFixed(3)}, ${b.toFixed(3)}], ${pText(r.p)}`)}" aria-label="${esc(`${r.name}: change ${v.toFixed(3)}, ${pText(r.p)}`)}">`;
    s += `<rect class="hit" x="0" y="${y - H / 2}" width="${W}" height="${H}" rx="5"/><text class="name${sig ? ' ours' : ''}" x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(name)}</text>`;
    s += `<line x1="${x(a)}" x2="${x(b)}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="2" stroke-linecap="round"/>`;
    s += sig ? `<circle cx="${x(v)}" cy="${y}" r="6.5" fill="${col}" stroke="var(--page)" stroke-width="2"/>` : `<rect x="${x(v) - 5}" y="${y - 5}" width="10" height="10" fill="var(--page)" stroke="${col}" stroke-width="2"/>`;
    s += `<text class="name${sig ? ' ours' : ''}" x="${W - 2}" y="${y + 4}" text-anchor="end">${v > 0 ? '+' : ''}${v.toFixed(3)}</text></g>`;
  });
  host.innerHTML = s + '</svg>'; hoverable(host);
}
const drawAll = () => { dots(); ablation('OASIS-1'); ablation('ADNI-1'); };
$$('.filters select').forEach(e => e.addEventListener('change', dots));
let w = innerWidth; addEventListener('resize', () => { if (innerWidth !== w) { w = innerWidth; drawAll(); } });
drawAll();

// ---------------------------------------------------------------- copy buttons
$$('.copy').forEach(b => b.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(b.parentElement.querySelector('code').textContent); b.textContent = 'Copied'; }
  catch { b.textContent = 'Select and copy'; }
  setTimeout(() => (b.textContent = 'Copy'), 1600);
}));
