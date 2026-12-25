
const BEANS = read(CSV), $ = (id) => document.getElementById(id), n = (x) => x.toLocaleString('en-CA');
const NAMES = KINDS.map((k) => k[0] + k.slice(1).toLowerCase()), PAINT = ['#c9402f', '#2478c8', '#e09a00', '#7a4cc2', '#d84a86', '#0f8f86', '#e06a12'];
const middle = (a) => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };
const TYPICAL = KINDS.map((_, k) => { const b = BEANS.filter((x) => x.truth === k); return { long: middle(b.map((x) => x.long)), wide: middle(b.map((x) => x.wide)) }; });
let seed = 21; const rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;

function canvas(c) { const d = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight, g = c.getContext('2d'); c.width = Math.round(w * d); c.height = Math.round(h * d); g.setTransform(d, 0, 0, d, 0, 0); return [g, w, h]; }
function bean(g, x, y, long, wide, turn, fill, shine = true) {
  g.save(); g.translate(x, y); g.rotate(turn);
  g.beginPath(); outline(long, wide, undefined, long > 60 ? 120 : 24).forEach(([a, b], i) => g[i ? 'lineTo' : 'moveTo'](a, b)); g.closePath(); g.fillStyle = fill; g.fill();
  if (shine) { g.globalAlpha = 0.5; g.fillStyle = '#fff'; g.beginPath(); g.ellipse(-long * 0.12, -wide * 0.24, long * 0.22, wide * 0.09, -0.1, 0, 7); g.fill(); g.globalAlpha = 1; }
  g.restore();
}

function spill() {
  const [g, w, h] = canvas($('spill')), k = w < 760 ? 0.13 : 0.2, done = [];
  seed = 77; g.clearRect(0, 0, w, h);
  const from = w < 760 ? 0 : Math.max(w * 0.5, (w - 1140) / 2 + 28 + Math.min(122, w * 0.09) * 5.4), ceiling = w < 760 ? h * 0.9 : 0;
  for (let i = 0; i < BEANS.length && done.length < 190; i += 3) {
    const b = BEANS[i], x = from + (w - from) * Math.sqrt(rand()) * 1.02, y = ceiling + (h - ceiling) * rand(), r = (b.long * k) / 2;
    if (done.some(([a, c, q]) => Math.hypot(a - x, c - y) < (q + r) * 0.93)) continue;
    done.push([x, y, r]);
    g.globalAlpha = 0.28; bean(g, x + 4, y + 6, b.long * k, b.wide * k, i, '#06371d', false); g.globalAlpha = 1;
    bean(g, x, y, b.long * k, b.wide * k, i, ['#fff3cf', '#ffe9b0', '#fffaf0', '#f3d9a0', '#e9b07a'][b.truth % 5]);
  }
}

// Each bean stands in the pile the computer chose, or in the last one if it asked.
function piles(line) {
  const [g, w, h] = canvas($('piles')), small = w < 700, rows = small ? 2 : 1, per = small ? 4 : 8, W = w / per, H = h / rows, label = small ? 42 : 58;
  const heaps = Array.from({ length: 8 }, () => []);
  for (const b of BEANS) heaps[b.sure < line ? 7 : b.first].push(b);
  const across = small ? 9 : 11, step = (W - 14) / across, most = 560, up = Math.min(step * 0.78, (H - label - 16) / Math.ceil(most / across));
  heaps.forEach((heap, k) => {
    const x0 = (k % per) * W + 7, y0 = Math.floor(k / per) * H + H - label, tall = Math.max(1, Math.ceil(heap.length / across)), rise = Math.min(up, (H - label - 16) / tall), wide = Math.min(step * 0.92, 12);
    heap.sort((a, b) => a.right - b.right || b.sure - a.sure);
    heap.forEach((b, i) => { const r = Math.floor(i / across), c = i % across, asked = k === 7; bean(g, x0 + (c + 0.5) * step, y0 - 7 - r * rise, wide, Math.min(rise * 0.86, wide * 0.68), (i * 37 % 11 - 5) * 0.03, asked ? '#8c9c90' : b.right ? PAINT[k] : '#2b0b08', false); });
    g.fillStyle = k === 7 ? '#5c6b60' : PAINT[k]; g.beginPath(); g.roundRect(x0, y0 + 2, W - 14, label - 14, 8); g.fill();
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.font = `700 ${small ? 14 : 17}px Onest`; g.fillText(k === 7 ? 'By hand' : NAMES[k], x0 + (W - 14) / 2, y0 + (small ? 21 : 24)); if (!small) { g.font = '700 15px Onest'; g.fillText(n(heap.length), x0 + (W - 14) / 2, y0 + 41); }
  });
}
function move() {
  const v = Number($('line').value), s = split(BEANS, v / 100);
  $('lineSays').textContent = `${v}%`; $('wrong').textContent = n(s.wrong); $('asked').textContent = n(s.asked); $('alone').textContent = n(s.alone);
  piles(v / 100);
}
$('line').oninput = move;

// Ten hard ones
const HARD = BEANS.filter((b) => b.sure < 0.7 && (b.truth === b.first || b.truth === b.second));
let now = null, at = 0, you = 0, it = 0, pair = [];
function next() {
  if (at === 10) { at = you = it = 0; }
  now = HARD[Math.floor(rand() * HARD.length)]; pair = [now.first, now.second].sort((a, b) => a - b); at++;
  ['left', 'right'].forEach((id, i) => { const b = $(id), k = pair[i]; b.className = 'packet'; b.disabled = false; b.style.setProperty('--c', PAINT[k]); b.querySelector('b').textContent = NAMES[k]; b.querySelector('span').textContent = `usually ${Math.round(TYPICAL[k].long)} long, ${Math.round(TYPICAL[k].wide)} wide`; });
  $('size').textContent = `${Math.round(now.long)} long, ${Math.round(now.wide)} wide`;
  $('this').setAttribute('aria-label', $('size').textContent);
  $('next').hidden = true; $('say').textContent = at === 1 ? 'Pick a packet.' : `Bean ${at} of 10. You ${you}, computer ${it}.`;
  show();
}
function show() {
  const most = Math.max(now.long, ...pair.map((k) => TYPICAL[k].long));
  for (const [c, long, wide, fill] of [[$('left').querySelector('canvas'), TYPICAL[pair[0]].long, TYPICAL[pair[0]].wide, '#fff8e4'], [$('this'), now.long, now.wide, '#f0c98b'], [$('right').querySelector('canvas'), TYPICAL[pair[1]].long, TYPICAL[pair[1]].wide, '#fff8e4']]) { const [g, w, h] = canvas(c), k = Math.min((w * 0.86) / most, (h * 0.86) / (most * 0.75)); g.clearRect(0, 0, w, h); bean(g, w / 2, h / 2, long * k, wide * k, 0, fill); }
}
function choose(i) {
  const k = pair[i], good = k === now.truth, comp = now.first === now.truth;
  if (good) you++; if (comp) it++;
  ['left', 'right'].forEach((id, j) => { $(id).disabled = true; $(id).classList.add(pair[j] === now.truth ? 'right' : 'wrong'); });
  $('say').textContent = `${good ? 'Yes' : 'No'}, it's a ${NAMES[now.truth]}. The computer said ${NAMES[now.first]}. You ${you}, computer ${it}${at === 10 ? ', after ten' : ''}.`;
  $('next').textContent = at === 10 ? 'Ten more' : 'Next bean'; $('next').hidden = false; $('next').focus({ preventScroll: true, focusVisible: false });
}
$('left').onclick = () => choose(0); $('right').onclick = () => choose(1); $('next').onclick = next;
const all = () => { spill(); move(); show(); };
seed = 21; next(); all(); document.fonts.ready.then(all); addEventListener('resize', all);
