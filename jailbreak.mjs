// jailbreak.mjs - 1,000 tiny neural nets locked in a terminal. Nobody tells them how to get out.
// run:  node jailbreak.mjs      (truecolor terminal, 60 x 38 or bigger, zero dependencies)
const N = 1000, W = 86, H = 60, T = 720, IN = 21, HID = 12, OUT = 2, G = (IN + 1) * HID + (HID + 1) * OUT;
let seed = 8; const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-9)) * Math.cos(6.28318 * rnd());

// ---- the prison: 4 cells, 3 gaps, 1 exit
const wall = new Uint8Array(W * H), hot = new Uint8Array(W * H), START = [9, 9];
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++)
  wall[y * W + x] = +(y < 1 || y >= H - 1 || x < 1 || (x >= W - 1 && !(y > 4 && y < 15)) || ((x === 21 || x === 64) && !(y > 44 && y < 57)) || (x === 42 && !(y > 2 && y < 15)));
const dist = new Float32Array(W * H).fill(1e9), q = [];      // steps to the exit, used only to score a run
for (let y = 5; y < 15; y++) { dist[y * W + W - 1] = 0; q.push(y * W + W - 1); }
for (let i = 0; i < q.length; i++) for (const d of [1, -1, W, -W]) { const p = q[i] + d; if (p >= 0 && p < W * H && !wall[p] && dist[p] > 1e8) { dist[p] = dist[q[i]] + 1; q.push(p); } }
const FAR = dist[START[1] * W + START[0]];

function lasers(t) {
  hot.fill(0);
  const set = (x, y) => { x |= 0; y |= 0; if (x > 0 && y > 0 && x < W - 1 && y < H - 1 && !wall[y * W + x]) hot[y * W + x] = 1; };
  if (t % 100 < 55) for (let x = 1; x < 21; x++) set(x, 29);                                        // gate that blinks
  const s = Math.sin(t / 26) * 4.5; for (let k = 0; k < 11; k++) { set(22 + 4.5 + s + k, 40); set(22 + 4.5 - s + k, 23); } // sliders
  for (let k = -10; k <= 10; k += .5) { const a = t / 38; set(53 + Math.cos(a) * k, 30 + Math.sin(a) * k); }               // rotor
  for (const [cx, cy, r, w] of [[70, 34, 4, 31], [79, 24, 4, 24]]) { const y = cy + Math.sin(t / w) * 9;                   // patrols
    for (let a = 0; a < 6.28; a += .15) for (let j = 0; j <= r; j++) set(cx + Math.cos(a) * j, y + Math.sin(a) * j); }
}

// ---- one generation: 8 eyes (wall + laser), speed and position in, 2 muscles out
const DX = [1, .707, 0, -.707, -1, -.707, 0, .707], DY = [0, .707, 1, .707, 0, -.707, -1, -.707];
function born() { const a = new Float32Array(N * G); for (let i = 0; i < a.length; i++) a[i] = gauss() * .9; return a; }
function* life(gen) {
  const s = { x: new Float32Array(N), y: new Float32Array(N), vx: new Float32Array(N), vy: new Float32Array(N), state: new Uint8Array(N), best: new Float32Array(N).fill(FAR), out: new Uint16Array(N), seen: new Uint16Array(N),
    t: 0, alive: N, escaped: 0, caught: 0, lead: 0, died: [] };
  const legs = new Float32Array(N); for (let i = 0; i < N; i++) { s.x[i] = 3 + rnd() * 15; s.y[i] = 3 + rnd() * 22; legs[i] = .13 + rnd() * .08; }   // random spot, random speed
  const inp = new Float32Array(IN), hid = new Float32Array(HID);
  for (; s.t < T && s.alive; s.t++) {
    lasers(s.t); s.died.length = 0; let lead = -1;
    for (let i = 0; i < N; i++) if (!s.state[i] && (lead < 0 || s.best[i] < s.best[lead])) lead = i;
    s.lead = lead;
    for (let i = 0; i < N; i++) {
      if (s.state[i]) continue;
      for (let d = 0; d < 8; d++) { inp[d] = inp[d + 8] = 0;
        for (let k = 1; k < 17; k++) { const X = (s.x[i] + DX[d] * k * 1.4) | 0, Y = (s.y[i] + DY[d] * k * 1.4) | 0; if (X >= W || X < 0 || Y < 0 || Y >= H) break; const p = Y * W + X; if (hot[p]) { inp[d + 8] = 1 - k / 17; break; } if (wall[p]) { inp[d] = 1 - k / 17; break; } } }
      inp[16] = s.vx[i]; inp[17] = s.vy[i]; inp[18] = s.x[i] / 43 - 1; inp[19] = s.y[i] / 30 - 1; inp[20] = Math.sin(s.x[i] / 6.8);
      let g = i * G; const act = [0, 0];
      for (let h = 0; h < HID; h++) { let v = gen[g++]; for (let k = 0; k < IN; k++) v += gen[g++] * inp[k]; hid[h] = Math.tanh(v); }
      for (let o = 0; o < OUT; o++) { let v = gen[g++]; for (let h = 0; h < HID; h++) v += gen[g++] * hid[h]; act[o] = Math.tanh(v); }
      s.vx[i] = s.vx[i] * .8 + act[0] * legs[i]; s.vy[i] = s.vy[i] * .8 + act[1] * legs[i];
      const nx = s.x[i] + s.vx[i], ny = s.y[i] + s.vy[i];
      if (nx >= W - 1) { s.state[i] = 2; s.out[i] = s.t; s.best[i] = 0; s.escaped++; s.alive--; continue; }
      if (!wall[(s.y[i] | 0) * W + (nx | 0)]) s.x[i] = nx; else s.vx[i] = 0;
      if (!wall[(ny | 0) * W + (s.x[i] | 0)]) s.y[i] = ny; else s.vy[i] = 0;
      const p = (s.y[i] | 0) * W + (s.x[i] | 0);
      if (dist[p] < s.best[i]) { s.best[i] = dist[p]; s.seen[i] = s.t; }
      if (hot[p] || s.t - s.seen[i] > 130) { s.state[i] = 1; s.caught++; s.alive--; s.died.push(i); }   // hit, or standing still
    }
    yield s;
  }
}

// ---- evolution: the ones that got furthest have mutated children. that is the whole training
function breed(gen, s, g) {
  const cool = Math.max(.12, 1 - g / 22);                                 // smaller mutations as they get better
  const fit = i => s.state[i] === 2 ? 1000 + T - s.out[i] : FAR - s.best[i];
  const rank = [...Array(N).keys()].sort((a, b) => fit(b) - fit(a)), next = new Float32Array(N * G);
  for (let i = 0; i < N; i++) {
    const a = rank[i < 20 ? i : (rnd() * rnd() * 120) | 0], rate = i < 20 ? 0 : i < 900 ? .06 : .25, amp = i < 900 ? .3 * cool : .7;
    for (let k = 0; k < G; k++) next[i * G + k] = gen[a * G + k] + (rnd() < rate ? gauss() * amp : 0);
  }
  return next;
}

// ---- drawing: plain text, swarm in braille dots (8 per character)
const COLS = 60, ROWS = 38, MW = 56, MH = 20, TOP = 4, LEFT = 2, BIT = [[1, 8], [2, 16], [4, 32], [64, 128]];
const WHITE = [240, 240, 245], GREY = [125, 130, 145], ORANGE = [255, 150, 90], RED = [255, 62, 78], GREEN = [70, 255, 140], STEEL = [112, 120, 150], DIM = [44, 47, 58];
let cells = []; const trail = new Float32Array(MW * 2 * MH * 4), crosses = new Map(), score = new Map();
const put = (x, y, str, c) => { [...str].forEach((ch, i) => { if (x + i < COLS) cells[y * COLS + x + i] = [ch, c]; }); };
const isWall = (c, r) => wall[Math.min(H - 1, (r * 3 + 1.5) | 0) * W + (c === 13 ? 21 : c === 27 ? 42 : c === 41 ? 64 : 0)] && (c === 13 || c === 27 || c === 41);

function track(s, keep) {                                    // remember where everybody was, fading out
  for (let i = 0; i < trail.length; i++) trail[i] *= keep;
  for (const [k, v] of crosses) v > 1 ? crosses.set(k, v - 1) : crosses.delete(k);
  const cell = i => { let dx = Math.min(111, s.x[i] * 112 / W | 0); const r = Math.min(MH - 1, s.y[i] / 3 | 0), c = dx >> 1; if (isWall(c, r)) dx = s.x[i] < [21, 42, 64][(c - 13) / 14] ? c * 2 - 1 : c * 2 + 2; return [dx, r]; };
  for (let i = 0; i < N; i++) if (!s.state[i]) { const [dx] = cell(i); trail[Math.min(79, s.y[i] * 80 / H | 0) * 112 + dx] = 1; }
  for (const i of s.died) { const [dx, r] = cell(i); crosses.set(r * MW + (dx >> 1), 9); }
}
function draw(s, g, say, color) {
  cells = []; put(1, 0, '1,000 AIs locked in. 1 exit.', WHITE); put(1, 1, '\u28ff', ORANGE); put(3, 1, 'AI', GREY); put(8, 1, '\u2501\u2501', RED); put(11, 1, 'laser', GREY); put(19, 1, 'x', RED); put(21, 1, 'caught', GREY); put(1, 2, 'they learn to escape by themselves', ORANGE);
  put(1, TOP - 1, '\u256d' + '\u2500'.repeat(MW) + '\u256e', STEEL); put(1, TOP + MH, '\u2570' + '\u2500'.repeat(MW) + '\u256f', STEEL);
  for (let r = 0; r < MH; r++) {
    put(1, TOP + r, '\u2502', STEEL); if (r < 1 || r > 4) put(LEFT + MW, TOP + r, '\u2502', STEEL);
    for (let c = 0; c < MW; c++) {
      if (isWall(c, r)) { put(LEFT + c, TOP + r, '\u2502', STEEL); continue; }
      let bits = 0, red = 0, lit = 0;
      for (let y = 0; y < 4; y++) for (let x = 0; x < 2; x++) { const dx = c * 2 + x, dy = r * 4 + y, p = (dy * H / 80 | 0) * W + (dx * W / 112 | 0); if (hot[p]) red |= BIT[y][x]; const v = trail[dy * 112 + dx]; if (v > .25) { bits |= BIT[y][x]; lit = Math.max(lit, v); } }
      if (crosses.has(r * MW + c)) put(LEFT + c, TOP + r, 'x', RED); else if (red) put(LEFT + c, TOP + r, String.fromCharCode(0x2800 + red), RED); else if (bits) put(LEFT + c, TOP + r, String.fromCharCode(0x2800 + bits), ORANGE.map(k => k * Math.min(1, .25 + lit * .75) | 0));
    }
  }
  for (let r = 1; r < 5; r++) put(LEFT + MW, TOP + r, '\u25b6', GREEN); put(LEFT + MW - 5, TOP + 2, 'EXIT', GREEN);
  put(1, 26, `generation ${g}`, WHITE); put(16, 26, say, color || GREY);
  [['escaped', s.escaped, s.escaped ? GREEN : GREY], ['caught', s.caught, RED], ['inside', s.alive, ORANGE]].forEach(([name, v, c], i) => { const x = 1 + i * 20;
    put(x, 28, '\u256d' + '\u2500'.repeat(16) + '\u256e', STEEL); put(x, 29, '\u2502', STEEL); put(x + 17, 29, '\u2502', STEEL); put(x, 30, '\u2570' + '\u2500'.repeat(16) + '\u256f', STEEL);
    put(x + 2, 29, name, GREY); put(x + 16 - String(v).length, 29, String(v), c); });
  for (let i = 1; i <= 24; i++) { const v = score.get(i) ?? 0, n = v ? Math.max(1, Math.round(v / 1000 * 40)) : 0, x = 5 + i * 2;      // one bar per generation
    for (let r = 0; r < 5; r++) { const k = Math.min(8, n - r * 8); if (k > 0) put(x, 35 - r, String.fromCharCode(0x2580 + k), GREEN); else if (!r) put(x, 35, '\u2581', DIM); } }
  put(1, 31, 'escaped per generation', GREY); put(1, 37, 'gen', GREY); for (const i of [1, 6, 12, 18, 24]) put(5 + i * 2 - (i > 9 ? 1 : 0), 37, String(i), GREY);
}
// ---- the show: watch gen 1, fast-forward, watch the first one get out, fast-forward, open the gates
function* show(LAST = 24) {
  let gen = born(), first = 0;
  for (let g = 1; g <= LAST; g++) {
    const replay = seed; let end; for (const s of life(gen)) end = s; const after = seed;
    const isFirst = end.escaped && !first; if (isFirst) first = g;
    const slow = g === 1 || isFirst || g === LAST, speed = g === 1 ? 1 : slow ? 2 : g < 4 ? 8 : !first ? 20 : 30, out = isFirst ? Math.min(...end.out.filter(Boolean)) : 0;
    const say = g === 1 ? 'no idea what to do' : slow ? (isFirst ? 'one of them is close' : 'they know the way now') : 'the best ones get copied, learning';
    trail.fill(0); crosses.clear(); let n = 0, s; seed = replay;
    for (s of life(gen)) { track(s, slow ? .86 : .965); if (s.t >= (g === 1 ? 190 : isFirst ? out + 2 : T)) break; if (n++ % (s.alive < 40 ? speed * 8 : speed) === 0) { draw(s, g, say); yield { cells, g, s }; } }
    score.set(g, end.escaped);
    if (slow) for (let k = 0; k < (g === 1 ? 50 : isFirst ? 80 : 110); k++) { draw(g === 1 ? end : s, g, g === 1 ? 'nobody got out' : isFirst ? 'ONE GOT OUT' : `${end.escaped} GOT OUT`, g === 1 ? RED : k % 20 < 14 ? GREEN : WHITE); yield { cells, g, s, hold: 1 }; }
    seed = after; gen = breed(gen, end, g);
    if (typeof LOG === 'function') LOG(g, end.escaped, FAR - Math.min(...end.best), end.t);
  }
}

// ---- terminal output
if (typeof process !== 'undefined' && process.argv?.[1]?.endsWith('jailbreak.mjs')) (async () => {
  const quit = () => { process.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l'); process.exit(); }; process.on('SIGINT', quit);
  process.stdout.write('\x1b[?1049h\x1b[?25l\x1b[2J');
  for (const f of show()) {
    let o = '\x1b[H';
    for (let r = 0; r < ROWS; r++) { for (let c = 0; c < COLS; c++) { const t = f.cells[r * COLS + c]; o += t ? `\x1b[38;2;${t[1].join(';')}m${t[0]}` : ' '; } o += r < ROWS - 1 ? '\n' : ''; }
    process.stdout.write(o); await new Promise(r => setTimeout(r, 16));
  }
  await new Promise(r => setTimeout(r, 4000)); quit();
})();