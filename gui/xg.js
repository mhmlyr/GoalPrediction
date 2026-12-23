// Feature extraction and model inference. Mirrors src/extract_shots.py, src/models.py and src/cnn.py.
// Checked against the Python predictions by test.html.
(function () {
  "use strict";
  const M = window.XG_MODELS, SIZE = 40;
  const OPP = 0, TEAM = 1, GK = 2;
  const POST_L = [120, 36], POST_R = [120, 44], GOAL = [120, 40];

  function arr(a) {
    const s = atob(a.data), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return { shape: a.shape, v: new Float32Array(u.buffer) };
  }
  const layer = (l) => ({ ...l, w: arr(l.w), b: arr(l.b) });
  const logreg = layer(M.logreg);
  const mlps = Object.fromEntries(Object.entries(M.mlps).map(([k, ls]) => [k, ls.map(layer)]));
  const cnns = Object.fromEntries(Object.entries(M.cnns).map(
    ([k, c]) => [k, { conv: c.conv.map(layer), head: c.head.map(layer) }]));

  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  function shotAngle(p) {
    const a = Math.abs(Math.atan2(44 - p[1], 120 - p[0]) - Math.atan2(36 - p[1], 120 - p[0]));
    return a > Math.PI ? 2 * Math.PI - a : a;
  }
  function inTriangle(p, a, b, c) {
    const s = (q, r) => (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1]);
    const d = [s(a, b), s(b, c), s(c, a)];
    return !(d.some((v) => v < 0) && d.some((v) => v > 0));
  }

  function features(shot) {
    const p = [shot.x, shot.y];
    const of = (role) => shot.players.filter((q) => q[2] === role);
    const gk = of(GK).at(-1), opp = of(OPP), team = of(TEAM);
    const inCone = (qs) => qs.filter((q) => inTriangle(q, p, POST_L, POST_R)).length;
    return {
      ...shot, distance: dist(p, GOAL), angle_rad: shotAngle(p),
      ff_n_players: shot.players.length, n_opp_in_cone: inCone(opp), n_team_in_cone: inCone(team),
      nearest_opp_dist: opp.length ? Math.min(...opp.map((q) => dist(p, q))) : null,
      gk_found: gk ? 1 : 0, gk_x: gk ? gk[0] : null, gk_y: gk ? gk[1] : null,
      gk_dist_to_shot: gk ? dist(p, gk) : null, gk_dist_to_goal_line: gk ? 120 - gk[0] : null,
      gk_dist_to_goal_centre: gk ? dist(gk, GOAL) : null,
    };
  }

  function vector(f) {
    const x = M.num.map((n, i) => ((f[n] ?? M.median[i]) - M.mean[i]) / M.scale[i]);
    for (const b of M.binary) x.push(f[b] ? 1 : 0);
    for (const [c, values] of Object.entries(M.cat)) for (const v of values) x.push(f[c] === v ? 1 : 0);
    return x;
  }

  // 4 x 40 x 40 image in the shot-aligned frame, values 0..1 in steps of 1/255
  function image(shot) {
    const img = new Float32Array(4 * SIZE * SIZE);
    const d = Math.max(Math.sqrt((120 - shot.x) ** 2 + (40 - shot.y) ** 2), 1e-9);
    const dx = (120 - shot.x) / d, dy = (40 - shot.y) / d;
    const uv = (q) => {
      const rx = q[0] - shot.x, ry = q[1] - shot.y;
      return [rx * dx + ry * dy, ry * dx - rx * dy];
    };
    const channel = { [OPP]: 1, [TEAM]: 2, [GK]: 0 };
    for (const q of shot.players) {
      const [u, v] = uv(q), c = channel[q[2]] * SIZE * SIZE;
      for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) {
        const g = Math.round(255 * Math.exp(-0.5 * ((u + 3.5 - i) ** 2 + (v + 19.5 - j) ** 2))) / 255;
        const k = c + i * SIZE + j;
        if (g > img[k]) img[k] = g;
      }
    }
    // Same expressions as render() in src/cnn.py: a cell centre can lie exactly on the edge of the
    // cone, and then even the rounding has to agree.
    const l = uv(POST_L), r = uv(POST_R), o = [0, 0];
    const side = (a, b, u, v) => (b[0] - a[0]) * (v - a[1]) - (b[1] - a[1]) * (u - a[0]);
    for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) {
      const u = i - 3.5, v = j - 19.5, s = [side(o, l, u, v), side(l, r, u, v), side(r, o, u, v)];
      if (s.every((q) => q >= 0) || s.every((q) => q <= 0)) img[3 * SIZE * SIZE + i * SIZE + j] = 1;
    }
    return img;
  }

  function dense(layers, x) {
    layers.forEach(({ w, b }, n) => {
      const [rows, cols] = w.shape, y = new Array(rows);
      for (let r = 0; r < rows; r++) {
        let s = b.v[r];
        for (let c = 0; c < cols; c++) s += w.v[r * cols + c] * x[c];
        y[r] = n < layers.length - 1 ? Math.max(0, s) : s;
      }
      x = y;
    });
    return x[0];
  }

  function conv({ w, b, stride, pad }, x, n) {
    const [co, ci, k] = w.shape, m = Math.floor((n + 2 * pad - k) / stride) + 1;
    const y = new Float32Array(co * m * m);
    for (let o = 0; o < co; o++) for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) {
      let s = b.v[o];
      for (let a = 0; a < k; a++) {
        const r = i * stride + a - pad;
        if (r < 0 || r >= n) continue;
        for (let e = 0; e < k; e++) {
          const c = j * stride + e - pad;
          if (c < 0 || c >= n) continue;
          for (let q = 0; q < ci; q++) s += w.v[((o * ci + q) * k + a) * k + e] * x[(q * n + r) * n + c];
        }
      }
      y[(o * m + i) * m + j] = Math.max(0, s);
    }
    return [y, m];
  }

  function cnn(net, img, x) {
    const A = SIZE * SIZE;
    let h = new Float32Array(6 * A), n = SIZE;
    h.set(img);
    for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) {
      h[4 * A + i * SIZE + j] = -1 + (2 * i) / (SIZE - 1);
      h[5 * A + i * SIZE + j] = -1 + (2 * j) / (SIZE - 1);
    }
    for (const l of net.conv) [h, n] = conv(l, h, n);
    const mean = [], max = [];
    for (let s = 0; s < h.length; s += n * n) {
      const part = h.subarray(s, s + n * n);
      mean.push(part.reduce((a, b) => a + b, 0) / part.length);
      max.push(Math.max(...part));
    }
    return dense(net.head, [...mean, ...max, ...x]);
  }

  // shot: {x, y, players: [[x, y, role]], body_part, shot_type, technique, play_pattern, flags...}
  function predict(shot) {
    const f = features(shot), x = vector(f), img = image(shot), out = { LogReg: sigmoid(dense([logreg], x)) };
    for (const k in mlps) out[k] = sigmoid(dense(mlps[k], x));
    out["CNN-base"] = sigmoid(cnn(cnns["CNN-base"], img, M.base_idx.map((i) => x[i])));
    out["CNN-full"] = sigmoid(cnn(cnns["CNN-full"], img, x));
    return { features: f, image: img, xg: out };
  }

  window.XG = { predict, SIZE, OPP, TEAM, GK, categories: M.cat, examples: M.examples };
})();
