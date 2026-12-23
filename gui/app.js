// Interface: draggable pitch, shot controls and result bars. The models are in xg.js.
(function () {
  "use strict";
  const { predict, SIZE, OPP, TEAM, GK, categories, examples } = window.XG;
  const YARD = 0.9144, MIN_X = 70;
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const svg = $("pitch"), controls = $("controls").elements;

  const MODELS = [
    ["LogReg", "Logistic Reg.", "linear baseline"],
    ["MLP-A", "MLP-A", "1 hidden layer"],
    ["MLP-B", "MLP-B", "2 hidden layers"],
    ["MLP-C", "MLP-C", "MLP-B + dropout"],
    ["CNN-base", "CNN-base", "image, no player data"],
    ["CNN-full", "CNN-full", "image + all numbers"],
  ];
  const FLAGS = [
    ["first_time", "First-time shot"], ["under_pressure", "Under pressure"], ["one_on_one", "One-on-one"],
    ["open_goal", "Open goal"], ["follows_dribble", "After a dribble"], ["aerial_won", "Aerial duel won"],
  ];
  // Only combinations that occur in the data
  const FOOT = ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick", "Backheel"];
  const TECHNIQUES = { "Right Foot": FOOT, "Left Foot": FOOT, Head: ["Normal", "Diving Header", "Lob"], Other: ["Normal", "Lob"] };

  let shot, original = null, selected = null, queued = false;

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.append(e);
    return e;
  }
  const options = (select, values, value) => {
    select.replaceChildren(...values.map((v) => new Option(v, v)));
    select.value = values.includes(value) ? value : values[0];
  };

  // ---- pitch: StatsBomb (x, y) is drawn at (y, 120 - x), attacking upwards ----
  const lines = el("g", { class: "lines" }, svg);
  el("path", { d: "M0 60V0H80V60M18 0V18H62V0M30 0V6H50V0M32 18A10 10 0 0 0 48 18" }, lines);
  el("circle", { cx: 40, cy: 12, r: 0.3 }, lines);
  el("path", { class: "goal", d: "M36 0V-2H44V0" }, svg);
  const cone = el("polygon", { class: "cone" }, svg);
  const layer = el("g", {}, svg);

  function piece(cls, label, name, get, set, player = null) {
    const g = el("g", { class: `piece ${cls}`, tabindex: 0, role: "button", "aria-label": name }, layer);
    const r = cls === "ball" ? 0.85 : 1.25;
    el("circle", { class: "hit", r: 2.3 }, g);
    el("circle", { class: "ring", r: r + 0.6 }, g);
    el("circle", { class: "body", r }, g);
    if (label) el("text", {}, g).textContent = label;
    const item = { g, player, place() { const [x, y] = get(); g.setAttribute("transform", `translate(${y} ${120 - x})`); } };
    const move = (x, y) => {
      set(Math.min(120, Math.max(MIN_X, x)), Math.min(80, Math.max(0, y)));
      item.place(); changed();
    };
    g.addEventListener("pointerdown", (e) => { g.setPointerCapture(e.pointerId); select(item); });
    g.addEventListener("pointermove", (e) => {
      if (!g.hasPointerCapture(e.pointerId)) return;
      const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
      move(120 - p.y, p.x);
    });
    g.addEventListener("focus", () => select(item));
    g.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 2 : 0.5, [x, y] = get();
      const d = { ArrowUp: [step, 0], ArrowDown: [-step, 0], ArrowLeft: [0, -step], ArrowRight: [0, step] }[e.key];
      if (d) { e.preventDefault(); move(x + d[0], y + d[1]); }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); removeSelected(); }
    });
    item.place();
    return item;
  }

  function select(item) {
    selected = item;
    for (const g of layer.children) g.classList.toggle("selected", item !== null && g === item.g);
    $("remove").disabled = !item || !item.player;
  }

  function drawPieces() {
    layer.replaceChildren();
    const names = { [OPP]: ["opp", "", "Opponent"], [TEAM]: ["team", "", "Teammate"], [GK]: ["gk", "GK", "Goalkeeper"] };
    for (const q of shot.players) {
      const [cls, label, name] = names[q[2]];
      piece(cls, label, name, () => q, (x, y) => { q[0] = x; q[1] = y; }, q);
    }
    piece("ball", "", "Ball", () => [shot.x, shot.y], (x, y) => {
      shot.x = Math.min(x, 119.5); shot.y = y;
    });
    const hasGk = shot.players.some((q) => q[2] === GK);
    $("toggleGk").querySelector("span").textContent = hasGk ? "Remove goalkeeper" : "Add goalkeeper";
    select(null);
  }

  function removeSelected() {
    const q = selected && selected.player;
    if (!q) return;
    shot.players.splice(shot.players.indexOf(q), 1);
    drawPieces(); changed();
  }

  // New players go to the first free place around the line between ball and goal
  function add(role) {
    const free = (x, y) => shot.players.every((q) => Math.hypot(q[0] - x, q[1] - y) > 3);
    const base = role === GK ? [118, 40] : [(shot.x + 120) / 2, (shot.y + 40) / 2];
    let p = base;
    for (let k = 1; role !== GK && !free(...p) && k < 60; k++) {
      p = [base[0] + 0.45 * k * Math.cos(2.4 * k), base[1] + 0.45 * k * Math.sin(2.4 * k)];
    }
    shot.players.push([Math.min(119, Math.max(MIN_X, p[0])), Math.min(79, Math.max(1, p[1])), role]);
    drawPieces(); changed();
  }

  // ---- controls ----
  function fillControls() {
    options(controls.body_part, ["Right Foot", "Left Foot", "Head", "Other"], shot.body_part);
    options(controls.shot_type, ["Open Play", "Free Kick"], shot.shot_type);
    syncControls();
    for (const [f] of FLAGS) controls[f].checked = !!shot[f];
  }
  function syncControls() {
    options(controls.technique, TECHNIQUES[shot.body_part], shot.technique);
    shot.technique = controls.technique.value;
    // every direct free kick in the data has the play pattern "From Free Kick"
    const freeKick = shot.shot_type === "Free Kick";
    options(controls.play_pattern, freeKick ? ["From Free Kick"] : categories.play_pattern,
      freeKick ? "From Free Kick" : shot.play_pattern);
    controls.play_pattern.disabled = freeKick;
    shot.play_pattern = controls.play_pattern.value;
  }

  // ---- results ----
  const rows = Object.fromEntries(MODELS.map(([key, name, note]) => {
    const row = document.createElement("div");
    row.className = "result";
    row.innerHTML = `<div><b>${name}</b><small>${note}</small></div><div class="track"><div class="fill"></div></div><div class="value"></div>`;
    $("results").append(row);
    return [key, row];
  }));

  function changed() {
    if (original) { original = null; $("example").value = ""; }
    queue();
  }
  function queue() {
    if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; render(); }); }
  }

  function render() {
    const { features: f, image, xg } = predict(shot);
    for (const [key, name] of MODELS) {
      const p = xg[key];
      rows[key].querySelector(".fill").style.width = `${100 * p}%`;
      rows[key].querySelector(".value").textContent = p.toFixed(2);
      rows[key].title = `${name}: ${(100 * p).toFixed(1)}% chance of a goal`;
    }
    cone.setAttribute("points", `${shot.y},${120 - shot.x} 36,0 44,0`);
    const metres = (v) => (v === null ? "none" : `${(v * YARD).toFixed(1)} m`);
    const facts = [["Distance", metres(f.distance)], ["Goal angle", `${(f.angle_rad * 180 / Math.PI).toFixed(0)}°`],
      ["Opponents in cone", f.n_opp_in_cone], ["Nearest opponent", metres(f.nearest_opp_dist)]];
    $("facts").innerHTML = facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
    $("reference").textContent = original
      ? `What happened: ${original.is_goal ? "goal" : "no goal"}. StatsBomb's own model gave this shot ${original.statsbomb_xg.toFixed(2)}.`
      : "Edited shot, so there is no real outcome to compare with.";
    drawImage(image);
  }

  function drawImage(img) {
    const ctx = $("cnnView").getContext("2d"), px = 240 / SIZE, A = SIZE * SIZE;
    const layers = [[3, [242, 193, 78], 0.6], [2, [47, 100, 160], 1], [1, [194, 59, 78], 1], [0, [27, 42, 47], 1]];
    for (let i = 0; i < SIZE; i++) for (let j = 0; j < SIZE; j++) {
      let c = [255, 255, 255];
      for (const [ch, col, s] of layers) {
        const a = img[ch * A + i * SIZE + j] * s;
        c = c.map((v, k) => v * (1 - a) + col[k] * a);
      }
      ctx.fillStyle = `rgb(${c.map(Math.round).join()})`;
      ctx.fillRect(j * px, (SIZE - 1 - i) * px, px, px);
    }
  }

  function load(example) {
    shot = structuredClone(example);
    original = example;
    fillControls(); drawPieces(); queue();
  }

  // ---- wiring ----
  $("flags").innerHTML = FLAGS.map(([f, name]) => `<label><input type="checkbox" name="${f}">${name}</label>`).join("");
  $("example").append(new Option("Edited shot", ""), ...examples.map((e, i) => new Option(e.label, i)));
  $("example").options[0].disabled = true;
  $("example").addEventListener("change", (e) => load(examples[e.target.value]));
  $("addOpp").addEventListener("click", () => add(OPP));
  $("addTeam").addEventListener("click", () => add(TEAM));
  $("toggleGk").addEventListener("click", () => {
    const i = shot.players.findIndex((q) => q[2] === GK);
    if (i < 0) return add(GK);
    shot.players.splice(i, 1); drawPieces(); changed();
  });
  $("remove").addEventListener("click", removeSelected);
  $("controls").addEventListener("change", (e) => {
    shot[e.target.name] = e.target.type === "checkbox" ? Number(e.target.checked) : e.target.value;
    syncControls(); changed();
  });
  $("example").value = "0";
  load(examples[0]);
})();
