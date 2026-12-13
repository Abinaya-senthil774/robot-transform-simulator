// app.js - connects the HTML inputs to robot_transforms.py running in the browser (Pyodide).
// Flow: read inputs -> send JSON to Python -> Python returns matrices/text/plot -> show them.
//
// The input panels are described in the SIMS table below and built from it, so the
// names of the fields must match the keyword arguments of the sim_* functions in Python.

let webCall = null;                                   // Python function robot_transforms.web_call
const state = { dim: 2, tab: "frames" };
const ran = {};                                       // which panels have been drawn already
const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function setStatus(msg, kind = "") {
  const s = $("#status");
  s.textContent = msg;
  s.className = "status " + kind;
}

// ---------------------------------------------------------------- panel description
const num   = (name, label, value) => ({ type: "number", name, label, value });
const slide = (name, label, value, min, max) => ({ type: "range", name, label, value, min, max });
const pose2 = (s, a, b, c) => [num("theta" + s, "rotation θ (°)", a), num("x" + s, "x", b), num("y" + s, "y", c)];
const pose3 = (s, v) => [num("roll" + s, "roll (° about x)", v[0]), num("pitch" + s, "pitch (° about y)", v[1]),
                         num("yaw" + s, "yaw (° about z)", v[2]), num("x" + s, "x", v[3]),
                         num("y" + s, "y", v[4]), num("z" + s, "z", v[5])];
const VIEW = { legend: "Camera (rotate the 3D view)",
               fields: [slide("view_azim", "azimuth (°)", -60, -180, 180), slide("view_elev", "elevation (°)", 25, -90, 90)] };

const SIMS = {
  frames2d: {
    hint: "Three frames: A (world) ← B ← C. T_AB is the pose of B in A, T_BC the pose of C in B. " +
          "A point is measured in C; find it in B and A.",
    groups: [
      { legend: "T_AB (B in A)", fields: pose2("1", 30, 2, 1) },
      { legend: "T_BC (C in B)", fields: pose2("2", 45, 1.5, 0) },
      { legend: "Point p measured in frame C", fields: [num("px", "x", 1), num("py", "y", 0.5)] },
    ],
  },
  frames3d: {
    hint: "Same idea in 3D. Orientation = roll-pitch-yaw, R = Rz(yaw) · Ry(pitch) · Rx(roll). " +
          "Colours: red = x, green = y, blue = z.",
    groups: [
      { legend: "T_AB (B in A)", fields: pose3("1", [20, 10, 30, 2, 1, 0.5]) },
      { legend: "T_BC (C in B)", fields: pose3("2", [0, 30, 45, 1.5, 0, 0.5]) },
      { legend: "Point p measured in frame C", fields: [num("px", "x", 1), num("py", "y", 0.5), num("pz", "z", 0.5)] },
      VIEW,
    ],
  },
  mobile2d: {
    hint: "A sensor on a mobile robot reports an obstacle as distance + bearing. Convert it " +
          "sensor → robot → world with T_WS = T_WR @ T_RS.",
    groups: [
      { legend: "T_WR: robot pose in world", fields: [num("rx", "x", 2), num("ry", "y", 1), num("rtheta", "heading θ (°)", 30)] },
      { legend: "T_RS: sensor mounted on robot", fields: [num("sx", "x", 0.4), num("sy", "y", 0), num("stheta", "rotation θ (°)", 10)] },
      { legend: "Sensor reading", fields: [num("distance", "distance", 1.6), num("bearing", "bearing (°)", 20)] },
    ],
  },
  mobile3d: {
    hint: "A rover or drone with a 3D sensor. The reading is distance + bearing (left/right) + tilt (up/down). " +
          "Convert it sensor → robot → world with T_WS = T_WR @ T_RS.",
    groups: [
      { legend: "T_WR: robot pose in world", fields: [num("rx", "x", 2), num("ry", "y", 1), num("rz", "z", 0.3),
          num("rroll", "roll (°)", 5), num("rpitch", "pitch (°)", -10), num("ryaw", "yaw (°)", 30)] },
      { legend: "T_RS: sensor mounted on robot", fields: [num("sx", "x", 0.4), num("sy", "y", 0), num("sz", "z", 0.3),
          num("sroll", "roll (°)", 0), num("spitch", "pitch (°)", 15), num("syaw", "yaw (°)", 10)] },
      { legend: "Sensor reading", fields: [num("distance", "distance", 1.8), num("bearing", "bearing (°)", 20), num("tilt", "tilt (°)", 15)] },
      VIEW,
    ],
  },
  arm2d: {
    hint: "Planar arm. Frame i sits at the tip of link i; frame 0 is the base. Drag the angle sliders.",
    arm: { dim: 2, n: 3 },
    groups: [
      { legend: "Point measured on a link", fields: [{ type: "select", name: "frame_k", label: "in frame" },
                                                     num("px", "x", 0.2), num("py", "y", 0.1)] },
    ],
  },
  arm3d: {
    hint: "Spatial arm. Each joint rotates about an axis (x, y or z) of the previous frame; each link is a " +
          "3D offset (x, y, z). Default: a vertical column with a z-joint (yaw) and two y-joints (pitch).",
    arm: { dim: 3, n: 3 },
    groups: [
      { legend: "Point measured on a link", fields: [{ type: "select", name: "frame_k", label: "in frame" },
                                                     num("px", "x", 0.2), num("py", "y", 0.1), num("pz", "z", 0)] },
      VIEW,
    ],
  },
  tests: { hint: "", groups: [] },
};

const ARM_DEFAULTS = {
  2: { lengths: [1.0, 0.8, 0.5, 0.4], angles: [40, 30, -50, 20] },
  3: { axes: ["z", "y", "y", "y"], angles: [30, -50, 70, 20],
       offsets: [[0, 0, 0.6], [0.8, 0, 0], [0.6, 0, 0], [0.4, 0, 0]] },
};

// ---------------------------------------------------------------- build the panels
function createField(f) {
  const label = el("label");
  label.appendChild(el("span", "", f.label));
  let input;
  if (f.type === "select") {
    input = el("select");
  } else {
    input = el("input");
    input.type = f.type;
    input.value = f.value;
    if (f.type === "number") input.step = "any";
    if (f.type === "range") { input.min = f.min; input.max = f.max; input.step = 1; }
  }
  input.name = f.name;
  if (f.type === "range") {
    const out = el("output", "", f.value + "°");
    input.addEventListener("input", () => { out.textContent = input.value + "°"; });
    label.appendChild(out);
  }
  label.appendChild(input);
  return label;
}

function createGroup(g) {
  const fs = el("fieldset");
  fs.appendChild(el("legend", "", g.legend));
  g.fields.forEach(f => fs.appendChild(createField(f)));
  return fs;
}

function createArmFieldset(cfg) {
  const d = ARM_DEFAULTS[cfg.dim];
  const fs = el("fieldset", "arm");
  fs.appendChild(el("legend", "", cfg.dim === 2 ? "Arm" : "Joints and links"));
  const nLabel = el("label");
  nLabel.appendChild(el("span", "", "number of joints"));
  const nSel = el("select", "arm-n");
  [1, 2, 3, 4].forEach(k => { const o = el("option", "", String(k)); o.value = k; nSel.appendChild(o); });
  nSel.value = cfg.n;
  nLabel.appendChild(nSel);
  fs.appendChild(nLabel);

  for (let i = 0; i < 4; i++) {                       // 4 rows always exist; extra ones are hidden
    const row = el("div", "arm-row");
    row.appendChild(el("span", "tag", "Joint " + (i + 1)));
    if (cfg.dim === 2) {
      const l = el("label"); l.appendChild(el("span", "", "link length"));
      const len = el("input", "len"); len.type = "number"; len.step = "any"; len.min = "0.1"; len.value = d.lengths[i];
      l.appendChild(len); row.appendChild(l);
    } else {
      const a = el("label"); a.appendChild(el("span", "", "rotates about axis"));
      const axis = el("select", "axis");
      ["x", "y", "z"].forEach(c => { const o = el("option", "", c); o.value = c; axis.appendChild(o); });
      axis.value = d.axes[i]; a.appendChild(axis); row.appendChild(a);
      const o = el("label"); o.appendChild(el("span", "", "link offset x, y, z"));
      const trip = el("span", "triple");
      d.offsets[i].forEach(v => {
        const inp = el("input", "off"); inp.type = "number"; inp.step = "any"; inp.value = v; trip.appendChild(inp);
      });
      o.appendChild(trip); row.appendChild(o);
    }
    const qLabel = el("label"); qLabel.appendChild(el("span", "", "angle q" + (i + 1)));
    const out = el("output", "", d.angles[i] + "°");
    const ang = el("input", "ang"); ang.type = "range"; ang.min = -180; ang.max = 180; ang.step = 1; ang.value = d.angles[i];
    ang.addEventListener("input", () => { out.textContent = ang.value + "°"; });
    qLabel.appendChild(out); qLabel.appendChild(ang); row.appendChild(qLabel);
    fs.appendChild(row);
  }
  return fs;
}

function updateArmRows(panel) {
  const n = parseInt($(".arm-n", panel).value, 10);
  $$(".arm-row", panel).forEach((row, i) => { row.hidden = i >= n; });
  const sel = $("select[name=frame_k]", panel);
  const previous = parseInt(sel.value, 10);
  sel.replaceChildren();
  for (let k = 1; k <= n; k++) {
    const o = el("option", "", k === n ? k + " (tool)" : String(k));
    o.value = k; sel.appendChild(o);
  }
  sel.value = (previous >= 1 && previous <= n) ? previous : n;
}

function createPanel(sim, cfg) {
  const sec = el("section", "tab");
  sec.id = "tab-" + sim;
  if (sim === "tests") {
    const out = el("div", "output wide");
    out.appendChild(el("p", "hint",
      "Every test checks a mathematical law and reports the measured numerical error against a tolerance. " +
      "The six core tests (identity, orthogonality, determinant, composition, inverse, randomized round trip) " +
      "run in both 2D and 3D, followed by extra checks of conventions and robot kinematics. " +
      "They run the same Python code that drives the simulator."));
    const btn = el("button", "primary", "Run validation tests");
    btn.id = "run-tests";
    btn.addEventListener("click", () => runSim("tests"));
    out.appendChild(btn);
    out.appendChild(el("div", "results"));
    sec.appendChild(out);
    return sec;
  }
  const layout = el("div", "layout");
  const form = el("form", "controls");
  form.addEventListener("submit", e => e.preventDefault());
  form.appendChild(el("p", "hint", cfg.hint));
  if (cfg.arm) form.appendChild(createArmFieldset(cfg.arm));
  cfg.groups.forEach(g => form.appendChild(createGroup(g)));
  const out = el("div", "output");
  const img = el("img", "plot"); img.alt = "Plot for " + sim;
  out.appendChild(img);
  out.appendChild(el("div", "results"));
  layout.appendChild(form); layout.appendChild(out);
  sec.appendChild(layout);

  if (cfg.arm) {
    updateArmRows(sec);
    $(".arm-n", sec).addEventListener("change", () => updateArmRows(sec));
  }
  form.addEventListener("input", () => schedule(sim));    // any change in the form re-runs the simulation
  form.addEventListener("change", () => schedule(sim));
  return sec;
}

// ---------------------------------------------------------------- start Python
async function boot() {
  try {
    setStatus("Downloading Python… (first load takes 20-40 s, later loads are cached)");
    const pyodide = await loadPyodide();
    setStatus("Loading numpy and matplotlib…");
    await pyodide.loadPackage(["numpy", "matplotlib"]);
    setStatus("Loading robot_transforms.py…");
    const resp = await fetch("robot_transforms.py");
    if (!resp.ok) throw new Error("could not fetch robot_transforms.py (HTTP " + resp.status + ")");
    pyodide.FS.writeFile("/home/pyodide/robot_transforms.py", await resp.text());
    pyodide.runPython(
      "import sys, importlib\n" +
      "sys.path.insert(0, '/home/pyodide')\n" +
      "importlib.invalidate_caches()\n" +
      "import robot_transforms\n");
    webCall = pyodide.runPython("robot_transforms.web_call");
    setStatus("Ready", "ok");
    showActive();
  } catch (err) {
    setStatus("Could not start Python: " + err.message +
      " (If you opened index.html as a file, serve it instead: python -m http.server)", "error");
    console.error(err);
  }
}

// ---------------------------------------------------------------- inputs -> Python
function collectArgs(sim) {
  const panel = $("#tab-" + sim);
  const args = {};
  $$("input[name], select[name]", panel).forEach(e => { args[e.name] = parseFloat(e.value); });
  if (sim.startsWith("arm")) {
    const n = parseInt($(".arm-n", panel).value, 10);
    const rows = $$(".arm-row", panel).slice(0, n);
    args.angles = rows.map(r => parseFloat($(".ang", r).value));
    if (sim === "arm2d") {
      args.lengths = rows.map(r => parseFloat($(".len", r).value));
    } else {
      args.axes = rows.map(r => $(".axis", r).value);
      args.offsets = rows.map(r => $$(".off", r).map(e => parseFloat(e.value)));
    }
  }
  return args;
}

function runSim(sim) {
  if (!webCall) return;
  const args = collectArgs(sim);
  if (JSON.stringify(args).includes("null")) {        // NaN becomes null in JSON
    setStatus("Please enter valid numbers in every field.", "error");
    return;
  }
  try {
    const result = JSON.parse(webCall(sim, JSON.stringify(args)));
    setStatus("Ready", "ok");
    render($("#tab-" + sim), result);
    ran[sim] = true;
  } catch (err) {
    setStatus("Python error: " + err.message, "error");
    console.error(err);
  }
}

const timers = {};
function schedule(sim) {                              // wait 150 ms so dragging a slider doesn't flood Python
  clearTimeout(timers[sim]);
  timers[sim] = setTimeout(() => runSim(sim), 150);
}

// ---------------------------------------------------------------- results -> page
function render(panel, result) {
  const img = $(".plot", panel);
  if (img && result.png) img.src = "data:image/png;base64," + result.png;
  const box = $(".results", panel);
  box.replaceChildren();
  if (result.lines) {
    const ul = el("ul");
    result.lines.forEach(line => ul.appendChild(el("li", "", line)));
    box.appendChild(ul);
  }
  if (result.tests) renderTests(box, result.tests);
  if (result.matrices) {
    const wrap = el("div", "matrices");
    result.matrices.forEach(m => {
      const item = el("div");
      item.appendChild(el("h4", "", m.name));
      const table = el("table", "matrix");
      m.data.forEach(row => {
        const tr = el("tr");
        row.forEach(v => tr.appendChild(el("td", "", v.toFixed(4))));
        table.appendChild(tr);
      });
      item.appendChild(table);
      wrap.appendChild(item);
    });
    box.appendChild(wrap);
  }
}

function errText(r) { return r.error === null ? "" : r.error.toExponential(1); }

function renderTests(box, tests) {
  // --- the six core tests: one row each, 2D and 3D side by side
  const core = tests.filter(t => t.group === "core");
  const titles = [...new Set(core.map(t => t.title))];
  box.appendChild(el("h4", "", "Core tests: measured error vs tolerance"));
  const table = el("table", "tests");
  const head = el("tr");
  ["Test", "2D error", "3D error", "Tolerance"].forEach(h => head.appendChild(el("th", "", h)));
  table.appendChild(head);
  titles.forEach(title => {
    const tr = el("tr");
    tr.appendChild(el("td", "", title));
    let tol = "";
    [2, 3].forEach(d => {
      const r = core.find(t => t.title === title && t.dim === d);
      const td = el("td", r ? (r.passed ? "pass" : "fail") : "", r ? errText(r) + (r.passed ? "  ✓" : "  ✗") : "-");
      if (r && !r.passed) td.title = r.detail;
      if (r) tol = r.tol === null ? "" : "≤ " + r.tol.toExponential(0);
      tr.appendChild(td);
    });
    tr.appendChild(el("td", "", tol));
    table.appendChild(tr);
  });
  const scroll = el("div", "scroll"); scroll.appendChild(table); box.appendChild(scroll);

  // --- everything else
  box.appendChild(el("h4", "", "Additional checks"));
  tests.filter(t => t.group !== "core").forEach(t => {
    const row = el("div", "test " + (t.passed ? "pass" : "fail"), `[${t.dim}D] ${t.title}`);
    if (t.error !== null) row.appendChild(el("small", "", `   error ${errText(t)} (tol ${t.tol.toExponential(0)})`));
    if (!t.passed) row.appendChild(el("small", "", "   " + t.detail));
    box.appendChild(row);
  });
}

// ---------------------------------------------------------------- tabs and 2D/3D switch
function activeSim() { return state.tab === "tests" ? "tests" : state.tab + state.dim + "d"; }

function showActive() {
  const sim = activeSim();
  $$(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + sim));
  $$(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.tab === state.tab));
  $$(".dim-btn").forEach(b => b.classList.toggle("active", parseInt(b.dataset.dim, 10) === state.dim));
  $("#dim-switch").classList.toggle("off", state.tab === "tests");
  if (webCall && !ran[sim]) {
    if (sim === "tests") { setStatus("Running tests…"); setTimeout(() => runSim("tests"), 30); }
    else runSim(sim);
  }
}

$$(".tab-btn").forEach(b => b.addEventListener("click", () => { state.tab = b.dataset.tab; showActive(); }));
$$(".dim-btn").forEach(b => b.addEventListener("click", () => { state.dim = parseInt(b.dataset.dim, 10); showActive(); }));

Object.entries(SIMS).forEach(([sim, cfg]) => $("#panels").appendChild(createPanel(sim, cfg)));
showActive();
boot();
