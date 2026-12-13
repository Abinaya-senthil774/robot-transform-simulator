// app.js - connects the HTML inputs to robot_transforms.py running in the browser (Pyodide).
// Flow: read inputs -> send JSON to Python -> Python returns matrices/text/plot -> show them.

let webCall = null;                       // Python function robot_transforms.web_call
const $  = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function setStatus(msg, kind = "") {
  const el = $("#status");
  el.textContent = msg;
  el.className = "status " + kind;
}

// ---------- start Python ----------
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
    runSim("frames"); runSim("mobile"); runSim("arm");
  } catch (err) {
    setStatus("Could not start Python: " + err.message +
      " (If you opened index.html as a file, serve it instead: python -m http.server)", "error");
    console.error(err);
  }
}

// ---------- collect inputs ----------
function collectArgs(sim) {
  if (sim === "arm") {
    return {
      lengths: $$(".len").map(e => parseFloat(e.value)),
      angles:  $$(".ang").map(e => parseFloat(e.value)),
      frame_k: parseInt($("#arm-k").value, 10),
      px: parseFloat($("#arm-px").value),
      py: parseFloat($("#arm-py").value),
    };
  }
  if (sim === "tests") return {};
  const args = {};
  $$("#tab-" + sim + " input[name]").forEach(e => { args[e.name] = parseFloat(e.value); });
  return args;
}

function hasBadNumber(args) {
  return Object.values(args).flat().some(v => Number.isNaN(v));
}

// ---------- run a simulation ----------
function runSim(sim) {
  if (!webCall) return;
  const args = collectArgs(sim);
  if (hasBadNumber(args)) { setStatus("Please enter valid numbers in every field.", "error"); return; }
  try {
    const result = JSON.parse(webCall(sim, JSON.stringify(args)));
    setStatus("Ready", "ok");
    render($("#tab-" + sim), result);
  } catch (err) {
    setStatus("Python error: " + err.message, "error");
    console.error(err);
  }
}

// ---------- show results ----------
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function render(panel, result) {
  const img = $(".plot", panel);
  if (img && result.png) img.src = "data:image/png;base64," + result.png;

  const box = $(".results", panel);
  box.replaceChildren();

  if (result.tests) {
    result.tests.forEach(t => {
      const row = el("div", "test " + (t.passed ? "pass" : "fail"), t.name);
      if (!t.passed) row.appendChild(el("small", "", "  " + t.detail));
      box.appendChild(row);
    });
  }
  if (result.lines) {
    const ul = el("ul");
    result.lines.forEach(line => ul.appendChild(el("li", "", line)));
    box.appendChild(ul);
  }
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

// ---------- re-run automatically when an input changes (debounced) ----------
const timers = {};
function schedule(sim) {
  clearTimeout(timers[sim]);
  timers[sim] = setTimeout(() => runSim(sim), 150);
}

// ---------- robot arm: dynamic link rows ----------
const armState = { lengths: [1.0, 0.8, 0.5, 0.4], angles: [40, 30, -50, 20] };

function buildArmRows() {
  const n = parseInt($("#arm-n").value, 10);
  const holder = $("#arm-rows");
  holder.replaceChildren();
  for (let i = 0; i < n; i++) {
    const row = el("div", "arm-row");
    row.innerHTML =
      `<span class="tag">Link ${i + 1}</span>
       <label>length <input type="number" step="any" min="0.1" class="len" value="${armState.lengths[i]}"></label>
       <label>angle q${i + 1} <output>${armState.angles[i]}°</output>
         <input type="range" min="-180" max="180" step="1" class="ang" value="${armState.angles[i]}"></label>`;
    holder.appendChild(row);
    const len = $(".len", row), ang = $(".ang", row), out = $("output", row);
    len.addEventListener("input", () => { armState.lengths[i] = parseFloat(len.value); schedule("arm"); });
    ang.addEventListener("input", () => {
      armState.angles[i] = parseFloat(ang.value);
      out.textContent = ang.value + "°";
      schedule("arm");
    });
  }
  // frame selector: frames 1..n (n = end effector)
  const sel = $("#arm-k");
  const previous = parseInt(sel.value, 10);
  sel.replaceChildren();
  for (let k = 1; k <= n; k++) {
    const o = el("option", "", k === n ? `${k} (tool)` : `${k}`);
    o.value = k;
    sel.appendChild(o);
  }
  sel.value = (previous >= 1 && previous <= n) ? previous : n;
}

// ---------- wire everything up ----------
$$(".tab-btn").forEach(btn => btn.addEventListener("click", () => {
  $$(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
  $$(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + btn.dataset.tab));
}));

["frames", "mobile"].forEach(sim =>
  $$("#tab-" + sim + " input").forEach(inp => inp.addEventListener("input", () => schedule(sim))));

$("#arm-n").addEventListener("change", () => { buildArmRows(); schedule("arm"); });
$("#arm-k").addEventListener("change", () => schedule("arm"));
$("#arm-px").addEventListener("input", () => schedule("arm"));
$("#arm-py").addEventListener("input", () => schedule("arm"));
$("#run-tests").addEventListener("click", () => runSim("tests"));

buildArmRows();
boot();
