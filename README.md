# Robot Coordinate Transformation Simulator (2D)

A small robotics-mathematics engine plus an interactive web demo.

* **One Python file** (`robot_transforms.py`): transforms and kinematics use **numpy only**; matplotlib draws the plots.
* **A static web page** (`index.html`, `style.css`, `app.js`) that runs that same Python file in the browser
  (via [Pyodide](https://pyodide.org)), so you can host it on **GitHub Pages** with no server.
* **Convention everywhere:** column vectors, `p_A = T_AB @ p_B`.

| Tab | What you can do |
|---|---|
| 1. Frames & composition | Define `T_AB`, `T_BC`, a point in frame C; see it in B and A, the composed and inverse matrices, and what the *wrong* multiplication order gives |
| 2. Mobile robot + sensor | Robot pose + sensor mount + (distance, bearing) reading → obstacle in the world frame |
| 3. Robot arm | 1–4 links, joint-angle sliders, forward kinematics, a point on any link → base frame, Jacobian |
| 4. Validation | 17 numerical tests (inverse, associativity, drift, arm vs. trigonometry, …) |

![arm](images/example_arm.png)

## Run it

**Python only (no browser):**
```bash
pip install -r requirements.txt
python robot_transforms.py          # runs the 17 tests and saves 3 example PNGs
python -m pytest robot_transforms.py
```

**Web page locally** (browsers block `fetch` from `file://`, so use a tiny server):
```bash
python -m http.server 8000
# open http://localhost:8000
```
The first load downloads Python + numpy + matplotlib (~30 MB, 20–40 s); later loads are cached.

## Deploy on GitHub Pages
1. Create a GitHub repository and push **the contents of this folder** (all files at the repository root).
2. Repository → **Settings → Pages** → *Build and deployment* → Source: **Deploy from a branch**,
   Branch: `main`, folder `/ (root)` → **Save**.
3. After a minute your site is live at `https://<your-username>.github.io/<repo-name>/`.

Full explanation of the maths, the code and every tab: see **[DOCUMENTATION.md](DOCUMENTATION.md)**.

## Files
```
index.html            page structure (4 tabs)
style.css             styling (light + dark mode)
app.js                reads inputs, calls Python, shows plot / matrices / text
robot_transforms.py   the whole engine (transforms, kinematics, plots, simulations, tests)
DOCUMENTATION.md      detailed documentation
images/               example plots used in the docs
requirements.txt      numpy, matplotlib, pytest (only needed to run Python locally)
.nojekyll             tells GitHub Pages to serve files as they are
```
