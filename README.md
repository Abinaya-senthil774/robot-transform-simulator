# Robot Coordinate Transformation Simulator (2D + 3D)

A small robotics-mathematics engine plus an interactive web demo.

Use the **2D / 3D switch** at the top of the page, then pick a tab:

| Tab | 2D | 3D |
|---|---|---|
| Frames & composition | `T_AB`, `T_BC`, point in C → B and A, inverse, wrong-order demo | same, with roll-pitch-yaw + (x, y, z) |
| Mobile robot + sensor | pose + sensor mount + (distance, bearing) → obstacle in world | 6-DOF pose + (distance, bearing, tilt) |
| Robot arm | 1–4 link planar arm, sliders, Jacobian | 1–4 joint spatial arm, per-joint axis + link offset, Jacobian, 3D camera |
| Validation | the six core tests run in **both 2D and 3D** (measured error vs tolerance) + 31 extra checks | |

| 2D arm | 3D arm |
|---|---|
| ![2D arm](images/example_arm2d.png) | ![3D arm](images/example_arm3d.png) |

## Run it

**Python only (no browser):**
```bash
pip install -r requirements.txt
python robot_transforms.py          # runs all 43 tests and saves 6 example PNGs
python -m pytest robot_transforms.py
```

**Web page locally** (browsers block `fetch` from `file://`, so use a tiny server):
```bash
python -m http.server 8000
# open http://localhost:8000
```

## Files
```
index.html            page structure (2D/3D switch + 4 tabs)
style.css             styling (light + dark mode)
app.js                builds the input panels, calls Python, shows plot / matrices / text
robot_transforms.py   the whole engine (transforms, kinematics, plots, simulations, tests)
DOCUMENTATION.md      detailed documentation
images/               example plots (2D and 3D)
requirements.txt      numpy, matplotlib, pytest (only needed to run Python locally)
.nojekyll             tells GitHub Pages to serve files as they are
```
