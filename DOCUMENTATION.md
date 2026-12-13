# Documentation

1. [The problem](#1-the-problem)
2. [Mathematics: 2D and 3D](#2-mathematics-2d-and-3d)
3. [Robot-arm kinematics](#3-robot-arm-kinematics)
4. [The code, function by function](#4-the-code-function-by-function)
5. [The web page](#5-the-web-page)
6. [Validation](#6-validation)
7. [Deployment](#7-deployment)
8. [Troubleshooting](#8-troubleshooting)
9. [Ideas for extending](#9-ideas-for-extending)

---

## 1. The problem

A robot is made of parts, and every part has its own **coordinate frame** (an origin plus axes).
A mobile robot has a world frame **W**, a body frame **R** and a sensor frame **S**. An arm has a base frame and
one frame per link. The *same physical point* has different coordinates in each frame, so we need a reliable
way to convert between them. That is what a **coordinate transformation** does. This project builds a small engine
for it in 2D and 3D and proves numerically that it is correct.

## 2. Mathematics: 2D and 3D

### 2.1 Convention
Column vectors everywhere:

```
p_A = T_AB @ p_B          "B coordinates in, A coordinates out"
```
`T_AB` is also the pose of frame B as seen from A. Chains cancel the inner letters, `T_AC = T_AB @ T_BC`,
and the **rightmost matrix acts on the point first**.

### 2.2 Rotation matrices
**2D** (counter-clockwise by θ):
```
R(θ) = [ cosθ  -sinθ ]
       [ sinθ   cosθ ]
```
**3D** (right-hand rule, about each axis):
```
Rx(a) = [1 0 0; 0 cos a -sin a; 0 sin a cos a]
Ry(a) = [cos a 0 sin a; 0 1 0; -sin a 0 cos a]
Rz(a) = [cos a -sin a 0; sin a cos a 0; 0 0 1]
```
The columns of R are the new positions of the axes. Every proper rotation satisfies
`RᵀR = I` (orthonormal) and `det R = +1`, so **R⁻¹ = Rᵀ**. A matrix with `RᵀR = I` but `det R = −1` is a
*reflection* (a mirror), not a rotation; the validation rejects it.

### 2.3 Roll-pitch-yaw (3D orientation)
```
R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
```
Roll (about x) is applied to a point first, then pitch (about y), then yaw (about z), all about the *fixed* axes.
`rpy_from_matrix` recovers the angles. At pitch = ±90° (**gimbal lock**) roll and yaw describe the same rotation, so they
are not unique; the code sets roll = 0 and the rebuilt matrix is still identical (tested).

**3D rotations do not commute:** `Rx(90°) @ Ry(90°) ≠ Ry(90°) @ Rx(90°)`. Rotations about the *same* axis do commute.

### 2.4 Homogeneous coordinates
Converting from B to A is `p_A = R p_B + t`, where **t** is the position of B's origin in A. The `+ t` is not a
matrix product, so append a 1 to every point and use one matrix:

```
T = [ R  t ]      2D: 3x3 matrix, points (x, y, 1)
    [ 0  1 ]      3D: 4x4 matrix, points (x, y, z, 1)
```
`T p = [R p + t, 1]`. Rotation and translation are now a single matrix and chains are plain matrix products.

### 2.5 Inverse
From `p_A = R p_B + t` we get `p_B = Rᵀ(p_A − t)`, so
```
T⁻¹ = [ Rᵀ  −Rᵀ t ]
      [ 0     1   ]
```
`T_BA = inverse(T_AB)`. The same function serves 2D and 3D (it reads the size from the matrix).

### 2.6 Points vs. vectors
A *point* has a trailing 1 (translation applies). A *direction* (velocity, axis) has a trailing 0: use `apply_vector`,
which only rotates.

### 2.7 Numerical drift
Floating point carries ~16 digits. Multiplying thousands of matrices slowly makes R slightly non-orthonormal.
`orthogonality_error(R) = ‖RᵀR − I‖_F` measures it and `is_valid_transform` checks all three conditions
(`RᵀR = I`, `det R = 1`, bottom row `[0 … 0 1]`).

## 3. Robot-arm kinematics

Frame 0 is the base; frame *i* sits at the **tip of link i**. Going from frame *i−1* to frame *i*: rotate by joint
angle *qᵢ*, then slide along link *i*:

```
T_(i-1,i) = Rot(qᵢ) @ Trans(link_i)           T_0n = T_01 @ T_12 @ ... @ T_(n-1,n)
```
Joint *i* is located at the origin of frame *i−1*. The last frame is the end effector (tool).
A point measured on link *k* is expressed in the base by `p_0 = T_0k @ p_k`; between two links
`p_i = T_0i⁻¹ @ T_0j @ p_j`.

**2D planar arm.** Every joint rotates about z; link *i* is a length `Lᵢ` along x. Closed-form tip (used as an independent check):
`x = Σ Lᵢ cos(q₁+…+qᵢ)`, `y = Σ Lᵢ sin(q₁+…+qᵢ)`.

**3D spatial arm.** Joint *i* rotates about an axis `"x"`, `"y"` or `"z"` of frame *i−1*, and link *i* is an offset vector
`(lx, ly, lz)` in the rotated frame. The default arm is a vertical column (offset `(0,0,0.6)`) with a yaw joint (z) and two pitch
joints (y), like a simple robot arm on a turntable. Independent checks: an arm whose joints all rotate about y in the x–z plane has the closed form
`x = Σ Lᵢ cos(Σq)`, `z = −Σ Lᵢ sin(Σq)`; and `arm3d_tip_direct` recomputes any 3D tip with only 3×3 rotations and vectors, no homogeneous matrices.

**Jacobian** (tip velocity = J · joint velocities). Rotating joint *k* by a small `dq` about axis **a** through point **c** moves the tip by
`dq · (a × (tip − c))`. In 2D this is `dq · (−dy, dx)`. Stacking the columns gives J (2×n or 3×n). It is verified against a real small motion.

**Mobile robot with a sensor.** `T_WR` is the robot in the world, `T_RS` the sensor on the robot, so `T_WS = T_WR @ T_RS`. 2D sensors report
*distance + bearing*, 3D sensors *distance + bearing + tilt*, converted to sensor-frame coordinates first:
`p_S = d (cos b, sin b)` (2D) or `p_S = d (cos t cos b, cos t sin b, sin t)` (3D). Then `p_W = T_WS @ p_S`.

## 4. The code, function by function

Everything is in `robot_transforms.py`. Angles are **radians** inside functions and **degrees** in the `sim_*` functions.

### Section 1: transforms (numpy only)
| Function | Purpose |
|---|---|
| `rotation(θ)`, `transform(θ, x, y)`, `pose(T)` | 2D: 2×2 rotation, 3×3 transform, read (x, y, θ) back |
| `rotation_x/y/z(a)`, `rotation_axis("x"/"y"/"z", a)` | 3D axis rotations (3×3) |
| `rotation_3d(roll, pitch, yaw)` | `Rz @ Ry @ Rx` |
| `transform3d(roll, pitch, yaw, x, y, z)`, `translation3d(x, y, z)` | 4×4 transforms |
| `transform_axis(axis, angle, offset)` | one joint: `Rot(axis, angle) @ Trans(offset)` |
| `rpy_from_matrix(R)`, `pose3d(T)` | recover roll/pitch/yaw (handles gimbal lock) and (x, y, z, r, p, y) |
| `inverse(T)`, `compose(*Ts)`, `apply(T, pts)`, `apply_vector(T, v)` | **work for 3×3 and 4×4**; `apply` takes `(n,)` or columns `(n, N)` |
| `orthogonality_error(R)`, `is_valid_transform(T)` | validation helpers |

```python
from robot_transforms import *
import numpy as np
# 3D: rover at (2,1,0.3) yawed 30 deg, sensor 0.4 ahead and 0.3 up, obstacle seen 1.8 m away
T_WR = transform3d(0, 0, np.radians(30), 2, 1, 0.3)
T_RS = translation3d(0.4, 0, 0.3)
p_W  = apply(compose(T_WR, T_RS), [1.8, 0, 0])
```

### Section 2: kinematics (numpy only)
| Function | Purpose |
|---|---|
| `arm_frames(L, q)`, `arm_positions`, `arm_jacobian`, `arm_tip_closed_form` | 2D planar arm |
| `arm3d_frames(offsets, axes, q)`, `arm3d_positions`, `arm3d_jacobian(frames, axes)`, `arm3d_tip_direct` | 3D spatial arm |
| `point_in_frame(frames, i, j, p_j)` | point in frame *j* → frame *i* (2D and 3D) |

### Section 3: plotting
`draw_frame` (2D: red x, green y) and `draw_frame3d` (red x, green y, blue z) draw the columns of R as arrows.
`fig_to_base64` turns a figure into a PNG string for the web page.

### Section 4: simulations
`sim_frames_2d/3d`, `sim_mobile_2d/3d`, `sim_arm_2d/3d`, `sim_tests` take plain numbers (degrees) and return a dictionary
with a matplotlib figure, named matrices and text lines. `web_call(name, args_json)` is the single entry point `app.js` calls.

### Section 5: validation
Every function named `test_*` is a test. `run_tests()` runs them all and returns the measured errors;
`python robot_transforms.py` prints them and `python -m pytest robot_transforms.py` also works.

## 5. The web page

| File | Role |
|---|---|
| `index.html` | Header, status bar, 2D/3D switch, four tabs |
| `style.css` | Layout and colours (light and dark mode) |
| `app.js` | Builds the input panels, starts Pyodide, calls Python, draws results |

**Flow.** `boot()` downloads Pyodide, loads numpy and matplotlib, fetches `robot_transforms.py` and imports it. When you edit any input,
`schedule()` waits 150 ms, `collectArgs()` reads the fields into JSON, `webCall(name, json)` runs the matching `sim_*` function, and
`render()` shows the plot, matrices and text. The panels are generated from the `SIMS` table at the top of `app.js`; field names equal the Python argument names.

### Tab guide
1. **Frames & composition** (2D/3D). Enter `T_AB`, `T_BC` (2D: θ, x, y; 3D: roll, pitch, yaw, x, y, z) and a point in C. Output: the point in B and A, the composed
   `T_AC`, the inverse `T_CA`, round-trip error, `E_orth`, `det R`, and the **wrong multiplication order** shown as a grey circle.
2. **Mobile robot + sensor** (2D/3D). Robot pose, sensor mount and a sensor reading → obstacle in the world frame, with the ray from sensor to obstacle.
3. **Robot arm** (2D/3D). 1–4 joints; 2D: link lengths; 3D: per-joint rotation axis and link offset; angle sliders; a point measured on a chosen link converted to the base;
   tool pose, Jacobian and the independent kinematics check. In 3D the magenta dashed lines are the joint axes.
4. **Validation (2D + 3D).** Runs all tests and shows measured error vs tolerance.

In 3D, a static image cannot be dragged, so use the *azimuth* and *elevation* sliders to rotate the camera.

## 6. Validation

The six required checks run in **both 2D and 3D**. Each draws hundreds of random transforms (fixed seeds, so results are reproducible), measures the error and compares it with a tolerance.

1. **Identity.** `T I = T`, `I T = T`, `I p = p`. Error: largest Frobenius norm of `T I − T`, `I T − T` and `‖I p − p‖`.
2. **Rotation orthogonality.** `RᵀR = I`. Error `E_orth = ‖RᵀR − I‖_F`, checked for fresh transforms and for products of 10 transforms.
3. **Rotation determinant.** `det R = +1`; error `|det R − 1|`. Also verifies that a mirror matrix (`RᵀR = I` but `det = −1`) is **rejected** as a reflection.
4. **Composition consistency.** `T_AB (T_BC p_C) = T_AC p_C`. `T_AC` is built by matrix multiplication *and* independently as
   `R_AC = R_AB R_BC`, `t_AC = R_AB t_BC + t_AB`; all three results must agree.
5. **Inverse consistency.** `T T⁻¹ = I`, `T⁻¹ T = I` and `T⁻¹ T p = p`.
6. **Randomized round trip.** 500 random rotations + translations, each with 20 random points (coordinates up to ±100, translations up to ±50). Transform forward, then reverse; the recovered points must match the originals.

Measured results of the last run (**43 of 43 tests passed**):

| Test | 2D error | 3D error | Tolerance |
|---|---|---|---|
| 1 · Identity transformation | 0.0e+00 | 0.0e+00 | ≤ 1e-12 |
| 2 · Rotation orthogonality  ‖RᵀR − I‖_F | 1.0e-15 | 1.7e-15 | ≤ 1e-12 |
| 3 · Rotation determinant  det R = +1 | 8.9e-16 | 1.3e-15 | ≤ 1e-12 |
| 4 · Composition consistency  T_AB(T_BC p) = T_AC p | 5.7e-14 | 5.9e-14 | ≤ 1e-10 |
| 5 · Inverse consistency  T T⁻¹ = I,  T⁻¹T p = p | 2.0e-14 | 4.1e-14 | ≤ 1e-10 |
| 6 · Randomized round trip (500 × 20 points) | 4.3e-14 | 7.1e-14 | ≤ 1e-09 |

Errors near 1e-14 to 1e-16 are floating-point round-off, so the tolerances leave several orders of magnitude of headroom.

### Additional checks
| Dim | Check |
|---|---|
| 2D | Composition is associative (AB)C = A(BC) |
| 2D | inverse() equals np.linalg.inv |
| 2D | Rigid motion preserves distances |
| 2D | Points get translated, vectors do not |
| 2D | A @ B differs from B @ A |
| 2D | Still a valid transform after 20,000 compositions |
| 2D | Stretch / bad matrices are rejected |
| 3D | Composition is associative (AB)C = A(BC) |
| 3D | inverse() equals np.linalg.inv |
| 3D | Rigid motion preserves distances |
| 3D | Points get translated, vectors do not |
| 3D | A @ B differs from B @ A |
| 3D | Still a valid transform after 20,000 compositions |
| 3D | Stretch / bad matrices are rejected |
| 2D | Rotation by 90 deg sends (1,0) to (0,1) |
| 2D | Arm tip equals the closed-form trig formula |
| 2D | Hand-computed arm: 2 links, 90 and -90 deg -> tip (1, 1) |
| 2D | Point between two arm frames round-trips |
| 2D | Jacobian matches a small real motion |
| 2D | Mobile robot + sensor, hand-computed example |
| 2D | Wrongly shaped points are rejected |
| 3D | Axis rotations by 90 deg: Rx: y->z,  Ry: z->x,  Rz: x->y |
| 3D | 3D rotations about different axes do not commute |
| 3D | Roll-pitch-yaw round trip, incl. gimbal lock |
| 3D | 3D arm in the x-z plane equals the closed-form trig formula |
| 3D | 3D arm: homogeneous chain equals independent 3x3 calculation |
| 3D | Hand-computed 3D arm: tips (0,1,1) and (0,0,2) |
| 3D | Point between two 3D arm frames round-trips |
| 3D | 3D Jacobian matches a small real motion |
| 3D | 3D mobile robot + sensor, hand-computed example |
| 3D | Invalid axis names and wrongly shaped points are rejected |

## 7. Deployment

**Locally**
```bash
pip install -r requirements.txt
python robot_transforms.py                 # tests + example PNGs
python -m http.server 8000                 # then open http://localhost:8000
```
**GitHub Pages**
1. Push the contents of this folder to a GitHub repository (files at the root).
2. Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/ (root)` → Save.
3. After about a minute the site is live at `https://<user>.github.io/<repo>/`.

The first visit downloads Python, numpy and matplotlib (~30 MB, 20–40 s); later visits use the browser cache.

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| "Could not start Python… fetch" | You opened `index.html` directly. Run `python -m http.server` and use `http://localhost:8000` |
| Stuck on "Downloading Python…" | Needs internet access to `cdn.jsdelivr.net`; check network or ad-blocker |
| First load is slow | ~30 MB of Python libraries; cached afterwards |
| GitHub Pages shows 404 | Files must be at the repository root and Pages must be enabled |
| 3D plot lags while dragging a slider | matplotlib in WebAssembly is slower than native Python; drag slowly or reduce joints |
| "Please enter valid numbers" | A number field is empty |

## 9. Ideas for extending

* **Inverse kinematics:** iterate `q ← q + J⁺ (target − tip)` using the Jacobians already provided.
* **Denavit-Hartenberg parameters** as an alternative way to describe joints.
* **Quaternions** as a drift-free orientation representation, with a test against `rotation_3d`.
* **Orientation Jacobian** (angular velocity) to complete the 6×n geometric Jacobian for the 3D arm.
* **Prismatic joints** (sliding) alongside revolute joints.
