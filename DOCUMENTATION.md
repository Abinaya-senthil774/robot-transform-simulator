# Documentation

1. [The problem](#1-the-problem)
2. [Mathematics](#2-mathematics)
3. [The code, function by function](#3-the-code-function-by-function)
4. [The web page](#4-the-web-page)
5. [Validation](#5-validation)
6. [Extending to 3D](#6-extending-to-3d)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. The problem

A robot is made of parts, and every part has its own **coordinate frame** (an origin plus x and y axes).
A mobile robot has a world frame **W**, a body frame **R** and a sensor frame **S**. An arm has a base frame and
one frame per link. The *same physical point* has different coordinates in each frame, so we need a reliable
way to convert between them. That is what a **coordinate transformation** does.

## 2. Mathematics

### 2.1 Rotation
Rotating counter-clockwise by θ is multiplication by

```
R(θ) = [ cosθ  -sinθ ]
       [ sinθ   cosθ ]
```
The columns of R are the new positions of the x- and y-axes. R is *orthonormal* (`RᵀR = I`) and has
`det R = +1`, so **R⁻¹ = Rᵀ**.

### 2.2 Translation and the homogeneous trick
Converting a point from frame B to frame A is `p_A = R p_B + t`, where **t** is the position of B's origin in A.
The `+ t` is not a matrix product, so chains of such steps are awkward. Append a 1 to every point and use one
3×3 matrix:

```
T = [ R  t ] = [ cosθ  -sinθ  tx ]      p = [x, y, 1]ᵀ      T p = [R p + t, 1]ᵀ
    [ 0  1 ]   [ sinθ   cosθ  ty ]
               [  0      0     1 ]
```
Rotation and translation are now one matrix, and chains are plain matrix products.

### 2.3 Naming convention
```
p_A = T_AB @ p_B          read: "B coordinates in, A coordinates out"
```
`T_AB` is also the pose of frame B as seen from A. Chains cancel the inner letters:
`T_AC = T_AB @ T_BC`. The **rightmost matrix acts on the point first**.

### 2.4 Order matters
`A @ B ≠ B @ A` in general. Tab 1 shows this directly: the grey hollow circle is the point you would
get by multiplying in the wrong order.

### 2.5 Inverse
From `p_A = R p_B + t` we get `p_B = Rᵀ(p_A − t)`, so

```
T⁻¹ = [ Rᵀ  −Rᵀ t ]
      [ 0     1   ]
```
`T_BA = inverse(T_AB)`. This is faster and more exact than a general matrix inverse.

### 2.6 Points vs. vectors
A *point* has a trailing 1 (translation applies). A *direction* has a trailing 0 (translation ignored):
use `apply_vector` for directions such as velocities or axis directions.

### 2.7 Planar arm kinematics
Frame 0 is the base; frame *i* sits at the **tip of link i**. Moving from frame *i−1* to *i*: rotate by joint
angle *qᵢ*, then slide the link length *Lᵢ* along the rotated x-axis:

```
T_{i-1,i} = Rot(qᵢ) @ Trans(Lᵢ, 0)
T_0n      = T_01 @ T_12 @ … @ T_{n-1,n}        (forward kinematics)
```
Joint *i* is at the origin of frame *i−1*. The end effector pose is `T_0n`. A point measured on link *k*
(in frame *k*) is expressed in the base frame by `p_0 = T_0k @ p_k`; between two links,
`p_i = T_0i⁻¹ @ T_0j @ p_j`.

**Jacobian.** Rotating joint *k* by a small `dq` moves the tip by `dq · (−dy, dx)`, where `(dx, dy)` is the vector
from that joint to the tip. Stacking these gives the 2×n matrix **J** with `tip velocity = J · joint velocities`.

**Independent check.** The tip also has the closed form
`x = Σ Lᵢ cos(q₁+…+qᵢ)`, `y = Σ Lᵢ sin(q₁+…+qᵢ)`. Agreement between this and the matrix chain is a strong correctness test.

### 2.8 Numerical drift
Floating point carries ~16 digits. Multiplying thousands of matrices slowly makes R slightly non-orthonormal.
`is_valid_transform` detects this (`RᵀR = I`, `det R = 1`, bottom row `[0 0 1]`).

## 3. The code, function by function

All in `robot_transforms.py`. Angles are **radians** inside functions, **degrees** in the `sim_*` functions.

### Section 1: transforms (numpy only)
| Function | Purpose |
|---|---|
| `rotation(theta)` | 2×2 rotation matrix |
| `transform(theta, x, y)` | 3×3 homogeneous matrix: rotate by theta, then move by (x, y) |
| `inverse(T)` | `[[Rᵀ, −Rᵀt],[0,1]]`; works for any size, including 4×4 |
| `compose(*Ts)` | `T1 @ T2 @ …`, left to right |
| `apply(T, points)` | transform one point `(2,)` or many columns `(2,N)` |
| `apply_vector(T, v)` | rotate a direction only |
| `pose(T)` | read `(x, y, theta)` back from a matrix |
| `is_valid_transform(T)` | check it is a real rigid transform |

```python
from robot_transforms import *
import numpy as np
T_WR = transform(np.radians(30), 2, 1)         # robot at (2,1), heading 30°
T_RS = transform(0, 0.4, 0)                    # sensor 0.4 m ahead of robot centre
p_W  = apply(compose(T_WR, T_RS), [1.5, 0.5])  # obstacle seen by sensor -> world
```

### Section 2: kinematics (numpy only)
| Function | Purpose |
|---|---|
| `arm_frames(L, q)` | `[T_00, T_01, …, T_0n]` |
| `arm_positions(frames)` | `(2, n+1)` array of joint/tip positions |
| `point_in_frame(frames, i, j, p_j)` | point in frame j → frame i |
| `arm_jacobian(frames)` | 2×n Jacobian |
| `arm_tip_closed_form(L, q)` | trigonometric tip position (for checking) |

### Section 3: plotting
`draw_frame(ax, T, name, scale)` draws a frame as a red arrow (x-axis) and a green arrow (y-axis), which are
the columns of R. `fig_to_base64` turns a figure into a PNG string for the web page.

### Section 4: simulations
`sim_frames`, `sim_mobile`, `sim_arm`, `sim_tests` take plain numbers and return a dictionary with a matplotlib
figure, a list of named matrices and a list of text lines. `web_call(name, args_json)` is the single function
`app.js` calls: it runs a simulation and returns JSON containing the plot as a base64 PNG.

### Section 5: validation
Every function named `test_*` is a test. `run_tests()` runs them all; `python robot_transforms.py` prints
the result and `pytest robot_transforms.py` also works.

## 4. The web page

| File | Role |
|---|---|
| `index.html` | Structure: header, status bar, four tabs, input forms |
| `style.css` | Layout and colours (follows light/dark mode) |
| `app.js` | Starts Pyodide, reads the inputs, calls Python, draws the results |

**Flow:** `boot()` downloads Pyodide, loads numpy and matplotlib, fetches `robot_transforms.py`, writes it into
Pyodide's file system and imports it. When you edit an input, `schedule()` waits 150 ms (so typing/dragging
doesn't flood Python), `collectArgs()` reads the fields, `webCall(name, json)` runs the Python simulation, and
`render()` shows the plot, the matrices and the text lines.

### Tab guide
1. **Frames & composition.** Enter `T_AB`, `T_BC` and a point in C. Output: p in B and A, composed
   `T_AC`, inverse `T_CA`, round-trip error (should be ~1e-16), and the wrong-order point.
2. **Mobile robot + sensor.** Robot pose in the world, sensor mount on the robot, and a
   (distance, bearing) reading. The reading becomes `p_S = distance·(cos b, sin b)`, then `p_W = T_WR @ T_RS @ p_S`.
3. **Robot arm.** Choose 1–4 links; lengths are editable and angles are sliders. Shows tool pose,
   a point on a chosen link in base coordinates, the Jacobian, and the trigonometric cross-check.
4. **Validation.** Runs the test-suite and lists pass/fail.

## 5. Validation

| Test | Law checked |
|---|---|
| rotation 90° | (1,0) → (0,1) |
| translation | moves points, not directions |
| order | `A@B ≠ B@A` |
| inverse | equals `np.linalg.inv` for 100 random transforms; `T @ T⁻¹ = I` |
| round trip | `T⁻¹(T(p)) = p` for 50 points |
| associativity | `(AB)C = A(BC)` |
| composition | `(AB)p = A(Bp)` |
| distances | rigid motion preserves distances |
| drift | still valid after 20,000 compositions |
| invalid detection | stretch and mirror matrices are rejected |
| 3D sanity | `inverse`/`apply` work on 4×4 matrices |
| arm closed form | matrix chain = trigonometric formula |
| arm hand example | 2 links, 90° / −90° → tip at (1, 1) |
| frame ↔ frame | link-to-link point conversion round trip |
| Jacobian | `J·dq` equals the real small motion |
| mobile robot | hand-computed sensor→world example |
| input check | wrong-shaped points raise `ValueError` |

## 6. Extending to 3D

`inverse`, `compose`, `apply`, `apply_vector`, `is_valid_transform` already accept 4×4 matrices (one test proves it).
To finish 3D:

1. Add `rotation_x(a)`, `rotation_y(a)`, `rotation_z(a)` (3×3) and `transform3d(Rx, Ry, Rz, tx, ty, tz)` placing R in the top-left
   and t in the right column of a 4×4.
2. Generalise `arm_frames` to take a list of per-joint transforms (or DH parameters) instead of `rotation` + `L`.
3. Add 3D tests: rotations about different axes **do not commute**, `det R = +1`, closed-form checks for a 2-link arm.
4. Plot with `ax = fig.add_subplot(projection="3d")`, drawing the three columns of R as x/y/z arrows.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| "Could not start Python… fetch" | You opened `index.html` directly. Run `python -m http.server` and use `http://localhost:8000` |
| Stuck on "Downloading Python…" | Needs internet access to `cdn.jsdelivr.net`; check network/ad-blocker |
| First load is slow | Python + numpy + matplotlib are ~30 MB; later loads use the browser cache |
| GitHub Pages shows 404 | Files must be at the repository **root**, and Pages must be enabled under Settings → Pages |
| Arm plot lags while dragging | matplotlib rendering in WebAssembly is slower than native; reduce links or drag slowly |
