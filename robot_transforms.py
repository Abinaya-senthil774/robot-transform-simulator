"""
robot_transforms.py  --  2D robot coordinate transformation engine
====================================================================

Everything lives in this single file, in five sections:

    1. TRANSFORMS      rotation, translation, inverse, compose, apply   (numpy only)
    2. KINEMATICS      planar robot arm: frames, positions, Jacobian    (numpy only)
    3. PLOTTING        matplotlib drawing helpers
    4. SIMULATIONS     the three scenarios used by the web page
    5. VALIDATION      self-tests (run with:  python robot_transforms.py)

CONVENTION (used everywhere): column vectors, homogeneous coordinates

        p_A = T_AB @ p_B

    T_AB converts coordinates written in frame B into coordinates written in
    frame A. It is also the pose of frame B as seen from frame A.
    Chains cancel the inner letters:   T_AC = T_AB @ T_BC

Angles inside the functions are in RADIANS. The sim_* functions (section 4)
take DEGREES because they are meant for human input.
"""

import base64
import io
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")            # draw to memory (works in browser and on servers)
import matplotlib.pyplot as plt


# =============================================================================
# 1. TRANSFORMS  (numpy only)
# =============================================================================

def rotation(theta):
    """2x2 rotation matrix: rotates counter-clockwise by theta radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]])


def transform(theta=0.0, x=0.0, y=0.0):
    """3x3 homogeneous matrix  [[R, t], [0 0 1]]:  rotate by theta, then move by (x, y)."""
    T = np.eye(3)
    T[:2, :2] = rotation(theta)
    T[:2, 2] = [x, y]
    return T


def inverse(T):
    """Inverse of a rigid transform:  [[R^T, -R^T t], [0, 1]].
    Works for any size (3x3 for 2D, 4x4 for 3D) - no np.linalg.inv needed."""
    n = T.shape[0] - 1
    R, t = T[:n, :n], T[:n, n]
    T_inv = np.eye(n + 1)
    T_inv[:n, :n] = R.T
    T_inv[:n, n] = -R.T @ t
    return T_inv


def compose(*transforms):
    """Multiply transforms left to right:  compose(T_AB, T_BC) = T_AB @ T_BC = T_AC."""
    result = np.eye(transforms[0].shape[0])
    for T in transforms:
        result = result @ T
    return result


def apply(T, points):
    """Transform one point of shape (2,) or many points stored as columns (2, N).
    A row of ones is added (homogeneous coordinates), the matrix is multiplied
    in, and the extra row is dropped again."""
    P = np.asarray(points, dtype=float)
    single = (P.ndim == 1)
    if single:
        P = P.reshape(-1, 1)
    n = T.shape[0] - 1
    if P.shape[0] != n:
        raise ValueError(f"points must have {n} rows, got shape {P.shape}")
    P_h = np.vstack([P, np.ones((1, P.shape[1]))])
    out = (T @ P_h)[:n]
    return out[:, 0] if single else out


def apply_vector(T, v):
    """Transform a direction (free vector): only rotation applies, translation is ignored."""
    n = T.shape[0] - 1
    return T[:n, :n] @ np.asarray(v, dtype=float)


def pose(T):
    """Read (x, y, theta) back out of a 3x3 transform."""
    return T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])


def is_valid_transform(T, tol=1e-9):
    """True if T is a genuine rigid transform: R^T R = I, det R = +1, bottom row = [0..0 1]."""
    n = T.shape[0] - 1
    R = T[:n, :n]
    return bool(np.allclose(R.T @ R, np.eye(n), atol=tol)
                and abs(np.linalg.det(R) - 1.0) < tol
                and np.allclose(T[n], np.r_[np.zeros(n), 1.0], atol=tol))


# =============================================================================
# 2. KINEMATICS  (numpy only)
# =============================================================================
# Planar arm with revolute joints. Frame 0 is the base. Frame i sits at the TIP
# of link i. Going from frame i-1 to frame i:   rotate by q_i, then slide L_i
# along the new x-axis:
#
#       T_{i-1,i} = transform(q_i) @ transform(0, L_i, 0)
#
# Joint i is therefore located at the origin of frame i-1, and frame n is the
# end-effector ("tool") frame.

def arm_frames(link_lengths, joint_angles):
    """Return [T_00, T_01, T_02, ..., T_0n]: pose of every frame in the base frame."""
    if len(link_lengths) != len(joint_angles):
        raise ValueError("need one joint angle per link")
    frames = [np.eye(3)]
    for L, q in zip(link_lengths, joint_angles):
        step = compose(transform(q), transform(0.0, L, 0.0))
        frames.append(frames[-1] @ step)
    return frames


def arm_positions(frames):
    """(2, n+1) array of frame origins: base, joint 2, ..., end-effector tip."""
    return np.array([T[:2, 2] for T in frames]).T


def point_in_frame(frames, i, j, p_j):
    """A point written in frame j, rewritten in frame i:  p_i = T_0i^-1 @ T_0j @ p_j."""
    return apply(compose(inverse(frames[i]), frames[j]), p_j)


def arm_jacobian(frames):
    """2 x n Jacobian: column k = how the tip moves per radian of joint k+1.
    Rotating about joint position c moves the tip by  dq * (-(tip-c)_y, (tip-c)_x)."""
    tip = frames[-1][:2, 2]
    n = len(frames) - 1
    J = np.zeros((2, n))
    for k in range(n):
        d = tip - frames[k][:2, 2]          # joint k+1 sits at the origin of frame k
        J[:, k] = [-d[1], d[0]]
    return J


def arm_tip_closed_form(link_lengths, joint_angles):
    """Independent trigonometric formula for the tip (used to double-check the matrices)."""
    L, total = np.asarray(link_lengths, float), np.cumsum(joint_angles)
    return np.array([np.sum(L * np.cos(total)), np.sum(L * np.sin(total))])


# =============================================================================
# 3. PLOTTING
# =============================================================================

def draw_frame(ax, T, name="", scale=0.5):
    """Draw a frame: red arrow = x-axis, green arrow = y-axis (the columns of R)."""
    o = T[:2, 2]
    for col, color in ((0, "red"), (1, "green")):
        ax.annotate("", xy=o + scale * T[:2, col], xytext=o,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2), zorder=3)
    if name:
        spot = o - 0.25 * scale * (T[:2, 0] + T[:2, 1])
        ax.text(spot[0], spot[1], name, fontsize=11, fontweight="bold",
                ha="center", va="center", zorder=4)


def _new_axes(title):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    return fig, ax


def _span(points):
    P = np.column_stack(points)
    return max(float(np.ptp(P, axis=1).max()), 1.0)


def _set_view(ax, center, half):
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)


def _fit_view(ax, points, scale):
    P = np.column_stack(points)
    center = (P.min(axis=1) + P.max(axis=1)) / 2
    _set_view(ax, center, max(np.ptp(P, axis=1).max() / 2 + 2 * scale, 1.0))


def _label(ax, p, text, dx=0.0):
    ax.text(p[0], p[1], "  " + text, fontsize=9, va="bottom")


def fig_to_base64(fig, dpi=100):
    """Render a matplotlib figure to a base64 PNG string (for the web page)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# =============================================================================
# 4. SIMULATIONS  (inputs in degrees; each returns fig + matrices + text lines)
# =============================================================================

def _fmt(v):
    return "(" + ", ".join(f"{x:.4f}" for x in np.atleast_1d(v)) + ")"


def _mat(name, M):
    return {"name": name, "data": (np.round(M, 4) + 0.0).tolist()}   # +0.0 turns -0.0 into 0.0


def sim_frames(theta1=30, x1=2, y1=1, theta2=45, x2=1.5, y2=0, px=1, py=0.5):
    """Chain of three frames A <- B <- C. A point measured in C is expressed in B and A."""
    T_AB = transform(np.radians(theta1), x1, y1)
    T_BC = transform(np.radians(theta2), x2, y2)
    T_AC = compose(T_AB, T_BC)
    T_CA = inverse(T_AC)

    p_C = np.array([px, py], dtype=float)
    p_B = apply(T_BC, p_C)
    p_A = apply(T_AC, p_C)
    back = apply(T_CA, p_A)
    p_wrong = apply(compose(T_BC, T_AB), p_C)         # multiplied in the wrong order

    origins = [np.zeros(2), T_AB[:2, 2], T_AC[:2, 2]]
    pts = origins + [p_A, p_wrong]
    scale = 0.15 * _span(pts)

    fig, ax = _new_axes("Frames A, B, C  and the point  p")
    ax.plot(*np.column_stack(origins), "--", color="0.6", zorder=1)
    draw_frame(ax, np.eye(3), "A", scale)
    draw_frame(ax, T_AB, "B", scale)
    draw_frame(ax, T_AC, "C", scale)
    ax.plot(*p_A, "k*", ms=15, zorder=5);                      _label(ax, p_A, "p (correct)")
    ax.plot(*p_wrong, "o", mfc="none", mec="gray", ms=9);      _label(ax, p_wrong, "wrong order")
    _fit_view(ax, pts, scale)

    return {
        "fig": fig,
        "matrices": [_mat("T_AB", T_AB), _mat("T_BC", T_BC),
                     _mat("T_AC = T_AB @ T_BC", T_AC), _mat("T_CA = inverse(T_AC)", T_CA)],
        "lines": [f"p_C = {_fmt(p_C)}   (what you typed)",
                  f"p_B = T_BC @ p_C = {_fmt(p_B)}",
                  f"p_A = T_AB @ p_B = {_fmt(p_A)}",
                  f"One-step check, T_AC @ p_C = {_fmt(p_A)}",
                  f"Round trip T_CA @ p_A = {_fmt(back)}   (error {np.linalg.norm(back - p_C):.2e})",
                  f"T_AC is a valid rigid transform: {is_valid_transform(T_AC)}",
                  f"Wrong order T_BC @ T_AB would give {_fmt(p_wrong)} - not the same point."],
    }


def sim_mobile(rx=2, ry=1, rtheta=30, sx=0.4, sy=0, stheta=10, distance=1.6, bearing=20):
    """Mobile robot with a sensor. The sensor reports distance + bearing to an obstacle."""
    T_WR = transform(np.radians(rtheta), rx, ry)       # robot in world
    T_RS = transform(np.radians(stheta), sx, sy)       # sensor on robot
    T_WS = compose(T_WR, T_RS)                         # sensor in world

    phi = np.radians(bearing)
    p_S = distance * np.array([np.cos(phi), np.sin(phi)])   # polar reading -> sensor x,y
    p_R = apply(T_RS, p_S)
    p_W = apply(T_WS, p_S)
    back = apply(inverse(T_WS), p_W)

    pts = [np.zeros(2), T_WR[:2, 2], T_WS[:2, 2], p_W]
    scale = 0.15 * _span(pts)

    fig, ax = _new_axes("Mobile robot: world W, robot R, sensor S")
    body = apply(T_WR, scale * np.array([[1.6, -1.0, -1.0, 1.6], [0.0, 0.9, -0.9, 0.0]]))
    ax.fill(body[0], body[1], color="0.85", ec="0.4", zorder=1)
    draw_frame(ax, np.eye(3), "W", scale)
    draw_frame(ax, T_WR, "R", scale)
    draw_frame(ax, T_WS, "S", scale)
    ax.plot(*np.column_stack([T_WS[:2, 2], p_W]), "--", color="k", lw=1)
    ax.plot(*p_W, "k*", ms=15, zorder=5);  _label(ax, p_W, "obstacle")
    _fit_view(ax, pts, scale)

    return {
        "fig": fig,
        "matrices": [_mat("T_WR (robot in world)", T_WR), _mat("T_RS (sensor on robot)", T_RS),
                     _mat("T_WS = T_WR @ T_RS", T_WS)],
        "lines": [f"Sensor reading: distance {distance} at bearing {bearing} deg",
                  f"p_S (sensor frame)  = {_fmt(p_S)}",
                  f"p_R (robot frame)   = T_RS @ p_S = {_fmt(p_R)}",
                  f"p_W (world frame)   = T_WS @ p_S = {_fmt(p_W)}",
                  f"Round trip back to sensor: {_fmt(back)}   (error {np.linalg.norm(back - p_S):.2e})"],
    }


def sim_arm(lengths=(1.0, 0.8, 0.5), angles=(40, 30, -50), frame_k=3, px=0.2, py=0.1):
    """Planar arm: forward kinematics, a point measured on link k, and the Jacobian."""
    L = [float(v) for v in lengths]
    q = np.radians([float(v) for v in angles])
    n = len(L)
    k = int(min(max(frame_k, 0), n))

    frames = arm_frames(L, q)
    T_tip = frames[-1]
    pos = arm_positions(frames)
    p_k = np.array([px, py], dtype=float)
    p_base = apply(frames[k], p_k)
    back = point_in_frame(frames, k, 0, p_base)
    J = arm_jacobian(frames)
    closed = arm_tip_closed_form(L, q)
    x, y, th = pose(T_tip)

    reach = sum(L)
    scale = 0.16 * reach
    fig, ax = _new_axes(f"{n}-link planar arm")
    ax.add_patch(plt.Circle((0, 0), reach, fill=False, ls=":", color="0.6"))
    ax.plot(pos[0], pos[1], "-", color="0.35", lw=5, solid_capstyle="round", zorder=2)
    ax.plot(pos[0], pos[1], "o", color="white", mec="0.2", ms=8, zorder=3)
    for i, T in enumerate(frames):
        draw_frame(ax, T, str(i) if i < n else f"{i} (tool)", scale)
    ax.plot(*p_base, "b*", ms=15, zorder=6);  _label(ax, p_base, f"p (on frame {k})")
    _set_view(ax, (0, 0), reach * 1.1 + scale)          # fixed view: no jumping while sliders move

    return {
        "fig": fig,
        "matrices": [_mat("T_0,tool (end effector)", T_tip), _mat(f"T_0{k}", frames[k]),
                     _mat("Jacobian J (2 x n)", J)],
        "lines": [f"End effector position (x, y) = {_fmt([x, y])}, heading {np.degrees(th):.2f} deg",
                  f"Closed-form trig check: {_fmt(closed)}   (difference {np.linalg.norm(closed - [x, y]):.2e})",
                  f"Point measured in frame {k} = {_fmt(p_k)}  ->  in base frame = {_fmt(p_base)}",
                  f"Round trip base -> frame {k}: {_fmt(back)}   (error {np.linalg.norm(back - p_k):.2e})",
                  f"Reach (all links stretched out) = {reach:.3f}",
                  "Jacobian: tip velocity = J @ joint velocities"],
    }


def sim_tests():
    results = run_tests()
    passed = sum(r["passed"] for r in results)
    return {"tests": results, "lines": [f"{passed} of {len(results)} tests passed"]}


def to_json(result):
    """Turn a simulation result into JSON (figure -> base64 PNG) for the web page."""
    out = {k: v for k, v in result.items() if k != "fig"}
    if "fig" in result:
        out["png"] = fig_to_base64(result["fig"])
    return json.dumps(out)


def web_call(name, args_json):
    """Single entry point used by app.js."""
    sims = {"frames": sim_frames, "mobile": sim_mobile, "arm": sim_arm, "tests": sim_tests}
    return to_json(sims[name](**json.loads(args_json)))


# =============================================================================
# 5. VALIDATION  (every function named test_* is a test; pytest also finds them)
# =============================================================================

_rng = np.random.default_rng(0)


def _random_T():
    return transform(_rng.uniform(-np.pi, np.pi), *_rng.uniform(-5, 5, 2))


def test_rotation_90_degrees():
    assert np.allclose(apply(transform(np.pi / 2), [1, 0]), [0, 1], atol=1e-12)


def test_translation_moves_points_but_not_vectors():
    T = transform(0, 3, 4)
    assert np.allclose(apply(T, [1, 1]), [4, 5])
    assert np.allclose(apply_vector(T, [1, 1]), [1, 1])


def test_order_of_multiplication_matters():
    A, B = transform(0.5), transform(0, 1, 0)
    assert not np.allclose(A @ B, B @ A)


def test_inverse_matches_numpy_inverse():
    for _ in range(100):
        T = _random_T()
        assert np.allclose(inverse(T), np.linalg.inv(T), atol=1e-10)
        assert np.allclose(T @ inverse(T), np.eye(3), atol=1e-10)


def test_round_trip_of_many_points():
    T, P = _random_T(), _rng.normal(size=(2, 50))
    assert np.allclose(apply(inverse(T), apply(T, P)), P, atol=1e-10)


def test_composition_is_associative():
    A, B, C = _random_T(), _random_T(), _random_T()
    assert np.allclose(compose(compose(A, B), C), compose(A, compose(B, C)), atol=1e-10)


def test_composition_equals_step_by_step():
    A, B, p = _random_T(), _random_T(), _rng.normal(size=2)
    assert np.allclose(apply(compose(A, B), p), apply(A, apply(B, p)))


def test_distances_are_preserved():
    T, P = _random_T(), _rng.normal(size=(2, 2))
    Q = apply(T, P)
    assert np.isclose(np.linalg.norm(P[:, 0] - P[:, 1]), np.linalg.norm(Q[:, 0] - Q[:, 1]))


def test_still_valid_after_20000_compositions():
    step, T = transform(0.1, 0.01, 0.0), np.eye(3)
    for _ in range(20000):
        T = T @ step
    assert is_valid_transform(T, tol=1e-8)


def test_invalid_matrix_is_detected():
    assert not is_valid_transform(np.array([[2.0, 0, 0], [0, 1, 0], [0, 0, 1]]))   # stretches
    assert not is_valid_transform(np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, 1]]))  # mirror flip


def test_inverse_and_apply_work_in_3d_too():
    c, s = np.cos(0.7), np.sin(0.7)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]      # rotation about z
    T[:3, 3] = [1, 2, 3]
    p = np.array([0.5, -1.0, 2.0])
    assert np.allclose(apply(inverse(T), apply(T, p)), p)
    assert is_valid_transform(T)


def test_arm_matches_closed_form_trig():
    L, q = [1.0, 0.8, 0.5], np.radians([40, 30, -50])
    tip = arm_frames(L, q)[-1]
    assert np.allclose(tip[:2, 2], arm_tip_closed_form(L, q))
    assert np.isclose(pose(tip)[2], np.sum(q))


def test_arm_hand_computed_example():
    # two links of length 1, q1 = 90 deg (up), q2 = -90 deg (back to the right) -> tip at (1, 1)
    tip = arm_frames([1, 1], np.radians([90, -90]))[-1]
    assert np.allclose(tip[:2, 2], [1, 1], atol=1e-12)


def test_point_between_arm_frames_round_trip():
    frames = arm_frames([1, 1, 1], [0.3, -0.7, 1.1])
    p = np.array([0.4, -0.2])
    p0 = apply(frames[3], p)
    assert np.allclose(point_in_frame(frames, 3, 0, p0), p)
    assert np.allclose(point_in_frame(frames, 1, 3, p), apply(inverse(frames[1]), p0))


def test_jacobian_matches_small_motion():
    L, q, dq = [1.0, 0.7, 0.4], np.array([0.4, 0.9, -0.3]), np.array([1e-6, -2e-6, 1.5e-6])
    moved = arm_frames(L, q + dq)[-1][:2, 2] - arm_frames(L, q)[-1][:2, 2]
    assert np.allclose(arm_jacobian(arm_frames(L, q)) @ dq, moved, atol=1e-10)


def test_mobile_robot_sensor_example():
    T_WR = transform(np.pi / 2, 1, 2)        # robot at (1,2) facing +y
    T_RS = transform(0, 0.5, 0)              # sensor 0.5 ahead of robot centre
    assert np.allclose(apply(compose(T_WR, T_RS), [1, 0]), [1, 3.5])   # 1.5 ahead of robot -> (1, 3.5)


def test_bad_point_shape_is_rejected():
    try:
        apply(np.eye(3), np.zeros((3, 4)))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def run_tests():
    """Run every test_* function and return [{name, passed, detail}, ...]."""
    results = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                results.append({"name": name, "passed": True, "detail": "ok"})
            except Exception as e:           # AssertionError or anything unexpected
                results.append({"name": name, "passed": False, "detail": f"{type(e).__name__}: {e}"})
    return results


if __name__ == "__main__":
    results = run_tests()
    for r in results:
        print(("PASS " if r["passed"] else "FAIL ") + r["name"] + ("" if r["passed"] else "  -> " + r["detail"]))
    print(f"\n{sum(r['passed'] for r in results)} / {len(results)} tests passed")
    for name, sim in (("frames", sim_frames), ("mobile", sim_mobile), ("arm", sim_arm)):
        sim()["fig"].savefig(f"example_{name}.png", dpi=100, bbox_inches="tight")
        print(f"saved example_{name}.png")
