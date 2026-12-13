"""
robot_transforms.py  --  2D + 3D robot coordinate transformation engine
========================================================================

Everything lives in this single file, in five sections:

    1. TRANSFORMS      rotations, translations, inverse, compose, apply (numpy only, 2D + 3D)
    2. KINEMATICS      planar arm (2D) and spatial arm (3D)             (numpy only)
    3. PLOTTING        matplotlib drawing helpers (2D + 3D)
    4. SIMULATIONS     frames / mobile robot / arm, each in 2D and 3D (used by the web page)
    5. VALIDATION      numerical tests in 2D and 3D  (python robot_transforms.py)

CONVENTION (used everywhere): column vectors, homogeneous coordinates

        p_A = T_AB @ p_B

    T_AB converts coordinates written in frame B into coordinates written in
    frame A. It is also the pose of frame B as seen from frame A.
    Chains cancel the inner letters:   T_AC = T_AB @ T_BC

    2D transforms are 3x3 matrices, 3D transforms are 4x4 matrices:

        T = [ R  t ]        R: rotation (2x2 or 3x3),  t: translation column
            [ 0  1 ]

    3D orientation convention (roll-pitch-yaw):   R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

Angles inside the functions are in RADIANS. The sim_* functions (section 4)
take DEGREES because they are meant for human input.
"""

import base64
import io
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")            # draw to memory (works in the browser and on servers)
import matplotlib.pyplot as plt


# =============================================================================
# 1. TRANSFORMS  (numpy only)
# =============================================================================
# ---- 2D -----------------------------------------------------------------------

def rotation(theta):
    """2x2 rotation matrix: rotates counter-clockwise by theta radians."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s],
                     [s,  c]])


def transform(theta=0.0, x=0.0, y=0.0):
    """3x3 homogeneous matrix [[R, t], [0 0 1]]:  rotate by theta, then move by (x, y)."""
    T = np.eye(3)
    T[:2, :2] = rotation(theta)
    T[:2, 2] = [x, y]
    return T


def pose(T):
    """Read (x, y, theta) back out of a 3x3 transform."""
    return T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])


# ---- 3D -----------------------------------------------------------------------

def rotation_x(a):
    """3x3 rotation about the x-axis by a radians."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]])


def rotation_y(a):
    """3x3 rotation about the y-axis by a radians."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]])


def rotation_z(a):
    """3x3 rotation about the z-axis by a radians."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])


def rotation_axis(axis, angle):
    """Rotation about the coordinate axis named "x", "y" or "z"."""
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
    return {"x": rotation_x, "y": rotation_y, "z": rotation_z}[axis](angle)


def rotation_3d(roll=0.0, pitch=0.0, yaw=0.0):
    """Roll-pitch-yaw rotation:  R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    The rightmost rotation (roll about x) is applied to a point first."""
    return rotation_z(yaw) @ rotation_y(pitch) @ rotation_x(roll)


def transform3d(roll=0.0, pitch=0.0, yaw=0.0, x=0.0, y=0.0, z=0.0):
    """4x4 homogeneous matrix [[R, t], [0 0 0 1]]: rotate (roll, pitch, yaw), then move by (x, y, z)."""
    T = np.eye(4)
    T[:3, :3] = rotation_3d(roll, pitch, yaw)
    T[:3, 3] = [x, y, z]
    return T


def translation3d(x=0.0, y=0.0, z=0.0):
    """4x4 pure translation."""
    return transform3d(0, 0, 0, x, y, z)


def transform_axis(axis, angle, offset=(0.0, 0.0, 0.0)):
    """4x4 for one robot joint: rotate by `angle` about a coordinate axis, then slide by
    `offset` measured in the rotated frame:   Rot(axis, angle) @ Trans(offset)."""
    T = np.eye(4)
    T[:3, :3] = rotation_axis(axis, angle)
    T[:3, 3] = T[:3, :3] @ np.asarray(offset, dtype=float)
    return T


def rpy_from_matrix(R):
    """Recover (roll, pitch, yaw) from a 3x3 rotation matrix built as Rz @ Ry @ Rx.
    At pitch = +-90 deg (gimbal lock) roll and yaw are not unique; roll is set to 0."""
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:                                   # gimbal lock
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def pose3d(T):
    """Read (x, y, z, roll, pitch, yaw) back out of a 4x4 transform."""
    roll, pitch, yaw = rpy_from_matrix(T[:3, :3])
    return T[0, 3], T[1, 3], T[2, 3], roll, pitch, yaw


# ---- generic (work for 3x3 and 4x4 alike) --------------------------------------

def inverse(T):
    """Inverse of a rigid transform: [[R^T, -R^T t], [0, 1]]. No np.linalg.inv needed."""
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
    """Transform one point (n,) or many points stored as columns (n, N).
    A row of ones is appended (homogeneous coordinates), the matrix is multiplied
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


def orthogonality_error(R):
    """E_orth = || R^T R - I ||_F   (Frobenius norm). Zero for a perfect rotation."""
    return float(np.linalg.norm(R.T @ R - np.eye(R.shape[0]), "fro"))


def is_valid_transform(T, tol=1e-9):
    """True if T is a genuine rigid transform: R^T R = I, det R = +1, bottom row = [0..0 1]."""
    n = T.shape[0] - 1
    R = T[:n, :n]
    return bool(orthogonality_error(R) < tol
                and abs(np.linalg.det(R) - 1.0) < tol
                and np.allclose(T[n], np.r_[np.zeros(n), 1.0], atol=tol))


# =============================================================================
# 2. KINEMATICS  (numpy only)
# =============================================================================
# Frame 0 is the base. Frame i sits at the TIP of link i. Going from frame i-1
# to frame i: rotate by joint angle q_i, then slide along link i:
#
#       T_{i-1,i} = Rot(q_i) @ Trans(link_i)
#
# Joint i is therefore located at the origin of frame i-1, and the last frame is
# the end-effector ("tool") frame. Forward kinematics chains the steps:
#
#       T_0n = T_01 @ T_12 @ ... @ T_{n-1,n}
#
# 2D arm: every joint rotates about z, link i is a length L_i along x.
# 3D arm: joint i rotates about its own axis ("x", "y" or "z" of frame i-1),
#         link i is a 3D offset vector (lx, ly, lz) in the rotated frame.

def point_in_frame(frames, i, j, p_j):
    """A point written in frame j, rewritten in frame i:  p_i = T_0i^-1 @ T_0j @ p_j.
    Works for 2D and 3D chains."""
    return apply(compose(inverse(frames[i]), frames[j]), p_j)


# ---- 2D planar arm -------------------------------------------------------------

def arm_frames(link_lengths, joint_angles):
    """Return [T_00, T_01, ..., T_0n] (3x3 each): pose of every frame in the base frame."""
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
    """Independent trigonometric formula for the 2D tip (used to double-check the matrices)."""
    L, total = np.asarray(link_lengths, float), np.cumsum(joint_angles)
    return np.array([np.sum(L * np.cos(total)), np.sum(L * np.sin(total))])


# ---- 3D spatial arm ------------------------------------------------------------

_UNIT = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def arm3d_frames(offsets, axes, joint_angles):
    """Return [T_00, T_01, ..., T_0n] (4x4 each).
    offsets[i] = (lx, ly, lz) of link i, axes[i] in {"x","y","z"} = rotation axis of joint i."""
    if not (len(offsets) == len(axes) == len(joint_angles)):
        raise ValueError("need one offset, one axis and one angle per joint")
    frames = [np.eye(4)]
    for off, axis, q in zip(offsets, axes, joint_angles):
        frames.append(frames[-1] @ transform_axis(axis, q, off))
    return frames


def arm3d_positions(frames):
    """(3, n+1) array of frame origins."""
    return np.array([T[:3, 3] for T in frames]).T


def arm3d_jacobian(frames, axes):
    """3 x n position Jacobian. Joint k+1 rotates about axis a (written in the base frame)
    through point c = origin of frame k, so the tip moves by  dq * (a x (tip - c))."""
    tip = frames[-1][:3, 3]
    J = np.zeros((3, len(axes)))
    for k, axis in enumerate(axes):
        a = frames[k][:3, :3] @ _UNIT[axis]
        J[:, k] = np.cross(a, tip - frames[k][:3, 3])
    return J


def arm3d_tip_direct(offsets, axes, joint_angles):
    """Independent calculation of the 3D tip using only 3x3 rotations and vectors
    (no homogeneous matrices):  o_i = o_{i-1} + R_{i-1} Rot_i offset_i,  R_i = R_{i-1} Rot_i."""
    R, o = np.eye(3), np.zeros(3)
    for off, axis, q in zip(offsets, axes, joint_angles):
        Ri = rotation_axis(axis, q)
        o = o + R @ Ri @ np.asarray(off, dtype=float)
        R = R @ Ri
    return o


# =============================================================================
# 3. PLOTTING
# =============================================================================
# ---- 2D ------------------------------------------------------------------------

def draw_frame(ax, T, name="", scale=0.5):
    """Draw a 2D frame: red arrow = x-axis, green arrow = y-axis (the columns of R)."""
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


def _label(ax, p, text):
    ax.text(p[0], p[1], "  " + text, fontsize=9, va="bottom")


# ---- 3D ------------------------------------------------------------------------

def draw_frame3d(ax, T, name="", scale=0.5):
    """Draw a 3D frame: red = x-axis, green = y-axis, blue = z-axis (the columns of R)."""
    o = T[:3, 3]
    for col, color in ((0, "red"), (1, "green"), (2, "blue")):
        d = scale * T[:3, col]
        ax.quiver(o[0], o[1], o[2], d[0], d[1], d[2], color=color,
                  arrow_length_ratio=0.25, linewidth=2)
    if name:
        spot = o - 0.3 * scale * (T[:3, 0] + T[:3, 1] + T[:3, 2])
        ax.text(spot[0], spot[1], spot[2], name, fontsize=11, fontweight="bold")


def _new_axes3d(title, view_azim=-60, view_elev=25):
    fig = plt.figure(figsize=(6.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=view_elev, azim=view_azim)
    ax.set_box_aspect((1, 1, 1))
    return fig, ax


def _set_view3d(ax, center, half):
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)


def _fit_view3d(ax, points, scale):
    P = np.column_stack(points)
    center = (P.min(axis=1) + P.max(axis=1)) / 2
    _set_view3d(ax, center, max(np.ptp(P, axis=1).max() / 2 + 2 * scale, 1.0))


def _label3d(ax, p, text):
    ax.text(p[0], p[1], p[2], "  " + text, fontsize=9)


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


def _rad(*degrees):
    return [np.radians(d) for d in degrees]


# ---------------- frames & composition ------------------------------------------

def sim_frames_2d(theta1=30, x1=2, y1=1, theta2=45, x2=1.5, y2=0, px=1, py=0.5):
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
                  f"E_orth of R_AC = {orthogonality_error(T_AC[:2, :2]):.2e},  det R_AC = {np.linalg.det(T_AC[:2, :2]):.6f}",
                  f"T_AC is a valid rigid transform: {is_valid_transform(T_AC)}",
                  f"Wrong order T_BC @ T_AB would give {_fmt(p_wrong)} - not the same point."],
    }


def sim_frames_3d(roll1=20, pitch1=10, yaw1=30, x1=2, y1=1, z1=0.5,
                  roll2=0, pitch2=30, yaw2=45, x2=1.5, y2=0, z2=0.5,
                  px=1, py=0.5, pz=0.5, view_azim=-60, view_elev=25):
    """Chain of three 3D frames A <- B <- C. A point measured in C is expressed in B and A."""
    T_AB = transform3d(*_rad(roll1, pitch1, yaw1), x1, y1, z1)
    T_BC = transform3d(*_rad(roll2, pitch2, yaw2), x2, y2, z2)
    T_AC = compose(T_AB, T_BC)
    T_CA = inverse(T_AC)

    p_C = np.array([px, py, pz], dtype=float)
    p_B = apply(T_BC, p_C)
    p_A = apply(T_AC, p_C)
    back = apply(T_CA, p_A)
    p_wrong = apply(compose(T_BC, T_AB), p_C)

    origins = [np.zeros(3), T_AB[:3, 3], T_AC[:3, 3]]
    pts = origins + [p_A, p_wrong]
    scale = 0.15 * _span(pts)

    fig, ax = _new_axes3d("Frames A, B, C  and the point  p", view_azim, view_elev)
    o = np.column_stack(origins)
    ax.plot(o[0], o[1], o[2], "--", color="0.6")
    draw_frame3d(ax, np.eye(4), "A", scale)
    draw_frame3d(ax, T_AB, "B", scale)
    draw_frame3d(ax, T_AC, "C", scale)
    ax.scatter(*p_A, marker="*", s=220, color="k");              _label3d(ax, p_A, "p (correct)")
    ax.scatter(*p_wrong, marker="o", s=60, facecolors="none", edgecolors="gray")
    _label3d(ax, p_wrong, "wrong order")
    _fit_view3d(ax, pts, scale)

    R_AC = T_AC[:3, :3]
    return {
        "fig": fig,
        "matrices": [_mat("T_AB", T_AB), _mat("T_BC", T_BC),
                     _mat("T_AC = T_AB @ T_BC", T_AC), _mat("T_CA = inverse(T_AC)", T_CA)],
        "lines": [f"p_C = {_fmt(p_C)}   (what you typed)",
                  f"p_B = T_BC @ p_C = {_fmt(p_B)}",
                  f"p_A = T_AB @ p_B = {_fmt(p_A)}",
                  f"One-step check, T_AC @ p_C = {_fmt(p_A)}",
                  f"Round trip T_CA @ p_A = {_fmt(back)}   (error {np.linalg.norm(back - p_C):.2e})",
                  f"E_orth of R_AC = {orthogonality_error(R_AC):.2e},  det R_AC = {np.linalg.det(R_AC):.6f}",
                  f"T_AC is a valid rigid transform: {is_valid_transform(T_AC)}",
                  f"Wrong order T_BC @ T_AB would give {_fmt(p_wrong)} - not the same point."],
    }


# ---------------- mobile robot + sensor -----------------------------------------

def sim_mobile_2d(rx=2, ry=1, rtheta=30, sx=0.4, sy=0, stheta=10, distance=1.6, bearing=20):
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


def sim_mobile_3d(rx=2, ry=1, rz=0.3, rroll=5, rpitch=-10, ryaw=30,
                  sx=0.4, sy=0, sz=0.3, sroll=0, spitch=15, syaw=10,
                  distance=1.8, bearing=20, tilt=15, view_azim=-60, view_elev=25):
    """3D mobile robot (e.g. rover on a slope or drone) with a sensor that reports
    distance + bearing (left/right angle) + tilt (up/down angle) to an obstacle."""
    T_WR = transform3d(*_rad(rroll, rpitch, ryaw), rx, ry, rz)     # robot in world
    T_RS = transform3d(*_rad(sroll, spitch, syaw), sx, sy, sz)     # sensor on robot
    T_WS = compose(T_WR, T_RS)

    az, el = np.radians(bearing), np.radians(tilt)
    p_S = distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    p_R = apply(T_RS, p_S)
    p_W = apply(T_WS, p_S)
    back = apply(inverse(T_WS), p_W)

    pts = [np.zeros(3), T_WR[:3, 3], T_WS[:3, 3], p_W]
    scale = 0.15 * _span(pts)

    fig, ax = _new_axes3d("Mobile robot: world W, robot R, sensor S", view_azim, view_elev)
    corners = scale * np.array([[1.6, -1.0, -1.0, 1.6, 1.6], [0.0, 0.9, -0.9, 0.0, 0.0], [0, 0, 0, 0, 0]])
    body = apply(T_WR, corners)
    ax.plot(body[0], body[1], body[2], color="0.4")
    draw_frame3d(ax, np.eye(4), "W", scale)
    draw_frame3d(ax, T_WR, "R", scale)
    draw_frame3d(ax, T_WS, "S", scale)
    ray = np.column_stack([T_WS[:3, 3], p_W])
    ax.plot(ray[0], ray[1], ray[2], "--", color="k", lw=1)
    ax.scatter(*p_W, marker="*", s=220, color="k");  _label3d(ax, p_W, "obstacle")
    _fit_view3d(ax, pts, scale)

    return {
        "fig": fig,
        "matrices": [_mat("T_WR (robot in world)", T_WR), _mat("T_RS (sensor on robot)", T_RS),
                     _mat("T_WS = T_WR @ T_RS", T_WS)],
        "lines": [f"Sensor reading: distance {distance}, bearing {bearing} deg, tilt {tilt} deg",
                  f"p_S (sensor frame)  = {_fmt(p_S)}",
                  f"p_R (robot frame)   = T_RS @ p_S = {_fmt(p_R)}",
                  f"p_W (world frame)   = T_WS @ p_S = {_fmt(p_W)}",
                  f"Round trip back to sensor: {_fmt(back)}   (error {np.linalg.norm(back - p_S):.2e})"],
    }


# ---------------- robot arm -----------------------------------------------------

def sim_arm_2d(lengths=(1.0, 0.8, 0.5), angles=(40, 30, -50), frame_k=3, px=0.2, py=0.1):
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


def sim_arm_3d(offsets=((0, 0, 0.6), (0.8, 0, 0), (0.6, 0, 0)), axes=("z", "y", "y"),
               angles=(30, -50, 70), frame_k=3, px=0.2, py=0.1, pz=0.0,
               view_azim=-60, view_elev=25):
    """Spatial arm: each joint has a rotation axis and each link a 3D offset vector."""
    offs = [[float(c) for c in o] for o in offsets]
    axes = list(axes)
    q = np.radians([float(v) for v in angles])
    n = len(offs)
    k = int(min(max(frame_k, 0), n))

    frames = arm3d_frames(offs, axes, q)
    T_tip = frames[-1]
    pos = arm3d_positions(frames)
    p_k = np.array([px, py, pz], dtype=float)
    p_base = apply(frames[k], p_k)
    back = point_in_frame(frames, k, 0, p_base)
    J = arm3d_jacobian(frames, axes)
    direct = arm3d_tip_direct(offs, axes, q)
    x, y, z, roll, pitch, yaw = pose3d(T_tip)

    reach = sum(np.linalg.norm(o) for o in offs)
    scale = 0.2 * reach
    half = reach * 0.85 + scale
    fig, ax = _new_axes3d(f"{n}-joint spatial arm", view_azim, view_elev)
    _set_view3d(ax, (0, 0, 0), half)                    # fixed view: no jumping while sliders move
    ax.plot(pos[0], pos[1], np.full(n + 1, -half), color="0.8", lw=3)           # floor shadow
    ax.plot(pos[0], pos[1], pos[2], "-", color="0.35", lw=5)
    ax.scatter(pos[0], pos[1], pos[2], s=60, c="white", edgecolors="0.2", depthshade=False)
    for i, axis in enumerate(axes):                                           # joint axes (magenta)
        o = frames[i][:3, 3]
        a = frames[i][:3, :3] @ _UNIT[axis]
        seg = np.column_stack([o - 0.9 * scale * a, o + 0.9 * scale * a])
        ax.plot(seg[0], seg[1], seg[2], ls="--", color="magenta", lw=1.5)
    for i, T in enumerate(frames):
        draw_frame3d(ax, T, str(i) if i < n else f"{i} (tool)", scale)
    ax.scatter(*p_base, marker="*", s=220, color="b");  _label3d(ax, p_base, f"p (on frame {k})")

    return {
        "fig": fig,
        "matrices": [_mat("T_0,tool (end effector)", T_tip), _mat(f"T_0{k}", frames[k]),
                     _mat("Jacobian J (3 x n)", J)],
        "lines": [f"End effector position (x, y, z) = {_fmt([x, y, z])}",
                  f"End effector orientation roll/pitch/yaw = {_fmt(np.degrees([roll, pitch, yaw]))} deg",
                  f"Independent 3x3 check of tip: {_fmt(direct)}   (difference {np.linalg.norm(direct - [x, y, z]):.2e})",
                  f"Point measured in frame {k} = {_fmt(p_k)}  ->  in base frame = {_fmt(p_base)}",
                  f"Round trip base -> frame {k}: {_fmt(back)}   (error {np.linalg.norm(back - p_k):.2e})",
                  f"Reach (all links stretched out) = {reach:.3f}",
                  "Magenta dashed lines = joint rotation axes. Jacobian column k = axis_k x (tip - joint_k)."],
    }


# ---------------- validation entry + web bridge ---------------------------------

def sim_tests():
    results = run_tests()
    core = [r for r in results if r["group"] == "core"]
    passed, p_core = sum(r["passed"] for r in results), sum(r["passed"] for r in core)
    return {"tests": results,
            "lines": [f"{passed} of {len(results)} tests passed "
                      f"({p_core} of {len(core)} core 2D+3D tests)"]}


def to_json(result):
    """Turn a simulation result into JSON (figure -> base64 PNG) for the web page."""
    out = {k: v for k, v in result.items() if k != "fig"}
    if "fig" in result:
        out["png"] = fig_to_base64(result["fig"])
    return json.dumps(out)


SIMULATIONS = {"frames2d": sim_frames_2d, "frames3d": sim_frames_3d,
               "mobile2d": sim_mobile_2d, "mobile3d": sim_mobile_3d,
               "arm2d": sim_arm_2d,       "arm3d": sim_arm_3d,
               "tests": sim_tests}


def web_call(name, args_json):
    """Single entry point used by app.js."""
    return to_json(SIMULATIONS[name](**json.loads(args_json)))


# =============================================================================
# 5. VALIDATION  (every function named test_* is a test; pytest also finds them)
# =============================================================================
# Core tests (the six required checks) run for BOTH 2D and 3D. Each one measures
# a numerical error and compares it with a tolerance. Extra tests check
# conventions and the robot kinematics.

_LAST = {}          # last measured (error, tolerance), read by run_tests()


def _check(error, tol, what="error"):
    """Record a measured error and fail if it exceeds the tolerance."""
    _LAST["error"], _LAST["tol"] = float(error), float(tol)
    assert error <= tol, f"{what} = {error:.3e} exceeds tolerance {tol:.0e}"


def _info(title, dim, group="extra"):
    def wrap(fn):
        fn.title, fn.dim, fn.group = title, dim, group
        return fn
    return wrap


def _rand_transform(d, rng):
    """Random rigid transform in d dimensions (d = 2 or 3)."""
    if d == 2:
        return transform(rng.uniform(-np.pi, np.pi), *rng.uniform(-50, 50, 2))
    return transform3d(*rng.uniform(-np.pi, np.pi, 3), *rng.uniform(-50, 50, 3))


def _rand_points(d, n, rng, scale=100.0):
    return rng.uniform(-scale, scale, (d, n))


# ---- core test 1: identity ------------------------------------------------------
def _core_identity(d):
    rng, I, worst = np.random.default_rng(1), np.eye(d + 1), 0.0
    for _ in range(200):
        T, p = _rand_transform(d, rng), _rand_points(d, 1, rng)[:, 0]
        worst = max(worst,
                    np.linalg.norm(T @ I - T, "fro"),        # T I = T
                    np.linalg.norm(I @ T - T, "fro"),        # I T = T
                    np.linalg.norm(apply(I, p) - p))         # I p = p
    _check(worst, 1e-12, "identity error")

@_info("1 · Identity transformation", 2, "core")
def test_core1_identity_2d(): _core_identity(2)

@_info("1 · Identity transformation", 3, "core")
def test_core1_identity_3d(): _core_identity(3)


# ---- core test 2: orthogonality  E_orth = ||R^T R - I||_F -----------------------
def _core_orthogonality(d):
    rng, worst = np.random.default_rng(2), 0.0
    for _ in range(300):
        T = _rand_transform(d, rng)
        P = compose(*[_rand_transform(d, rng) for _ in range(10)])   # product of 10 transforms
        for M in (T, P):
            worst = max(worst, orthogonality_error(M[:d, :d]))
    _check(worst, 1e-12, "E_orth")

@_info("2 · Rotation orthogonality  ‖RᵀR − I‖_F", 2, "core")
def test_core2_orthogonality_2d(): _core_orthogonality(2)

@_info("2 · Rotation orthogonality  ‖RᵀR − I‖_F", 3, "core")
def test_core2_orthogonality_3d(): _core_orthogonality(3)


# ---- core test 3: determinant = +1 (reflections rejected) -----------------------
def _core_determinant(d):
    rng, worst = np.random.default_rng(3), 0.0
    for _ in range(300):
        T = _rand_transform(d, rng)
        P = compose(*[_rand_transform(d, rng) for _ in range(10)])
        for M in (T, P):
            worst = max(worst, abs(np.linalg.det(M[:d, :d]) - 1.0))
    # a mirror matrix is orthogonal (E_orth = 0) but det = -1, so it must be rejected
    F = np.eye(d); F[-1, -1] = -1.0
    mirror = np.eye(d + 1); mirror[:d, :d] = F
    assert orthogonality_error(F) < 1e-12, "mirror matrix should still be orthogonal"
    assert abs(np.linalg.det(F) + 1.0) < 1e-12, "mirror determinant should be -1"
    assert not is_valid_transform(mirror), "reflection must NOT be accepted as a rotation"
    _check(worst, 1e-12, "|det R - 1|")

@_info("3 · Rotation determinant  det R = +1", 2, "core")
def test_core3_determinant_2d(): _core_determinant(2)

@_info("3 · Rotation determinant  det R = +1", 3, "core")
def test_core3_determinant_3d(): _core_determinant(3)


# ---- core test 4: composition consistency ---------------------------------------
def _core_composition(d):
    rng, worst = np.random.default_rng(4), 0.0
    for _ in range(300):
        T_AB, T_BC = _rand_transform(d, rng), _rand_transform(d, rng)
        p_C = _rand_points(d, 1, rng)[:, 0]
        lhs = apply(T_AB, apply(T_BC, p_C))            # T_AB (T_BC p_C)
        T_AC = compose(T_AB, T_BC)
        rhs = apply(T_AC, p_C)                         # T_AC p_C
        R_AB, t_AB, R_BC, t_BC = T_AB[:d, :d], T_AB[:d, d], T_BC[:d, :d], T_BC[:d, d]
        R_AC, t_AC = R_AB @ R_BC, R_AB @ t_BC + t_AB   # independent formula (no 4x4 product)
        worst = max(worst, np.linalg.norm(lhs - rhs),
                    np.linalg.norm(lhs - (R_AC @ p_C + t_AC)),
                    np.linalg.norm(T_AC[:d, :d] - R_AC), np.linalg.norm(T_AC[:d, d] - t_AC))
    _check(worst, 1e-10, "composition error")

@_info("4 · Composition consistency  T_AB(T_BC p) = T_AC p", 2, "core")
def test_core4_composition_2d(): _core_composition(2)

@_info("4 · Composition consistency  T_AB(T_BC p) = T_AC p", 3, "core")
def test_core4_composition_3d(): _core_composition(3)


# ---- core test 5: inverse consistency -------------------------------------------
def _core_inverse(d):
    rng, I, worst = np.random.default_rng(5), np.eye(d + 1), 0.0
    for _ in range(300):
        T, p = _rand_transform(d, rng), _rand_points(d, 1, rng)[:, 0]
        Ti = inverse(T)
        worst = max(worst,
                    np.linalg.norm(T @ Ti - I, "fro"),                 # T T^-1 = I
                    np.linalg.norm(Ti @ T - I, "fro"),                 # T^-1 T = I
                    np.linalg.norm(apply(Ti @ T, p) - p))              # T^-1 T p = p
    _check(worst, 1e-10, "inverse error")

@_info("5 · Inverse consistency  T T⁻¹ = I,  T⁻¹T p = p", 2, "core")
def test_core5_inverse_2d(): _core_inverse(2)

@_info("5 · Inverse consistency  T T⁻¹ = I,  T⁻¹T p = p", 3, "core")
def test_core5_inverse_3d(): _core_inverse(3)


# ---- core test 6: randomized round trip -----------------------------------------
def _core_round_trip(d):
    rng, worst = np.random.default_rng(6), 0.0
    for _ in range(500):                                   # 500 random transforms ...
        T = _rand_transform(d, rng)
        P = _rand_points(d, 20, rng)                       # ... each with 20 random points
        recovered = apply(inverse(T), apply(T, P))         # forward, then reverse
        worst = max(worst, float(np.abs(recovered - P).max()))
    _check(worst, 1e-9, "round-trip error")

@_info("6 · Randomized round trip (500 × 20 points)", 2, "core")
def test_core6_round_trip_2d(): _core_round_trip(2)

@_info("6 · Randomized round trip (500 × 20 points)", 3, "core")
def test_core6_round_trip_3d(): _core_round_trip(3)


# ---- extra tests: generic (2D and 3D) --------------------------------------------
def _x_associativity(d):
    rng = np.random.default_rng(7)
    A, B, C = (_rand_transform(d, rng) for _ in range(3))
    _check(np.linalg.norm(compose(compose(A, B), C) - compose(A, compose(B, C))), 1e-8, "associativity")

def _x_inverse_vs_numpy(d):
    rng, worst = np.random.default_rng(8), 0.0
    for _ in range(100):
        T = _rand_transform(d, rng)
        worst = max(worst, np.linalg.norm(inverse(T) - np.linalg.inv(T)))
    _check(worst, 1e-10, "difference to np.linalg.inv")

def _x_distances(d):
    rng, worst = np.random.default_rng(9), 0.0
    for _ in range(100):
        T, P = _rand_transform(d, rng), _rand_points(d, 2, rng)
        Q = apply(T, P)
        worst = max(worst, abs(np.linalg.norm(P[:, 0] - P[:, 1]) - np.linalg.norm(Q[:, 0] - Q[:, 1])))
    _check(worst, 1e-10, "distance change")

def _x_points_vs_vectors(d):
    T = transform(0.3, 3, 4) if d == 2 else transform3d(0.1, 0.2, 0.3, 3, 4, 5)
    v = np.ones(d)
    assert np.allclose(apply(T, np.zeros(d)), T[:d, d]), "origin must move to t"
    assert np.allclose(apply_vector(T, v), T[:d, :d] @ v), "vectors use R only"
    assert np.linalg.norm(apply_vector(T, v) - v) > 1e-3 and np.allclose(apply_vector(np.eye(d + 1), v), v)

def _x_order_matters(d):
    # (3D: rotate about z, then translate along x. A rotation about x would commute with an x-translation.)
    A = transform(0.5) if d == 2 else transform3d(0, 0, 0.5)
    B = transform(0, 1, 0) if d == 2 else translation3d(1, 0, 0)
    assert not np.allclose(A @ B, B @ A), "A@B should differ from B@A"

def _x_drift(d):
    step = transform(0.1, 0.01, 0.0) if d == 2 else transform3d(0.1, 0.05, 0.07, 0.01, 0.0, 0.02)
    T = np.eye(d + 1)
    for _ in range(20000):
        T = T @ step
    _check(orthogonality_error(T[:d, :d]), 1e-9, "E_orth after 20000 products")
    assert is_valid_transform(T, 1e-8)

def _x_invalid(d):
    stretch = np.eye(d + 1); stretch[0, 0] = 2.0
    bad_row = np.eye(d + 1); bad_row[d, 0] = 0.5
    assert not is_valid_transform(stretch) and not is_valid_transform(bad_row)
    assert is_valid_transform(np.eye(d + 1))

for _d in (2, 3):
    for _name, _fn, _title in (("associativity", _x_associativity, "Composition is associative (AB)C = A(BC)"),
                               ("inverse_vs_numpy", _x_inverse_vs_numpy, "inverse() equals np.linalg.inv"),
                               ("distances", _x_distances, "Rigid motion preserves distances"),
                               ("points_vs_vectors", _x_points_vs_vectors, "Points get translated, vectors do not"),
                               ("order_matters", _x_order_matters, "A @ B differs from B @ A"),
                               ("drift", _x_drift, "Still a valid transform after 20,000 compositions"),
                               ("invalid", _x_invalid, "Stretch / bad matrices are rejected")):
        def _make(fn=_fn, d=_d):
            def test(): fn(d)
            return test
        _t = _info(_title, _d)(_make())
        _t.__name__ = f"test_{_name}_{_d}d"
        globals()[_t.__name__] = _t


# ---- extra tests: 2D specific -----------------------------------------------------
@_info("Rotation by 90 deg sends (1,0) to (0,1)", 2)
def test_rotation_90_2d():
    assert np.allclose(apply(transform(np.pi / 2), [1, 0]), [0, 1], atol=1e-12)

@_info("Arm tip equals the closed-form trig formula", 2)
def test_arm_closed_form_2d():
    L, q = [1.0, 0.8, 0.5], np.radians([40, 30, -50])
    tip = arm_frames(L, q)[-1]
    _check(np.linalg.norm(tip[:2, 2] - arm_tip_closed_form(L, q)), 1e-12, "tip error")
    assert np.isclose(pose(tip)[2], np.sum(q))

@_info("Hand-computed arm: 2 links, 90 and -90 deg -> tip (1, 1)", 2)
def test_arm_hand_example_2d():
    tip = arm_frames([1, 1], np.radians([90, -90]))[-1]
    _check(np.linalg.norm(tip[:2, 2] - [1, 1]), 1e-12, "tip error")

@_info("Point between two arm frames round-trips", 2)
def test_point_between_frames_2d():
    frames = arm_frames([1, 1, 1], [0.3, -0.7, 1.1])
    p = np.array([0.4, -0.2])
    p0 = apply(frames[3], p)
    _check(np.linalg.norm(point_in_frame(frames, 3, 0, p0) - p), 1e-12, "round trip")
    assert np.allclose(point_in_frame(frames, 1, 3, p), apply(inverse(frames[1]), p0))

@_info("Jacobian matches a small real motion", 2)
def test_jacobian_2d():
    L, q, dq = [1.0, 0.7, 0.4], np.array([0.4, 0.9, -0.3]), np.array([1e-6, -2e-6, 1.5e-6])
    moved = arm_frames(L, q + dq)[-1][:2, 2] - arm_frames(L, q)[-1][:2, 2]
    _check(np.linalg.norm(arm_jacobian(arm_frames(L, q)) @ dq - moved), 1e-10, "Jacobian error")

@_info("Mobile robot + sensor, hand-computed example", 2)
def test_mobile_example_2d():
    T_WR, T_RS = transform(np.pi / 2, 1, 2), transform(0, 0.5, 0)   # robot at (1,2) facing +y
    _check(np.linalg.norm(apply(compose(T_WR, T_RS), [1, 0]) - [1, 3.5]), 1e-12, "position error")

@_info("Wrongly shaped points are rejected", 2)
def test_bad_shape_2d():
    try:
        apply(np.eye(3), np.zeros((3, 4)))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ---- extra tests: 3D specific -----------------------------------------------------
@_info("Axis rotations by 90 deg: Rx: y->z,  Ry: z->x,  Rz: x->y", 3)
def test_axis_rotations_90_3d():
    h = np.pi / 2
    assert np.allclose(rotation_x(h) @ [0, 1, 0], [0, 0, 1], atol=1e-12)
    assert np.allclose(rotation_y(h) @ [0, 0, 1], [1, 0, 0], atol=1e-12)
    assert np.allclose(rotation_z(h) @ [1, 0, 0], [0, 1, 0], atol=1e-12)

@_info("3D rotations about different axes do not commute", 3)
def test_rotations_do_not_commute_3d():
    a, b = rotation_x(np.pi / 2), rotation_y(np.pi / 2)
    assert not np.allclose(a @ b, b @ a)
    assert np.allclose(rotation_x(0.4) @ rotation_x(0.9), rotation_x(0.9) @ rotation_x(0.4))   # same axis: commute

@_info("Roll-pitch-yaw round trip, incl. gimbal lock", 3)
def test_rpy_round_trip_3d():
    rng, worst = np.random.default_rng(10), 0.0
    for _ in range(200):
        r, p, y = rng.uniform(-3, 3), rng.uniform(-1.5, 1.5), rng.uniform(-3, 3)
        R = rotation_3d(r, p, y)
        worst = max(worst, np.abs(np.array(rpy_from_matrix(R)) - [r, p, y]).max())
    for p in (np.pi / 2, -np.pi / 2):                                   # gimbal lock: angles ambiguous,
        R = rotation_3d(0.4, p, -0.9)                                   # but the matrix must still match
        worst = max(worst, np.linalg.norm(rotation_3d(*rpy_from_matrix(R)) - R))
    _check(worst, 1e-9, "rpy error")

@_info("3D arm in the x-z plane equals the closed-form trig formula", 3)
def test_arm_closed_form_3d():
    L, q = [1.0, 0.8, 0.5], np.radians([40, 30, -50])
    tip = arm3d_frames([[l, 0, 0] for l in L], ["y"] * 3, q)[-1][:3, 3]
    S = np.cumsum(q)
    expected = [np.sum(np.array(L) * np.cos(S)), 0.0, -np.sum(np.array(L) * np.sin(S))]   # Ry turns x toward -z
    _check(np.linalg.norm(tip - expected), 1e-12, "tip error")

@_info("3D arm: homogeneous chain equals independent 3x3 calculation", 3)
def test_arm_direct_check_3d():
    rng, worst = np.random.default_rng(11), 0.0
    for _ in range(100):
        n = 4
        offs, axes = rng.uniform(-1, 1, (n, 3)), list(rng.choice(["x", "y", "z"], n))
        q = rng.uniform(-np.pi, np.pi, n)
        worst = max(worst, np.linalg.norm(arm3d_frames(offs, axes, q)[-1][:3, 3] - arm3d_tip_direct(offs, axes, q)))
    _check(worst, 1e-12, "tip difference")

@_info("Hand-computed 3D arm: tips (0,1,1) and (0,0,2)", 3)
def test_arm_hand_example_3d():
    offs, axes = [[0, 0, 1], [1, 0, 0]], ["z", "y"]
    a = arm3d_frames(offs, axes, np.radians([90, 0]))[-1][:3, 3]
    b = arm3d_frames(offs, axes, np.radians([0, -90]))[-1][:3, 3]
    _check(max(np.linalg.norm(a - [0, 1, 1]), np.linalg.norm(b - [0, 0, 2])), 1e-12, "tip error")

@_info("Point between two 3D arm frames round-trips", 3)
def test_point_between_frames_3d():
    frames = arm3d_frames([[0, 0, 1], [1, 0, 0], [1, 0, 0]], ["z", "y", "x"], [0.3, -0.7, 1.1])
    p = np.array([0.4, -0.2, 0.9])
    p0 = apply(frames[3], p)
    _check(np.linalg.norm(point_in_frame(frames, 3, 0, p0) - p), 1e-12, "round trip")
    assert np.allclose(point_in_frame(frames, 1, 3, p), apply(inverse(frames[1]), p0))

@_info("3D Jacobian matches a small real motion", 3)
def test_jacobian_3d():
    rng = np.random.default_rng(12)
    offs, axes = rng.uniform(-1, 1, (4, 3)), ["z", "y", "x", "y"]
    q, dq = rng.uniform(-1, 1, 4), rng.uniform(-1, 1, 4) * 1e-6
    moved = arm3d_frames(offs, axes, q + dq)[-1][:3, 3] - arm3d_frames(offs, axes, q)[-1][:3, 3]
    _check(np.linalg.norm(arm3d_jacobian(arm3d_frames(offs, axes, q), axes) @ dq - moved), 1e-10, "Jacobian error")

@_info("3D mobile robot + sensor, hand-computed example", 3)
def test_mobile_example_3d():
    T_WR = transform3d(0, 0, np.pi / 2, 1, 2, 0)     # robot at (1,2,0) facing +y
    T_RS = translation3d(0.5, 0, 0.3)                # sensor 0.5 ahead and 0.3 up
    _check(np.linalg.norm(apply(compose(T_WR, T_RS), [1, 0, 0]) - [1, 3.5, 0.3]), 1e-12, "position error")

@_info("Invalid axis names and wrongly shaped points are rejected", 3)
def test_bad_input_3d():
    for bad in (lambda: rotation_axis("w", 1.0), lambda: apply(np.eye(4), np.zeros((2, 5)))):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def run_tests():
    """Run every test_* function. Returns a list of dicts: name, title, dim, group,
    passed, error (measured), tol (tolerance), detail."""
    results = []
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            _LAST.clear()
            try:
                fn(); passed, detail = True, "ok"
            except Exception as e:                    # AssertionError or anything unexpected
                passed, detail = False, f"{type(e).__name__}: {e}"
            err = _LAST.get("error")
            results.append({"name": name, "title": getattr(fn, "title", name),
                            "dim": getattr(fn, "dim", None), "group": getattr(fn, "group", "extra"),
                            "passed": passed,
                            "error": err if err is not None and np.isfinite(err) else None,
                            "tol": _LAST.get("tol"), "detail": detail})
    return results


if __name__ == "__main__":
    results = run_tests()
    for r in results:
        err = "" if r["error"] is None else f"  error={r['error']:.2e} (tol {r['tol']:.0e})"
        print(f"{'PASS' if r['passed'] else 'FAIL'} [{r['dim']}D] {r['title']}{err}"
              + ("" if r["passed"] else "\n     -> " + r["detail"]))
    print(f"\n{sum(r['passed'] for r in results)} / {len(results)} tests passed")
    for name, sim in SIMULATIONS.items():
        if name != "tests":
            sim()["fig"].savefig(f"example_{name}.png", dpi=100, bbox_inches="tight")
            print(f"saved example_{name}.png")
