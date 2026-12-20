"""Small SE(3) / SO(3) helpers (no external Lie-group dependency)."""
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-10:
        return np.eye(3) + skew(w)
    k = w / th
    Kx = skew(k)
    return np.eye(3) + np.sin(th) * Kx + (1.0 - np.cos(th)) * Kx @ Kx


def se3_exp(xi):
    """xi = [rho(3), phi(3)] -> 4x4 transform."""
    rho, phi = np.asarray(xi[:3], float), np.asarray(xi[3:6], float)
    th = np.linalg.norm(phi)
    R = so3_exp(phi)
    if th < 1e-10:
        V = np.eye(3) + 0.5 * skew(phi)
    else:
        Kx = skew(phi / th)
        V = np.eye(3) + (1 - np.cos(th)) / th * Kx + (th - np.sin(th)) / th * Kx @ Kx
    return make_T(R, V @ rho)


def so3_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        return 0.5 * w
    return th / (2 * np.sin(th)) * w


def se3_log(T):
    phi = so3_log(T[:3, :3])
    th = np.linalg.norm(phi)
    if th < 1e-10:
        Vinv = np.eye(3) - 0.5 * skew(phi)
    else:
        Kx = skew(phi / th)
        V = np.eye(3) + (1 - np.cos(th)) / th * Kx + (th - np.sin(th)) / th * Kx @ Kx
        Vinv = np.linalg.inv(V)
    return np.concatenate([Vinv @ T[:3, 3], phi])


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform(T, X):
    """Apply 4x4 T to (N,3) points."""
    return X @ T[:3, :3].T + T[:3, 3]


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def planar_T(x, y, yaw, z=0.0):
    return make_T(rot_z(yaw), [x, y, z])


def yaw_of(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# Camera frame: x right, y down, z forward.  Vehicle/world: X forward, Y left, Z up.
R_VEHICLE_FROM_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def camera_extrinsic(height=1.5, pitch_down_deg=3.0, yaw_deg=0.0, forward=1.0):
    """T_vehicle_camera for a camera mounted on the vehicle."""
    R = rot_z(np.deg2rad(yaw_deg)) @ rot_y(np.deg2rad(pitch_down_deg)) @ R_VEHICLE_FROM_CAM
    return make_T(R, [forward, 0.0, height])
