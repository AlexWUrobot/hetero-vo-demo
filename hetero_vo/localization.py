"""Visual localisation against a prior map (illustrating US12062202B2).

1. bundle_point_clouds : fuse per-camera VO point clouds into one global point cloud
                         (projection into the other camera's keyframes, photometric consistency,
                         duplicate detection by projection proximity)
2. icp_point_to_plane  : map the global cloud onto the prior map, seeded with an initial pose
3. PoseFilter          : Kalman filter that fuses VO motion with the map-matching observation
"""
import numpy as np
from scipy.spatial import cKDTree

from . import kernels as K
from .geometry import inv_T, make_T, rot_z, se3_exp, transform, wrap_angle, yaw_of


def voxel_downsample(P, voxel):
    if len(P) == 0:
        return P
    keys = np.floor(P / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return P[np.sort(idx)]


def align_clouds(src, dst, schedule=(1.0, 0.5, 0.25), iters=10, min_pairs=100):
    """Rigid point-to-point ICP (Kabsch) of src onto dst; returns 4x4 T (dst <- src) or identity."""
    T = np.eye(4)
    if len(src) < min_pairs or len(dst) < min_pairs:
        return T, 0
    tree = cKDTree(dst)
    n = 0
    for max_d in schedule:
        for _ in range(iters):
            Q = transform(T, src)
            d, j = tree.query(Q, distance_upper_bound=max_d)
            m = np.isfinite(d)
            n = int(m.sum())
            if n < min_pairs:
                return T, n
            a, b = Q[m], dst[j[m]]
            ca, cb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
            D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R = Vt.T @ D @ U.T
            dT = make_T(R, cb - R @ ca)
            T = dT @ T
            if np.linalg.norm(dT[:3, 3]) < 1e-4:
                break
    return T, n


def bundle_point_clouds(clouds, cam, max_px=1.5, max_depth_rel=0.05, max_photo=25.0, align=True):
    """Fuse several point clouds (one per camera) into a global point cloud.

    clouds: list of dicts {X:(N,3) odom-frame points, I:(N,) intensity, kfs:[(T_cw, image, a)]}
    For every pair (A, B): points of B are projected into A's keyframes.
      * if a projection lands within `max_px` of an A point with similar depth -> duplicate,
        the pair is merged (averaged);
      * otherwise the photometric error between B's intensity and A's keyframe image is checked
        and points with large error (inconsistent with A's view) are discarded.
    With align=True every cloud is first rigidly aligned to the first (reference) cloud, which
    removes the relative drift between the cameras' independent odometries.
    Returns (X_global, stats).
    """
    corrections = []
    if align and len(clouds) > 1:
        ref = clouds[0]["X"]
        new = [clouds[0]]
        for c in clouds[1:]:
            Tc, _ = align_clouds(c["X"], ref)
            corrections.append(float(np.linalg.norm(Tc[:3, 3])))
            Ti = inv_T(Tc)
            new.append(dict(X=transform(Tc, c["X"]), I=c["I"], kfs=[(T_cw @ Ti, img, a) for T_cw, img, a in c["kfs"]]))
        clouds = new
    keep = [np.ones(len(c["X"]), bool) for c in clouds]
    n_chk = [np.zeros(len(c["X"]), int) for c in clouds]
    n_bad = [np.zeros(len(c["X"]), int) for c in clouds]
    merged_X = [c["X"].copy() for c in clouds]
    n_dup = n_photo = 0
    for ia, A in enumerate(clouds):
        for ib, B in enumerate(clouds):
            if ia >= ib or len(A["X"]) == 0 or len(B["X"]) == 0:
                continue
            for T_cw, img, a in A["kfs"]:
                uvA, zA = cam.project(transform(T_cw, A["X"]))
                vA = (zA > 0.3) & cam.inside(uvA, 2) & keep[ia]
                uvB, zB = cam.project(transform(T_cw, B["X"]))
                vB = (zB > 0.3) & cam.inside(uvB, 2) & keep[ib]
                if vA.sum() == 0 or vB.sum() == 0:
                    continue
                iA, iB = np.flatnonzero(vA), np.flatnonzero(vB)
                tree = cKDTree(uvA[iA])
                d, j = tree.query(uvB[iB], distance_upper_bound=max_px)
                hit = np.isfinite(d)
                close = np.zeros(len(iB), bool)
                close[hit] = np.abs(zB[iB[hit]] - zA[iA[j[hit]]]) < max_depth_rel * zA[iA[j[hit]]]
                # duplicates -> merge into A, drop from B
                ia_d, ib_d = iA[j[close]], iB[close]
                merged_X[ia][ia_d] = 0.5 * (merged_X[ia][ia_d] + B["X"][ib_d])
                keep[ib][ib_d] = False
                n_dup += close.sum()
                # photometric consistency of the remaining B points in A's keyframe
                rest = iB[~close]
                if rest.size:
                    I = K.sample(img, uvB[rest, 0], uvB[rest, 1]) / np.exp(a)
                    n_chk[ib][rest] += 1
                    n_bad[ib][rest] += np.abs(I - B["I"][rest]) > max_photo
    # a point is rejected when it is photometrically inconsistent in most of the other camera's
    # keyframes (a single mismatch may just be an occlusion)
    for i in range(len(clouds)):
        bad = keep[i] & (n_chk[i] >= 2) & (n_bad[i] > 0.6 * n_chk[i])
        keep[i][bad] = False
        n_photo += int(bad.sum())
    Xg = np.concatenate([m[k] for m, k in zip(merged_X, keep)]) if clouds else np.zeros((0, 3))
    return Xg, {"alignment_correction_m": corrections, "duplicates_merged": int(n_dup), "photometric_rejected": int(n_photo),
                "input_points": int(sum(len(c["X"]) for c in clouds)), "global_points": int(len(Xg))}


class PriorMap:
    def __init__(self, P, N):
        self.P, self.N = P, N
        self.tree = cKDTree(P)


def icp_point_to_plane(src, prior, T_init, schedule=(4.0, 2.0, 1.0, 0.5, 0.3), iters=8, planar=False):
    """Align src (N,3) to the prior map; returns (T, info).  T maps src frame -> map frame."""
    T = T_init.copy()
    info = {}
    for max_d in schedule:
        for _ in range(iters):
            Q = transform(T, src)
            d, j = prior.tree.query(Q, distance_upper_bound=max_d)
            m = np.isfinite(d)
            if m.sum() < 30:
                break
            q, p, n = Q[m], prior.P[j[m]], prior.N[j[m]]
            r = np.sum((q - p) * n, 1)
            J = np.hstack([n, np.cross(q, n)])           # d r / d [rho, phi] (left perturbation)
            if planar:                                   # x, y, yaw only
                J = J[:, [0, 1, 5]]
            w = 1.0 / np.maximum(1.0, np.abs(r) / 0.1)   # Huber
            # normal-space balancing: the few walls facing along the street are what pins the
            # along-street position, so each normal direction (x / y / z) gets equal total weight
            axis = np.argmax(np.abs(n), 1)
            cnt = np.bincount(axis, minlength=3).astype(float)
            w = w / np.maximum(cnt[axis], 1.0) * len(axis) / 3.0
            H = (J * w[:, None]).T @ J + 1e-6 * np.eye(J.shape[1])
            dx = -np.linalg.solve(H, (J * w[:, None]).T @ r)
            if planar:
                dx = np.array([dx[0], dx[1], 0, 0, 0, dx[2]])
            T = se3_exp(dx) @ T
            if np.linalg.norm(dx) < 1e-5:
                break
    Q = transform(T, src)
    d, j = prior.tree.query(Q)
    inl = d < 0.3
    dp = np.abs(np.sum((Q - prior.P[j]) * prior.N[j], 1))      # point-to-plane residual
    info.update(fitness=float(inl.mean()) if len(d) else 0.0,
                rmse=float(np.sqrt(np.mean(dp[inl] ** 2))) if inl.any() else np.inf, n=len(src))
    return T, info


class PoseFilter:
    """Kalman filter on the planar vehicle pose (x, y, yaw) in the map frame."""

    def __init__(self, x, y, yaw, sigma_xy=3.0, sigma_yaw=np.deg2rad(5)):
        self.x = np.array([x, y, yaw], float)
        self.P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_yaw ** 2])

    def predict(self, dx, dy, dyaw, q_xy=0.05, q_yaw=np.deg2rad(0.3)):
        """VO increment (dx, dy in the vehicle frame)."""
        c, s = np.cos(self.x[2]), np.sin(self.x[2])
        self.x += [c * dx - s * dy, s * dx + c * dy, dyaw]
        self.x[2] = wrap_angle(self.x[2])
        F = np.array([[1, 0, -s * dx - c * dy], [0, 1, c * dx - s * dy], [0, 0, 1]])
        step = np.hypot(dx, dy)
        Q = np.diag([(q_xy * step) ** 2 + 1e-6, (q_xy * step) ** 2 + 1e-6, (q_yaw * max(step, 0.1)) ** 2])
        self.P = F @ self.P @ F.T + Q

    def update(self, z, sigma_xy=0.05, sigma_yaw=np.deg2rad(0.3)):
        R = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_yaw ** 2])
        y = np.asarray(z, float) - self.x
        y[2] = wrap_angle(y[2])
        S = self.P + R
        Kg = self.P @ np.linalg.inv(S)
        self.x += Kg @ y
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(3) - Kg) @ self.P

    def T(self):
        return make_T(rot_z(self.x[2]), [self.x[0], self.x[1], 0.0])


def planar_pose(T):
    return np.array([T[0, 3], T[1, 3], yaw_of(T)])
