"""Accelerator ("GPU") front-end of US12315187: decode -> pyramid -> seed selection ->
coarse-to-fine direct frame tracking -> epipolar seed tracking.

All of it is data-parallel over pixels / points / seeds.
"""
import time
from dataclasses import dataclass

import numpy as np

from . import kernels as K
from .geometry import inv_T, se3_exp, transform


@dataclass
class Frame:
    id: int
    pyr: list
    grads: list
    seed_candidates: np.ndarray  # (N,2) pixels selected on the accelerator


class AcceleratorFrontend:
    def __init__(self, cam, levels=4, huber=9.0, n_depth_samples=48, estimate_affine=False):
        self.cam, self.levels, self.huber, self.S = cam, levels, huber, n_depth_samples
        self.estimate_affine = estimate_affine
        self.timing = {"preprocess": 0.0, "track_frame": 0.0, "track_seeds": 0.0}

    # ---------------------------------------------------------------- pre-processing
    def preprocess(self, raw, frame_id):
        t0 = time.perf_counter()
        img = K.decode(raw)
        pyr = K.build_pyramid(img, self.levels)
        grads = [K.gradients(p) for p in pyr]
        seeds = K.select_seeds(pyr[0], *grads[0])
        self.timing["preprocess"] += time.perf_counter() - t0
        return Frame(frame_id, pyr, grads, seeds)

    # ---------------------------------------------------------------- frame tracking
    def _linearise(self, frame, l, X, c, T, a, b):
        cam = self.cam.level(l)
        P = transform(T, X)
        uv, Z = cam.project(P)
        m = (Z > 0.2) & cam.inside(uv, 2)
        P, uv, c = P[m], uv[m], c[m]
        I = K.sample(frame.pyr[l], uv[:, 0], uv[:, 1])
        gx = K.sample(frame.grads[l][0], uv[:, 0], uv[:, 1])
        gy = K.sample(frame.grads[l][1], uv[:, 0], uv[:, 1])
        ea = np.exp(a)
        r = I - (ea * c + b)
        self._last_vis = m
        iz = 1.0 / P[:, 2]
        g = np.stack([gx * cam.fx * iz, gy * cam.fy * iz,
                      -(gx * cam.fx * P[:, 0] + gy * cam.fy * P[:, 1]) * iz * iz], 1)
        J = np.hstack([g, np.cross(P, g), (-ea * c)[:, None], -np.ones((len(c), 1))])
        ar = np.abs(r)
        w = np.where(ar < self.huber, 1.0, self.huber / np.maximum(ar, 1e-9))
        cost = np.mean(w * r * r) if len(r) else np.inf
        return r, J, w, cost, len(r)

    def track_frame(self, frame, X, C, T_init, a0, b0, iters=(30, 20, 15, 10)):
        """Coarse-to-fine Levenberg-Marquardt on SE(3) + affine brightness (a, b)."""
        t0 = time.perf_counter()
        T, a, b = T_init.copy(), a0, b0
        info = {}
        for l in range(self.levels - 1, -1, -1):
            lam = 1e-2
            r, J, w, cost, n = self._linearise(frame, l, X, C[:, l], T, a, b)
            for _ in range(iters[l] if l < len(iters) else iters[-1]):
                if n < 30:
                    break
                Jw = J * w[:, None]
                H = Jw.T @ J
                g = Jw.T @ r
                # a = log exposure is normally *known* from camera metadata (photometric calibration,
                # cf. patent eq. 3); estimating it blindly lets it drift with the map.
                H[6, 6] += 1e12 if not self.estimate_affine else 10.0 * n
                H[7, 7] += 1e12 if not self.estimate_affine else 10.0 * n
                d = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-9 * np.eye(8), g)
                Tn, an, bn = se3_exp(d[:6]) @ T, a + d[6], b + d[7]
                rn, Jn, wn, cn, nn = self._linearise(frame, l, X, C[:, l], Tn, an, bn)
                if cn < cost and nn >= 0.5 * n:
                    T, a, b, r, J, w, cost, n = Tn, an, bn, rn, Jn, wn, cn, nn
                    lam = max(lam * 0.3, 1e-5)
                    if np.linalg.norm(d[:6]) < 1e-6:
                        break
                else:
                    lam = min(lam * 4, 1e4)
            info[l] = (float(np.sqrt(cost)) if np.isfinite(cost) else np.inf, n)
        # final per-point residual at full resolution (NaN = not visible) -> outlier bookkeeping
        r, *_ = self._linearise(frame, 0, X, C[:, 0], T, a, b)
        res = np.full(len(X), np.nan)
        res[self._last_vis] = r
        info["residuals"] = res
        self.timing["track_frame"] += time.perf_counter() - t0
        return T, a, b, info

    # ---------------------------------------------------------------- seed tracking
    def track_seeds(self, frame, keyframes, T_cw, a, b, max_pattern_err=14.0):
        """Epipolar search for every active seed of every active keyframe.

        Returns a list of (kf_id, idx, idmin, idmax, idbest, good, fail) updates; the CPU back-end
        applies them and decides which seeds become scene points.
        """
        t0 = time.perf_counter()
        cam, S = self.cam, self.S
        img = frame.pyr[0]
        updates = []
        for kf in keyframes:
            sd = kf.seeds
            act = np.flatnonzero(sd["status"] == 0)
            if act.size == 0:
                continue
            T_ch = T_cw @ inv_T(kf.T_cw)
            R, t = T_ch[:3, :3], T_ch[:3, 3]
            if np.linalg.norm(t) < 1e-3:
                continue
            ray = sd["ray"][act]
            lo, hi = sd["idmin"][act], sd["idmax"][act]
            ids = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, S)[None]       # (N,S)
            Ph = (ray @ R.T)[:, None, :] + t[None, None, :] * ids[..., None]         # (N,S,3) ~ P_c * id
            z = Ph[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = cam.fx * Ph[..., 0] / z + cam.cx
                v = cam.fy * Ph[..., 1] / z + cam.cy
            valid = (z > 1e-6) & (u > 3) & (u < cam.width - 4) & (v > 3) & (v < cam.height - 4)
            L = np.hypot(u[:, -1] - u[:, 0], v[:, -1] - v[:, 0])
            L = np.where(np.isfinite(L), L, 0)
            # 8-pixel pattern SSD in brightness-compensated ("radiance") units
            cur = K.sample(img, u[..., None] + K.PATTERN[:, 0], v[..., None] + K.PATTERN[:, 1])
            cur = (cur - b) / np.exp(a)
            ssd = np.sum((cur - sd["hp"][act][:, None, :]) ** 2, -1)
            ssd = np.where(valid, ssd, np.inf)
            best = np.argmin(ssd, 1)
            rows = np.arange(len(act))
            e1 = ssd[rows, best]
            # second-best must lie >= 2 px away along the epipolar line (samples may be sub-pixel)
            excl = np.maximum(2, np.ceil(2.0 * (S - 1) / np.maximum(L, 1e-9)))
            mask_nb = np.abs(np.arange(S)[None] - best[:, None]) <= excl[:, None]
            e2 = np.where(mask_nb, np.inf, ssd).min(1)
            # sub-sample parabola refinement
            bl, br = np.clip(best - 1, 0, S - 1), np.clip(best + 1, 0, S - 1)
            el, er = ssd[rows, bl], ssd[rows, br]
            with np.errstate(invalid="ignore", divide="ignore"):
                den = el - 2 * e1 + er
                off = np.where((den > 0) & np.isfinite(den) & (best > 0) & (best < S - 1), 0.5 * (el - er) / den, 0)
            step = (hi - lo) / (S - 1)
            idb = lo + (best + np.clip(off, -0.5, 0.5)) * step
            # reliability: (1) photometric error, (2) uniqueness ratio, (3) angle between epipolar
            # line and the image gradient (search is ill-posed when they are perpendicular)
            epi = np.stack([u[:, -1] - u[:, 0], v[:, -1] - v[:, 0]], 1) / np.maximum(L, 1e-9)[:, None]
            cosang = np.abs(np.sum(epi * sd["gdir"][act], 1))
            informative = L > 1.5
            photo_ok = np.isfinite(e1) & (e1 < len(K.PATTERN) * max_pattern_err ** 2)
            good = informative & photo_ok & (e2 > 1.3 * e1)
            fail = informative & ~photo_ok      # occluded / outlier -> counts towards divergence
            # new interval: +-max(1.5 samples, 1 px), widened when gradient is nearly perpendicular
            id_per_px = (hi - lo) / np.maximum(L, 1e-9)
            half = np.maximum(1.5 * step, 1.0 * id_per_px) * np.where(cosang > 0.3, 1.0, 3.0)
            nlo = np.where(good, np.maximum(idb - half, lo), lo)
            nhi = np.where(good, np.minimum(idb + half, hi), hi)
            updates.append((kf.id, act, nlo, nhi, np.where(good, idb, sd["idbest"][act]), good, fail))
        self.timing["track_seeds"] += time.perf_counter() - t0
        return updates

    # ---------------------------------------------------------------- keyframe criterion inputs
    def keyframe_metrics(self, T_kf, a_kf, T_cur, a_cur, depth):
        """Optical flow f, rotation-free flow f_t and brightness change a (patent eqs. 1-3)."""
        cam = self.cam
        gu, gv = np.meshgrid(np.linspace(20, cam.width - 20, 12), np.linspace(20, cam.height - 20, 9))
        uv = np.stack([gu.ravel(), gv.ravel()], 1)
        P = cam.rays(uv) * depth
        T = T_cur @ inv_T(T_kf)
        p1, z1 = cam.project(P @ T[:3, :3].T + T[:3, 3])
        p2, z2 = cam.project(P + T[:3, 3])
        ok = (z1 > 0.1) & (z2 > 0.1)
        if ok.sum() < 5:
            return 1e3, 1e3, abs(a_cur - a_kf)
        f = np.sqrt(np.mean(np.sum((p1[ok] - uv[ok]) ** 2, 1)))
        ft = np.sqrt(np.mean(np.sum((p2[ok] - uv[ok]) ** 2, 1)))
        return float(f), float(ft), float(abs(a_cur - a_kf))
