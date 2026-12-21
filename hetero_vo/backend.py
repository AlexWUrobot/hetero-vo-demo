"""CPU back-end of US12315187: turns converged seeds into scene points (LM refinement),
creates / marginalises keyframes and maintains the point cloud.

These steps are sequential, branchy and touch shared state -- a good fit for a CPU thread
that runs concurrently with the accelerator front-end.
"""
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import kernels as K
from .geometry import inv_T, transform


@dataclass
class Keyframe:
    id: int
    frame_id: int
    T_cw: np.ndarray
    a: float
    b: float
    pyr: list
    seeds: dict
    median_depth: float = 10.0
    depths: np.ndarray = field(default_factory=lambda: np.zeros(0))


@dataclass
class FrameResult:
    frame: object
    T_cw: np.ndarray
    a: float
    b: float
    seed_updates: list
    kf_metrics: tuple
    point_ids: np.ndarray = None      # ids of points used for tracking
    point_residuals: np.ndarray = None
    force_keyframe: bool = False


@dataclass
class Snapshot:
    ids: np.ndarray
    X: np.ndarray
    C: np.ndarray
    keyframes: list
    last_kf: object
    n_points: int


@dataclass
class PointCloud:
    """Everything ever triangulated: world points, exposure-normalised intensity, host keyframe id."""
    X: list = field(default_factory=list)
    I: list = field(default_factory=list)
    host: list = field(default_factory=list)

    def arrays(self):
        if not self.X:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
        return np.concatenate(self.X), np.concatenate(self.I), np.concatenate(self.host)


class CpuBackend:
    def __init__(self, cam, levels=4, window=5, kf_threshold=1.0, id_range=(1 / 80.0, 1 / 0.8),
                 conv_rel=0.08, max_active_points=4000):
        self.cam, self.levels, self.window = cam, levels, window
        self.kf_threshold, self.id_range, self.conv_rel = kf_threshold, id_range, conv_rel
        self.max_active_points = max_active_points
        self.lock = threading.Lock()
        self.active_kfs = []            # sliding window
        self.all_kfs = []               # history (pose + image) -- used by the localisation demo
        self.pts_X = np.zeros((0, 3))
        self.pts_C = np.zeros((0, levels))
        self.pts_host = np.zeros(0, int)
        self.pts_id = np.zeros(0, int)
        self.pts_bad = np.zeros(0, int)
        self._next_pid = 0
        self.cloud = PointCloud()
        self.timing = {"backend": 0.0}
        self.stats = {"seeds_converged": 0, "seeds_diverged": 0, "keyframes": 0, "marginalised": 0}
        self._q = queue.Queue(maxsize=4)
        self._thread = None
        self._error = None              # exception raised in the worker thread, re-raised in the caller
        self._next_kf = 0

    # ------------------------------------------------------------ threading
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                if self._error is None:      # after a failure, drain the queue without work
                    self.step(item)
            except BaseException as e:      # noqa: BLE001 -- surfaced to the caller by _raise_if_failed
                self._error = e
            finally:
                self._q.task_done()

    def _raise_if_failed(self):
        if self._error is not None:
            err, self._error = self._error, None
            raise RuntimeError("CPU back-end thread failed") from err

    def submit(self, res):
        self._raise_if_failed()
        if self._thread is None:
            self.step(res)
        else:
            self._q.put(res)

    def flush(self):
        if self._thread is not None:
            self._q.join()
        self._raise_if_failed()

    def stop(self):
        if self._thread is not None:
            self._q.put(None)
            self._thread.join()
            self._thread = None

    # ------------------------------------------------------------ shared-state access
    def snapshot(self):
        with self.lock:
            kfs = [Keyframe(k.id, k.frame_id, k.T_cw, k.a, k.b, k.pyr, {n: v.copy() for n, v in k.seeds.items()},
                            k.median_depth) for k in self.active_kfs]
            ids, X, C = self.pts_id, self.pts_X, self.pts_C
            if len(X) > self.max_active_points:  # newest points first
                n = self.max_active_points
                ids, X, C = ids[-n:], X[-n:], C[-n:]
            return Snapshot(ids.copy(), X.copy(), C.copy(), kfs, kfs[-1] if kfs else None, len(X))

    def cloud_arrays(self):
        """Thread-safe copy of the accumulated point cloud and the keyframe history."""
        with self.lock:
            X, I, host = self.cloud.arrays()
            return X, I, host, list(self.all_kfs)

    # ------------------------------------------------------------ main step
    def step(self, res):
        t0 = time.perf_counter()
        with self.lock:
            self._reject_outliers(res)
            self._apply_seed_updates(res)
            self._activate_seeds(res)
            if res.force_keyframe or self._want_keyframe(res):
                self._make_keyframe(res)
            self._marginalise(res)
        self.timing["backend"] += time.perf_counter() - t0

    def _kf(self, kid):
        for k in self.active_kfs:
            if k.id == kid:
                return k
        return None

    def _reject_outliers(self, res, thresh=15.0, max_bad=2):
        """Drop scene points whose photometric error stays high (occlusion / depth-edge points)."""
        if res.point_ids is None or len(self.pts_id) == 0:
            return
        r = res.point_residuals
        pos = np.searchsorted(self.pts_id, res.point_ids)
        ok = (pos < len(self.pts_id))
        ok[ok] = self.pts_id[pos[ok]] == res.point_ids[ok]
        pos, r = pos[ok], r[ok]
        vis = np.isfinite(r)
        bad = vis & (np.abs(r) > thresh)
        self.pts_bad[pos[bad]] += 1
        self.pts_bad[pos[vis & ~bad]] = np.maximum(self.pts_bad[pos[vis & ~bad]] - 1, 0)
        keep = self.pts_bad < max_bad
        if not keep.all():
            self.stats["outliers_removed"] = self.stats.get("outliers_removed", 0) + int((~keep).sum())
            self._keep_points(keep)

    def _keep_points(self, keep):
        self.pts_X, self.pts_C, self.pts_host = self.pts_X[keep], self.pts_C[keep], self.pts_host[keep]
        self.pts_id, self.pts_bad = self.pts_id[keep], self.pts_bad[keep]

    def _apply_seed_updates(self, res):
        for kid, idx, lo, hi, best, good, fail in res.seed_updates:
            kf = self._kf(kid)
            if kf is None:
                continue
            sd = kf.seeds
            live = sd["status"][idx] == 0
            idx, lo, hi, best, good, fail = idx[live], lo[live], hi[live], best[live], good[live], fail[live]
            sd["idmin"][idx], sd["idmax"][idx], sd["idbest"][idx] = lo, hi, best
            sd["nobs"][idx] += good
            sd["nfail"][idx] += fail
            sd["last_good"][idx] = good

    def _activate_seeds(self, res):
        """Seeds whose depth interval became short enough are refined (LM) and promoted."""
        for kf in self.active_kfs:
            sd = kf.seeds
            act = sd["status"] == 0
            dead = act & (sd["nfail"] >= 3)
            sd["status"][dead] = 2
            self.stats["seeds_diverged"] += int(dead.sum())
            width = sd["idmax"] - sd["idmin"]
            conv = act & ~dead & (sd["nobs"] >= 2) & sd["last_good"] & (width < self.conv_rel * sd["idbest"])
            idx = np.flatnonzero(conv)
            if idx.size == 0:
                continue
            idr, ok = self._lm_refine(kf, idx, res)
            sd["status"][idx[~ok]] = 2
            self.stats["seeds_diverged"] += int((~ok).sum())
            idx, idr = idx[ok], idr[ok]
            sd["status"][idx] = 1
            self.stats["seeds_converged"] += idx.size
            Xh = sd["ray"][idx] / idr[:, None]
            Xw = transform(inv_T(kf.T_cw), Xh)
            C = np.zeros((idx.size, self.levels))
            for l in range(self.levels):
                s = 2.0 ** l
                u = sd["uv"][idx, 0] / s
                v = sd["uv"][idx, 1] / s
                C[:, l] = (K.sample(kf.pyr[l], u, v) - kf.b) / np.exp(kf.a)
            self.pts_X = np.vstack([self.pts_X, Xw])
            self.pts_C = np.vstack([self.pts_C, C])
            self.pts_host = np.concatenate([self.pts_host, np.full(idx.size, kf.id)])
            self.pts_id = np.concatenate([self.pts_id, self._next_pid + np.arange(idx.size)])
            self.pts_bad = np.concatenate([self.pts_bad, np.zeros(idx.size, int)])
            self._next_pid += idx.size
            self.cloud.X.append(Xw)
            self.cloud.I.append(C[:, 0])   # exposure-normalised intensity
            self.cloud.host.append(np.full(idx.size, kf.id))
            kf.depths = np.concatenate([kf.depths, 1.0 / idr])
            kf.median_depth = float(np.median(kf.depths))

    def _lm_refine(self, kf, idx, res, iters=6):
        """Multi-view 1-D Levenberg-Marquardt on inverse depth.

        The photometric error of the seed's pattern is summed over the current frame and every
        other keyframe in the window (a light-weight stand-in for the patent's joint optimisation
        of depths and keyframe poses), which removes most of the single-view triangulation bias.
        """
        sd = kf.seeds
        ray, hp = sd["ray"][idx], sd["hp"][idx]
        cam = self.cam
        lo, hi = sd["idmin"][idx], sd["idmax"][idx]
        targets = [(res.T_cw, res.a, res.b, res.frame.pyr[0])]
        targets += [(k.T_cw, k.a, k.b, k.pyr[0]) for k in self.active_kfs if k.id != kf.id]
        cap = len(K.PATTERN) * 20.0 ** 2

        def cost(idv):
            tot = np.zeros(idx.size)
            nvis = np.zeros(idx.size)
            first = None
            for ti, (T_cw, a, b, img) in enumerate(targets):
                T_ch = T_cw @ inv_T(kf.T_cw)
                R, t = T_ch[:3, :3], T_ch[:3, 3]
                P = ray @ R.T + t[None] * idv[:, None]
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = cam.fx * P[:, 0] / P[:, 2] + cam.cx
                    v = cam.fy * P[:, 1] / P[:, 2] + cam.cy
                ok = (P[:, 2] > 1e-6) & np.isfinite(u) & np.isfinite(v)
                ok &= (u > 3) & (u < cam.width - 4) & (v > 3) & (v < cam.height - 4)
                u, v = np.where(ok, u, 0), np.where(ok, v, 0)
                cur = (K.sample(img, u[:, None] + K.PATTERN[:, 0], v[:, None] + K.PATTERN[:, 1]) - b) / np.exp(a)
                e = np.minimum(np.sum((cur - hp) ** 2, 1), cap)
                tot += np.where(ok, e, 0)
                nvis += ok
                if ti == 0:
                    first = ok
            return np.where(first, tot / np.maximum(nvis, 1), np.inf), nvis

        idv = sd["idbest"][idx].copy()
        lam = np.full(idx.size, 1e-2)
        e, nvis = cost(idv)
        for _ in range(iters):
            h = np.maximum(1e-3 * idv, 1e-5)
            ep, _ = cost(idv + h)
            em, _ = cost(idv - h)
            g = (ep - em) / (2 * h)
            H = np.maximum((ep - 2 * e + em) / (h * h), 1e-9)
            with np.errstate(invalid="ignore"):
                new = np.clip(idv - g / (H * (1 + lam)), lo - (hi - lo), hi + (hi - lo))
            new = np.where(np.isfinite(new), new, idv)
            en, nv = cost(new)
            better = en < e
            idv = np.where(better, new, idv)
            e = np.where(better, en, e)
            nvis = np.where(better, nv, nvis)
            lam = np.where(better, lam * 0.3, lam * 10)
        ok = np.isfinite(e) & (e < len(K.PATTERN) * 12.0 ** 2) & (idv > 0) & (idv >= lo - 0.5 * (hi - lo)) & (idv <= hi + 0.5 * (hi - lo))
        return idv, ok

    def _want_keyframe(self, res):
        if not self.active_kfs:
            return True
        f, ft, a = res.kf_metrics
        W = self.cam.width + self.cam.height
        score = f / (0.12 * W) + ft / (0.08 * W) + a / 0.4   # w_f*f + w_ft*f_t + w_a*a
        return score > self.kf_threshold

    def _make_keyframe(self, res):
        fr = res.frame
        uv = fr.seed_candidates
        n = len(uv)
        gx = K.sample(fr.grads[0][0], uv[:, 0], uv[:, 1])
        gy = K.sample(fr.grads[0][1], uv[:, 0], uv[:, 1])
        gn = np.maximum(np.hypot(gx, gy), 1e-6)
        hp = (K.sample(fr.pyr[0], uv[:, 0:1] + K.PATTERN[:, 0], uv[:, 1:2] + K.PATTERN[:, 1]) - res.b) / np.exp(res.a)
        md = self.active_kfs[-1].median_depth if self.active_kfs else 10.0
        seeds = dict(uv=uv, ray=self.cam.rays(uv), hp=hp, gdir=np.stack([gx / gn, gy / gn], 1),
                     idmin=np.full(n, self.id_range[0]), idmax=np.full(n, self.id_range[1]),
                     idbest=np.full(n, 1.0 / md), nobs=np.zeros(n, int), nfail=np.zeros(n, int),
                     status=np.zeros(n, np.int8), last_good=np.zeros(n, bool))
        kf = Keyframe(self._next_kf, fr.id, res.T_cw.copy(), res.a, res.b, fr.pyr, seeds, md)
        self._next_kf += 1
        self.active_kfs.append(kf)
        self.all_kfs.append(kf)
        self.stats["keyframes"] += 1

    def _marginalise(self, res):
        """Keep <= window keyframes; drop ones with <5% of their points visible, else the oldest."""
        if len(self.active_kfs) <= self.window:
            return
        drop = None
        for kf in self.active_kfs[:-2]:
            m = self.pts_host == kf.id
            if m.sum() < 20:
                continue
            uv, Z = self.cam.project(transform(res.T_cw, self.pts_X[m]))
            if np.mean((Z > 0.1) & self.cam.inside(uv, 0)) < 0.05:
                drop = kf
                break
        drop = drop or self.active_kfs[0]
        self.active_kfs.remove(drop)
        self._keep_points(self.pts_host != drop.id)
        drop.seeds = {}  # free seed memory; pose + pyramid kept in all_kfs history
        self.stats["marginalised"] += 1
