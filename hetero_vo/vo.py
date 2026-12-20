"""Heterogeneous multi-threaded visual odometry (illustrating US12315187B2).

    camera frame ──► [ACCELERATOR stream, caller thread]                [CPU thread]
                     decode · pyramid · gradients · seed selection
                     coarse-to-fine frame tracking  ─► refined pose ─┐
                     epipolar seed tracking          ─► seed updates ├─► queue ─► LM seed->scene point
                     keyframe metrics (f, f_t, a)    ───────────────┘            keyframe create / marginalise
                                ▲                                                point cloud
                                └──────────── map snapshot (lock) ◄─────────────┘

The accelerator stream never waits for the CPU work of the previous frame (async mode), so
the two halves overlap -- the latency argument of the patent.
"""
import time

import numpy as np

from .backend import CpuBackend, FrameResult
from .frontend import AcceleratorFrontend
from .geometry import inv_T, se3_exp, se3_log


class HeterogeneousVO:
    def __init__(self, cam, levels=4, window=5, async_backend=True, min_points=150, good_rms=0.0):
        self.cam = cam
        self.frontend = AcceleratorFrontend(cam, levels)
        self.backend = CpuBackend(cam, levels, window)
        self.min_points = min_points
        self.good_rms = good_rms
        self.async_backend = async_backend
        if async_backend:
            self.backend.start()
        self.T_hist = []     # T_cw per frame
        self.a, self.b = 0.0, 0.0
        self.last_info = {}
        self.wall = 0.0
        self.n_frames = 0

    def predict(self):
        if len(self.T_hist) >= 2:
            V = self.T_hist[-1] @ inv_T(self.T_hist[-2])   # constant-velocity motion model
            return V @ self.T_hist[-1]
        return self.T_hist[-1].copy() if self.T_hist else np.eye(4)

    def hypotheses(self):
        """Pose-prior candidates: constant velocity, constant translation-only velocity,
        half velocity and no motion.  The tracker keeps the one with the lowest final error."""
        if len(self.T_hist) < 2:
            return [self.predict()]
        T1, T0 = self.T_hist[-1], self.T_hist[-2]
        V = T1 @ inv_T(T0)
        Vt = np.eye(4)
        Vt[:3, 3] = V[:3, 3]
        Vh = se3_exp(0.5 * se3_log(V))
        return [V @ T1, Vt @ T1, Vh @ T1, T1.copy()]

    def _track(self, frame, snap):
        best = None
        for T0 in self.hypotheses():
            T, a, b, info = self.frontend.track_frame(frame, snap.X, snap.C, T0, self.a, self.b)
            if best is None or info[0][0] < best[3][0][0]:
                best = (T, a, b, info)
            if info[0][0] < self.good_rms:     # good enough -> skip remaining hypotheses
                break
        return best

    def process(self, raw, frame_id, T_cw_external=None, exposure=None):
        """Process one frame.  If T_cw_external is given (guidance / wheel-odometry bootstrap),
        it is used as the pose; otherwise the pose comes from direct visual tracking.
        `exposure` is the relative exposure/gain reported by the camera driver (if known)."""
        t0 = time.perf_counter()
        if exposure is not None:
            self.a, self.b = float(np.log(exposure)), 0.0
        fe = self.frontend
        frame = fe.preprocess(raw, frame_id)
        snap = self.backend.snapshot()
        mode = "external"
        if T_cw_external is not None:
            T = T_cw_external
        elif snap.n_points >= self.min_points:
            T, self.a, self.b, self.last_info = self._track(frame, snap)
            mode = "visual"
        else:
            T, mode = self.predict(), "motion-model"
        updates = fe.track_seeds(frame, snap.keyframes, T, self.a, self.b)
        if snap.last_kf is not None:
            metrics = fe.keyframe_metrics(snap.last_kf.T_cw, snap.last_kf.a, T, self.a, snap.last_kf.median_depth)
        else:
            metrics = (0.0, 0.0, 0.0)
        pids = pres = None
        if mode == "visual":
            pids, pres = snap.ids, self.last_info.get("residuals")
        self.backend.submit(FrameResult(frame, T.copy(), self.a, self.b, updates, metrics, pids, pres))
        self.T_hist.append(T.copy())
        self.wall += time.perf_counter() - t0
        self.n_frames += 1
        return T, mode

    def finish(self):
        t0 = time.perf_counter()
        self.backend.flush()
        self.backend.stop()
        self.wall += time.perf_counter() - t0

    def timing_report(self):
        fe = self.frontend.timing
        be = self.backend.timing["backend"]
        acc = sum(fe.values())
        return {
            "frames": self.n_frames,
            "accelerator_stream_s": acc,
            "cpu_backend_s": be,
            "serial_sum_s": acc + be,
            "pipeline_wall_s": self.wall,
            **{f"acc.{k}_s": v for k, v in fe.items()},
        }
