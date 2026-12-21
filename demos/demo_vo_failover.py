#!/usr/bin/env python3
"""Demo 1 -- US12315187B2: heterogeneous multi-threaded visual odometry as a fail-over.

A simulated vehicle drives down a street using GNSS / HD-map guidance.  At t = --fail-at the
guidance link drops.  The on-board computer detects the failure (heart-beat watchdog), keeps
localising with the camera only (accelerator front-end + CPU back-end VO), plans a path to the
nearest safe pull-over bay and brings the vehicle to a stop there.

    python demos/demo_vo_failover.py            # writes outputs/demo1_*
    python demos/demo_vo_failover.py --sync     # same, with the CPU back-end run serially
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hetero_vo.camera import PinholeCamera  # noqa: E402
from hetero_vo.geometry import camera_extrinsic, inv_T, planar_T, transform, yaw_of  # noqa: E402
from hetero_vo.io_utils import write_ply  # noqa: E402
from hetero_vo.navigation import (GuidanceMonitor, PurePursuit, SafeArea, cruise_route,  # noqa: E402
                                  plan_safe_stop, step_vehicle)
from hetero_vo.scene import Renderer, build_street_scene  # noqa: E402
from hetero_vo.vo import HeterogeneousVO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail-at", type=float, default=3.0, help="guidance outage time [s]")
    ap.add_argument("--max-frames", type=int, default=220)
    ap.add_argument("--sync", action="store_true", help="run the CPU back-end serially (no overlap)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "outputs"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dt = 0.1
    areas = [SafeArea("bay-A", 40.0, -3.2), SafeArea("bay-B", 85.0, -3.2)]
    cam = PinholeCamera()
    renderer = Renderer(cam, build_street_scene(seed=args.seed, safe_areas=areas))
    T_vc = camera_extrinsic()
    vo = HeterogeneousVO(cam, async_backend=not args.sync)
    monitor = GuidanceMonitor(timeout=0.3)
    ctrl = PurePursuit(v_cruise=4.0)
    route, stop_route, area = cruise_route(), None, None
    rng = np.random.default_rng(args.seed + 1)

    x, y, yaw = 0.0, 0.0, 0.0
    log = []
    t_render = 0.0
    stopped_for = 0
    snapshot = None
    for k in range(args.max_frames):
        t = k * dt
        T_wv_true = planar_T(x, y, yaw)
        T_wc_true = T_wv_true @ T_vc
        exposure = 1.0 + 0.1 * np.sin(t)              # auto-exposure changes; reported by driver
        t0 = time.perf_counter()
        raw, _ = renderer.render(T_wc_true, gain=exposure, rng=rng)
        t_render += time.perf_counter() - t0

        guidance_ok = t < args.fail_at
        if guidance_ok:
            monitor.message(t)
        failed = monitor.check(t)

        # ---- localisation: guidance while available, visual odometry afterwards
        T_cw_ext = inv_T(T_wc_true) if not failed else None
        T_cw, mode = vo.process(raw, k, T_cw_external=T_cw_ext, exposure=exposure)
        T_wv_est = inv_T(T_cw) @ inv_T(T_vc)
        ex, ey, eyaw = T_wv_est[0, 3], T_wv_est[1, 3], yaw_of(T_wv_est)

        # ---- planning / control on the *estimated* pose
        if failed and stop_route is None:
            area, stop_route = plan_safe_stop(np.array([ex, ey]), eyaw, areas)
            print(f"[t={t:5.1f}s] guidance lost -> visual odometry; heading to {area.name} at x={area.x:.0f} m")
        if stop_route is not None:
            v, w = ctrl.command(stop_route, ex, ey, eyaw, stop_at_end=True)
        else:
            v, w = ctrl.command(route, ex, ey, eyaw)
        if failed and snapshot is None and stop_route is not None and log and log[-1]["t"] >= args.fail_at + 2.0:
            snapshot = (raw.copy(), T_cw.copy(), vo.backend.snapshot().X)
        log.append(dict(t=t, k=k, mode=mode, failed=failed, true=[x, y, yaw], est=[ex, ey, eyaw], v=v,
                        n_points=int(len(vo.backend.pts_X))))
        if k % 10 == 0:
            err = np.hypot(ex - x, ey - y)
            print(f"[t={t:5.1f}s] mode={mode:12s} v={v:4.2f} m/s  pos err={err:6.3f} m  "
                  f"active pts={len(vo.backend.pts_X):5d}  kfs={vo.backend.stats['keyframes']}")
        if stop_route is not None and v < 0.05:
            stopped_for += 1
            if stopped_for >= 5:
                break
        x, y, yaw = step_vehicle(x, y, yaw, v, w, dt)

    vo.finish()
    timing = vo.timing_report()
    timing["render_s"] = t_render

    # ------------------------------------------------------------------ results
    true = np.array([r["true"] for r in log])
    est = np.array([r["est"] for r in log])
    fail_idx = next((i for i, r in enumerate(log) if r["failed"]), len(log))
    err = np.hypot(true[:, 0] - est[:, 0], true[:, 1] - est[:, 1])
    in_area = area is not None and abs(true[-1, 0] - area.x) < area.length / 2 and abs(true[-1, 1] - area.y) < area.width / 2
    vo_dist = float(np.sum(np.hypot(*np.diff(true[fail_idx:, :2], axis=0).T))) if fail_idx < len(log) else 0.0
    summary = {
        "guidance_lost_at_s": log[fail_idx]["t"] if fail_idx < len(log) else None,
        "distance_on_visual_odometry_m": vo_dist,
        "final_position_error_m": float(err[-1]),
        "max_position_error_m": float(err[fail_idx:].max()) if fail_idx < len(log) else 0.0,
        "drift_percent": float(100 * err[-1] / max(vo_dist, 1e-6)),
        "target_area": area.name if area else None,
        "stopped_inside_safe_area": bool(in_area),
        "final_true_pose": true[-1].tolist(),
        "vo_stats": vo.backend.stats,
        "timing": timing,
    }
    print(json.dumps(summary, indent=2, default=float))
    with open(os.path.join(args.out, "demo1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    X, I, _, _ = vo.backend.cloud_arrays()
    write_ply(os.path.join(args.out, "demo1_pointcloud.ply"), X, I)
    plot(args.out, log, true, est, err, fail_idx, areas, area, X, cam, vo, snapshot)


def plot(out, log, true, est, err, fail_idx, areas, area, X, cam, vo, snapshot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1]})
    xmax = true[:, 0].max() + 15
    sel = (np.abs(X[:, 1]) < 16) & (X[:, 2] > 0.3) & (X[:, 0] < xmax)
    ax[0].scatter(X[sel, 0], X[sel, 1], s=0.3, c="0.6", label="VO point cloud, above ground (CPU back-end)")
    for a in areas:
        if a.x - a.length / 2 > xmax:
            continue
        ax[0].add_patch(Rectangle((a.x - a.length / 2, a.y - a.width / 2), a.length, a.width,
                                  color="tab:green", alpha=0.3 if a is area else 0.12))
        ax[0].text(a.x, a.y - 2.2, a.name, ha="center", color="tab:green")
    ax[0].plot(true[:, 0], true[:, 1], "k-", lw=2, label="true trajectory")
    ax[0].plot(est[:fail_idx, 0], est[:fail_idx, 1], "b-", lw=1.5, label="GNSS / map guidance")
    ax[0].plot(est[fail_idx:, 0], est[fail_idx:, 1], "r--", lw=1.5, label="visual odometry (after failure)")
    if fail_idx < len(log):
        ax[0].plot(*true[fail_idx, :2], "rx", ms=12, mew=3, label="guidance failure detected")
    ax[0].plot(*true[-1, :2], "ko", ms=8, label="vehicle stopped")
    ax[0].set_aspect("equal")
    ax[0].set_xlim(-5, xmax)
    ax[0].set_ylim(-12, 12)
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[0].legend(loc="upper left", fontsize=8, ncol=2)
    ax[0].set_title("US12315187B2 demo: guidance outage -> heterogeneous VO -> safe stop")
    tt = np.array([r["t"] for r in log])
    ax[1].plot(tt, err * 100, "r-")
    if fail_idx < len(log):
        ax[1].axvline(tt[fail_idx], color="k", ls=":", label="guidance lost")
    ax[1].set_xlabel("time [s]")
    ax[1].set_ylabel("position error [cm]")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "demo1_trajectory.png"), dpi=130)

    # camera view ~2 s after the outage with the active scene points (colour = depth)
    if snapshot is None:
        return
    raw, T_cw, Xa = snapshot
    img = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    uv, Z = cam.project(transform(T_cw, Xa))
    ok = (Z > 0.3) & cam.inside(uv, 0)
    if not ok.any():
        return
    cols = cv2.applyColorMap(np.clip(255 - Z[ok] * 10, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)
    for (u, v), c in zip(uv[ok], cols[:, 0]):
        cv2.circle(img, (int(u), int(v)), 2, tuple(int(q) for q in c), -1)
    cv2.putText(img, "visual odometry: tracked scene points (colour = depth)", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, "demo1_camera_points.png"), img)


if __name__ == "__main__":
    main()
