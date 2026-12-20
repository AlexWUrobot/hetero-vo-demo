#!/usr/bin/env python3
"""Demo 2 -- US12062202B2: visual localisation against a prior map.

Two cameras (front + front-left) each run the heterogeneous VO of demo 1 in a local odometry
frame whose placement in the map is unknown (only a coarse, metres-off GNSS fix is available).
Periodically the per-camera point clouds are bundled into one global point cloud, which is
mapped onto the prior (HD) map with point-to-plane ICP seeded by the current pose estimate.
A Kalman filter fuses VO motion with these map-matching observations.

    python demos/demo_visual_localization.py      # writes outputs/demo2_*
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hetero_vo.camera import PinholeCamera  # noqa: E402
from hetero_vo.geometry import camera_extrinsic, inv_T, planar_T, wrap_angle  # noqa: E402
from hetero_vo.localization import (PoseFilter, PriorMap, bundle_point_clouds,  # noqa: E402
                                    icp_point_to_plane, planar_pose, voxel_downsample)
from hetero_vo.navigation import PurePursuit, cruise_route, step_vehicle  # noqa: E402
from hetero_vo.scene import Renderer, build_street_scene, sample_prior_map  # noqa: E402
from hetero_vo.vo import HeterogeneousVO  # noqa: E402

CAMERAS = {"front": 0.0, "front-left": 55.0}   # yaw of each camera on the vehicle [deg]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=110)
    ap.add_argument("--bootstrap", type=int, default=10, help="frames initialised from wheel odometry")
    ap.add_argument("--match-every", type=int, default=10, help="map-matching period [frames]")
    ap.add_argument("--window", type=int, default=20, help="keyframes from the last N frames form the local cloud")
    ap.add_argument("--gnss-error", type=float, nargs=3, default=[2.0, -1.5, 4.0],
                    help="error of the initial GNSS fix: dx[m] dy[m] dyaw[deg]")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "outputs"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dt = 0.1
    cam = PinholeCamera()
    quads = build_street_scene(seed=args.seed)
    renderer = Renderer(cam, quads)
    rng = np.random.default_rng(args.seed + 7)
    prior = PriorMap(*sample_prior_map(quads, spacing=0.25, rng=rng, noise=0.02))
    print(f"prior map: {len(prior.P)} points")

    T_vc = {n: camera_extrinsic(yaw_deg=y) for n, y in CAMERAS.items()}
    vos = {n: HeterogeneousVO(cam) for n in CAMERAS}
    ctrl, route = PurePursuit(v_cruise=4.0), cruise_route()

    # ground truth start pose in the map is (0, 0, 0); the odometry frame == vehicle start frame
    x, y, yaw = 0.0, 0.0, 0.0
    T_map_odom_true = planar_T(x, y, yaw)
    gx, gy, gyaw = args.gnss_error
    T_map_odom_gnss = planar_T(x + gx, y + gy, yaw + np.deg2rad(gyaw))   # coarse initial fix
    filt = PoseFilter(*planar_pose(T_map_odom_gnss))
    T_map_odom_est = T_map_odom_gnss.copy()

    log, matches = [], []
    prev_odom_v = None
    t_render = 0.0
    for k in range(args.frames):
        T_mv_true = planar_T(x, y, yaw)
        T_odom_v_true = inv_T(T_map_odom_true) @ T_mv_true
        exposure = 1.0 + 0.08 * np.sin(0.7 * k * dt)
        poses = {}
        for name, vo in vos.items():
            t0 = time.perf_counter()
            raw, _ = renderer.render(T_mv_true @ T_vc[name], gain=exposure, rng=rng)
            t_render += time.perf_counter() - t0
            ext = inv_T(T_odom_v_true @ T_vc[name]) if k < args.bootstrap else None   # wheel-odom bootstrap
            T_cw, _ = vo.process(raw, k, T_cw_external=ext, exposure=exposure)
            poses[name] = inv_T(T_cw) @ inv_T(T_vc[name])      # odom <- vehicle
        T_odom_v = poses["front"]
        if k % 10 == 0:
            drift = {n: round(float(np.linalg.norm(P[:3, 3] - T_odom_v_true[:3, 3])), 3) for n, P in poses.items()}
            print(f"[frame {k:3d}] per-camera VO drift [m]: {drift}")

        # ---- Kalman prediction with the VO increment
        if prev_odom_v is not None:
            d = inv_T(prev_odom_v) @ T_odom_v
            filt.predict(d[0, 3], d[1, 3], np.arctan2(d[1, 0], d[0, 0]))
        prev_odom_v = T_odom_v

        # ---- periodic map matching
        if k >= 2 * args.bootstrap and k % args.match_every == 0:
            clouds = []
            for name, vo in vos.items():
                be = vo.backend
                X, I, host, all_kfs = be.cloud_arrays()
                recent = {kf.id for kf in all_kfs if kf.frame_id >= k - args.window}
                m = np.isin(host, list(recent))
                kfs = [(kf.T_cw, kf.pyr[0], kf.a) for kf in all_kfs if kf.id in recent]
                clouds.append(dict(X=X[m], I=I[m], kfs=kfs))
            Xg, bstats = bundle_point_clouds(clouds, cam)
            Xg = voxel_downsample(Xg, 0.15)
            # initial pose estimate for the matching = current filter estimate (claim: "re-map
            # the global point cloud onto the prior map using the initial pose estimate")
            T_init = filt.T() @ inv_T(T_odom_v)
            T_icp, info = icp_point_to_plane(Xg, prior, T_init)
            accepted = info["fitness"] > 0.5 and info["rmse"] < 0.15
            z = planar_pose(T_icp @ T_odom_v)
            if accepted:
                T_map_odom_est = T_icp
                filt.update(z)
            meas_err = float(np.hypot(*(z[:2] - planar_pose(T_mv_true)[:2])))
            ex_, ey_ = (z[:2] - planar_pose(T_mv_true)[:2])
            matches.append(dict(k=k, accepted=accepted, measurement_error_m=meas_err, **info, **bstats))
            print(f"[frame {k:3d}] global cloud {bstats['input_points']:5d} -> {bstats['global_points']:5d} pts "
                  f"(merged {bstats['duplicates_merged']}, rejected {bstats['photometric_rejected']}), "
                  f"ICP fitness={info['fitness']:.2f} rmse={info['rmse']:.3f} {'OK' if accepted else 'rejected'} "
                  f"(match error {meas_err:.3f} m, dx={ex_:+.3f} dy={ey_:+.3f})")

        true_p = planar_pose(T_mv_true)
        vo_gnss = planar_pose(T_map_odom_gnss @ T_odom_v)
        loc = filt.x.copy()
        log.append(dict(k=k, true=true_p.tolist(), vo_gnss=vo_gnss.tolist(), localized=loc.tolist()))

        v, w = ctrl.command(route, x, y, yaw)
        x, y, yaw = step_vehicle(x, y, yaw, v, w, dt)

    for vo in vos.values():
        vo.finish()

    true = np.array([r["true"] for r in log])
    vg = np.array([r["vo_gnss"] for r in log])
    lc = np.array([r["localized"] for r in log])
    e_vg = np.hypot(*(vg[:, :2] - true[:, :2]).T)
    e_lc = np.hypot(*(lc[:, :2] - true[:, :2]).T)
    first = next((m["k"] for m in matches if m["accepted"]), None)
    after = slice(first, None) if first is not None else slice(len(log), None)
    summary = {
        "initial_gnss_error": {"dx_m": gx, "dy_m": gy, "dyaw_deg": gyaw},
        "map_matches": len(matches),
        "map_matches_accepted": int(sum(m["accepted"] for m in matches)),
        "final_error_vo_plus_gnss_m": float(e_vg[-1]),
        "final_error_localized_m": float(e_lc[-1]),
        "mean_error_after_first_match": {"vo_plus_gnss_m": float(e_vg[after].mean()) if first else None,
                                         "localized_m": float(e_lc[after].mean()) if first else None},
        "final_yaw_error_deg": {"vo_plus_gnss": float(np.rad2deg(abs(wrap_angle(vg[-1, 2] - true[-1, 2])))),
                                "localized": float(np.rad2deg(abs(wrap_angle(lc[-1, 2] - true[-1, 2]))))},
        "matches": matches,
        "timing": {n: vo.timing_report() for n, vo in vos.items()},
        "render_s": t_render,
    }
    print(json.dumps({k: v for k, v in summary.items() if k not in ("matches", "timing")}, indent=2))
    with open(os.path.join(args.out, "demo2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    plot(args.out, true, vg, lc, e_vg, e_lc, matches, prior, vos, T_map_odom_est)


def plot(out, true, vg, lc, e_vg, e_lc, matches, prior, vos, T_map_odom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from hetero_vo.geometry import transform

    fig, ax = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1]})
    xmax = true[:, 0].max() + 20
    P = prior.P
    s = (P[:, 2] > 0.3) & (P[:, 0] > -5) & (P[:, 0] < xmax) & (np.abs(P[:, 1]) < 15)
    ax[0].scatter(P[s, 0], P[s, 1], s=0.2, c="0.8", label="prior map (above ground)")
    colors = {"front": "tab:orange", "front-left": "tab:purple"}
    for name, vo in vos.items():
        X, _, _, _ = vo.backend.cloud_arrays()
        Xm = transform(T_map_odom, X)
        s = (Xm[:, 2] > 0.3) & (Xm[:, 0] < xmax) & (np.abs(Xm[:, 1]) < 15)
        ax[0].scatter(Xm[s, 0], Xm[s, 1], s=0.3, c=colors[name], alpha=0.5, label=f"VO cloud: {name} camera (aligned)")
    ax[0].plot(true[:, 0], true[:, 1], "k-", lw=2, label="true trajectory")
    ax[0].plot(vg[:, 0], vg[:, 1], "r--", lw=1.5, label="VO placed with initial GNSS fix")
    ax[0].plot(lc[:, 0], lc[:, 1], "g-", lw=1.5, label="localised against prior map")
    for m in matches:
        if m["accepted"]:
            ax[0].plot(lc[m["k"], 0], lc[m["k"], 1], "g^", ms=6)
    ax[0].set_aspect("equal")
    ax[0].set_xlim(-5, xmax)
    ax[0].set_ylim(-13, 13)
    ax[0].legend(loc="upper left", fontsize=7, ncol=2, markerscale=6)
    ax[0].set_title("US12062202B2 demo: global VO point cloud mapped onto a prior map")
    ax[0].set_xlabel("x [m]")
    ax[0].set_ylabel("y [m]")
    ax[1].plot(e_vg, "r--", label="VO + initial GNSS fix")
    ax[1].plot(e_lc, "g-", label="localised (map matching + Kalman filter)")
    for m in matches:
        ax[1].axvline(m["k"], color="g" if m["accepted"] else "r", alpha=0.2)
    ax[1].set_xlabel("frame")
    ax[1].set_ylabel("position error [m]")
    ax[1].set_yscale("log")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "demo2_localization.png"), dpi=130)


if __name__ == "__main__":
    main()
