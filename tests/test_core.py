"""Fast unit tests (run with: python -m pytest -q)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hetero_vo import kernels as K  # noqa: E402
from hetero_vo.camera import PinholeCamera  # noqa: E402
from hetero_vo.geometry import camera_extrinsic, inv_T, planar_T, se3_exp, se3_log, transform  # noqa: E402
from hetero_vo.localization import PoseFilter, PriorMap, align_clouds, icp_point_to_plane  # noqa: E402
from hetero_vo.navigation import GuidanceMonitor, SafeArea, plan_safe_stop  # noqa: E402
from hetero_vo.scene import Renderer, build_street_scene, sample_prior_map  # noqa: E402
from hetero_vo.vo import HeterogeneousVO  # noqa: E402


def test_se3_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        xi = rng.normal(0, 0.5, 6)
        assert np.allclose(se3_log(se3_exp(xi)), xi, atol=1e-8)


def test_seed_selection_and_pyramid():
    img = (np.random.default_rng(0).random((96, 128)) * 255).astype(np.float32)
    pyr = K.build_pyramid(img, 4)
    assert [p.shape for p in pyr] == [(96, 128), (48, 64), (24, 32), (12, 16)]
    seeds = K.select_seeds(img, *K.gradients(img), block=8)
    assert len(seeds) > 50 and seeds[:, 0].max() < 128 and seeds[:, 1].max() < 96


def test_guidance_monitor_and_safe_stop():
    m = GuidanceMonitor(timeout=0.3)
    m.message(0.0)
    assert not m.check(0.2)
    assert m.check(0.5)
    area, route = plan_safe_stop(np.array([10.0, 0.0]), 0.0, [SafeArea("a", 15, -3), SafeArea("b", 40, -3)])
    assert area.name == "b" and np.allclose(route.xy[-1], [40, -3], atol=0.3)


def test_icp_recovers_offset():
    quads = build_street_scene(seed=1, length=60)
    P, N = sample_prior_map(quads, spacing=0.25)
    prior = PriorMap(P, N)
    rng = np.random.default_rng(0)
    sel = (np.abs(P[:, 0] - 25) < 15) & (P[:, 2] > 0.2)
    src = P[sel][rng.choice(sel.sum(), 4000, replace=False)]
    T_true = planar_T(1.5, -1.0, np.deg2rad(3))
    src_local = transform(inv_T(T_true), src)
    T, info = icp_point_to_plane(src_local, prior, np.eye(4))
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.05 and info["fitness"] > 0.9


def test_align_clouds():
    rng = np.random.default_rng(1)
    A = rng.random((2000, 3)) * [20, 10, 5]
    T = planar_T(0.3, -0.2, 0.02)
    B = transform(inv_T(T), A)
    Te, n = align_clouds(B, A)
    assert np.allclose(Te, T, atol=1e-3) and n > 1000


def test_pose_filter_update_pulls_to_measurement():
    f = PoseFilter(2.0, -1.0, 0.1)
    f.update([0.0, 0.0, 0.0])
    assert np.hypot(*f.x[:2]) < 0.05


def test_vo_tracks_short_sequence():
    """Bootstrap 12 frames from known poses, then 15 frames of pure visual tracking."""
    cam = PinholeCamera()
    renderer = Renderer(cam, build_street_scene(seed=0, length=40))
    T_vc = camera_extrinsic()
    vo = HeterogeneousVO(cam, async_backend=True)
    rng = np.random.default_rng(0)
    for k in range(27):
        T_wc = planar_T(0.4 * k, 0.0, 0.0) @ T_vc
        img, _ = renderer.render(T_wc, rng=rng)
        T_cw, mode = vo.process(img, k, T_cw_external=inv_T(T_wc) if k < 12 else None)
    vo.finish()
    assert mode == "visual"
    err = np.linalg.norm(inv_T(T_cw)[:3, 3] - T_wc[:3, 3])
    assert err < 0.1, err
    t = vo.timing_report()
    assert t["frames"] == 27 and t["cpu_backend_s"] > 0


def test_backend_thread_error_is_reported_not_hung():
    """A crash in the CPU worker must surface in the caller instead of dead-locking flush()."""
    import pytest
    from hetero_vo.backend import CpuBackend

    be = CpuBackend(PinholeCamera())
    be.step = lambda res: (_ for _ in ()).throw(ValueError("boom"))
    be.start()
    be.submit(object())
    with pytest.raises(RuntimeError, match="back-end thread failed"):
        be.flush()
    be.stop()


def test_write_ply_roundtrip(tmp_path):
    from hetero_vo.io_utils import write_ply

    X = np.array([[0.0, 1.0, 2.0], [3.5, -4.25, 5.0]])
    p = tmp_path / "c.ply"
    write_ply(p, X, np.array([10.0, 300.0]))
    lines = p.read_text().splitlines()
    assert "element vertex 2" in lines and lines[-1].split()[3:] == ["255"] * 3
    body = np.loadtxt(lines[lines.index("end_header") + 1:])
    assert np.allclose(body[:, :3], X, atol=1e-4)
