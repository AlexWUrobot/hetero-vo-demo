"""Procedural textured street scene + a numpy ray-caster.

The renderer stands in for a real camera.  It also returns a ground-truth depth map
(for evaluation only) and can sample the geometry into a "prior map" point cloud, which
plays the role of the pre-built HD map used by US12062202.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .kernels import sample


def make_texture(h, w, rng, lo=30, hi=225):
    img = np.zeros((h, w), np.float32)
    for s, wt in [(1, 0.6), (2, 0.8), (4, 1.0), (8, 1.0), (24, 0.8)]:
        small = rng.random((max(2, h // s), max(2, w // s))).astype(np.float32)
        img += wt * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    img = (img - img.min()) / (np.ptp(img) + 1e-6)
    return (lo + (hi - lo) * img).astype(np.float32)


@dataclass
class Quad:
    origin: np.ndarray       # corner in world
    u: np.ndarray            # unit axis 1
    v: np.ndarray            # unit axis 2
    su: float                # extent along u (m)
    sv: float                # extent along v (m)
    shade: float = 1.0
    ppm: float = 24.0        # texture pixels per metre
    tex_levels: list = field(default_factory=list)

    @property
    def normal(self):
        n = np.cross(self.u, self.v)
        return n / np.linalg.norm(n)


def _quad(o, u, v, su, sv, rng, shade=1.0, ppm=24.0, lo=30, hi=225):
    q = Quad(np.asarray(o, float), np.asarray(u, float), np.asarray(v, float), su, sv, shade, ppm)
    tex = make_texture(int(sv * ppm) + 2, int(su * ppm) + 2, rng, lo, hi)
    q.tex_levels = [tex]
    for _ in range(5):
        if min(q.tex_levels[-1].shape) < 8:
            break
        q.tex_levels.append(cv2.pyrDown(q.tex_levels[-1]))
    return q


def box(cx, cy, sx, sy, sz, rng, shade=1.0):
    """Axis-aligned box resting on the ground (4 sides + top)."""
    x0, y0 = cx - sx / 2, cy - sy / 2
    X, Y, Z = np.eye(3)
    return [
        _quad([x0, y0, 0], X, Z, sx, sz, rng, shade),            # -Y face
        _quad([x0 + sx, y0 + sy, 0], -X, Z, sx, sz, rng, shade),  # +Y face
        _quad([x0, y0 + sy, 0], -Y, Z, sy, sz, rng, shade),      # -X face
        _quad([x0 + sx, y0, 0], Y, Z, sy, sz, rng, shade),       # +X face
        _quad([x0, y0, sz], X, Y, sx, sy, rng, shade * 1.1),     # top
    ]


def build_street_scene(seed=0, length=140.0, safe_areas=()):
    """Street along +X: textured road, stepped building facades on both sides, parked boxes.
    `safe_areas` (navigation.SafeArea) are painted on the road and kept free of parked boxes."""
    rng = np.random.default_rng(seed)
    X, Y, Z = np.eye(3)
    quads = [_quad([-15, -25, 0], X, Y, length + 30, 50, rng, 0.8, ppm=16, lo=40, hi=170)]
    for side in (+1, -1):
        x = -10.0
        while x < length + 10:
            seg = rng.uniform(6, 14)
            off = side * rng.uniform(7.0, 10.0)
            hgt = rng.uniform(6, 11)
            sh = rng.uniform(0.75, 1.15)
            # facade facing the road
            if side > 0:
                quads.append(_quad([x + seg, off, 0], -X, Z, seg, hgt, rng, sh))
            else:
                quads.append(_quad([x, off, 0], X, Z, seg, hgt, rng, sh))
            # side walls (give structure along X -> ICP is well constrained)
            far = side * 14.0
            a, b = sorted([off, far])
            for xe in (x, x + seg):
                quads.append(_quad([xe, a, 0], Y, Z, b - a, hgt, rng, sh * 0.9))
            x += seg + rng.uniform(0.0, 3.0)
    # parked "cars" / kiosks / bollards on the kerb
    for xc in np.arange(8, length, 11.0):
        side = rng.choice([-1, 1])
        bx, by = xc + rng.uniform(-2, 2), side * rng.uniform(4.8, 5.8)
        sx, sy, sz, sh = rng.uniform(2.0, 4.2), rng.uniform(1.4, 1.9), rng.uniform(1.2, 2.2), rng.uniform(0.7, 1.2)
        if any(abs(bx - a.x) < a.length / 2 + sx / 2 + 3 and np.sign(by) == np.sign(a.y) for a in safe_areas):
            continue
        quads += box(bx, by, sx, sy, sz, rng, sh)
    for a in safe_areas:  # bright painted pull-over bay
        quads.append(_quad([a.x - a.length / 2, a.y - a.width / 2, 0.01], X, Y, a.length, a.width, rng,
                           1.0, ppm=16, lo=150, hi=230))
    return quads


class Renderer:
    def __init__(self, cam, quads, sky=205.0):
        self.cam, self.quads, self.sky = cam, quads, sky
        u, v = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
        self.rays = np.stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones_like(u, float)], -1).reshape(-1, 3)

    def render(self, T_wc, gain=1.0, bias=0.0, noise=1.0, rng=None):
        """Return (8-bit grey image, ground-truth depth [m])."""
        cam = self.cam
        o = T_wc[:3, 3]
        d = self.rays @ T_wc[:3, :3].T        # z_cam = 1 -> ray parameter == depth
        n_pix = d.shape[0]
        best_t = np.full(n_pix, np.inf)
        best_q = np.full(n_pix, -1, np.int32)
        best_a = np.zeros(n_pix)
        best_b = np.zeros(n_pix)
        R_cw, t_cw = T_wc[:3, :3].T, -T_wc[:3, :3].T @ o
        for qi, q in enumerate(self.quads):
            corners = np.array([q.origin, q.origin + q.su * q.u, q.origin + q.sv * q.v, q.origin + q.su * q.u + q.sv * q.v])
            zc = corners @ R_cw[2] + t_cw[2]
            if np.all(zc < 0.05):          # behind the camera -> cull
                continue
            n = q.normal
            den = d @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((q.origin - o) @ n) / den
            m = (t > 0.05) & (t < best_t) & (np.abs(den) > 1e-6)
            if not m.any():
                continue
            hit = o + t[m, None] * d[m]
            rel = hit - q.origin
            a, b = rel @ q.u, rel @ q.v
            ok = (a >= 0) & (a <= q.su) & (b >= 0) & (b <= q.sv)
            idx = np.flatnonzero(m)[ok]
            best_t[idx], best_q[idx], best_a[idx], best_b[idx] = t[m][ok], qi, a[ok], b[ok]

        img = np.full(n_pix, self.sky, np.float32)
        img += (self.rays[:, 1] * 20.0).astype(np.float32)  # mild sky gradient
        for qi, q in enumerate(self.quads):
            idx = np.flatnonzero(best_q == qi)
            if idx.size == 0:
                continue
            # trilinear mip-mapping against aliasing on distant / grazing surfaces
            lod = np.log2(np.maximum(q.ppm * best_t[idx] / cam.fx, 1e-3))
            lod = np.clip(lod, 0, len(q.tex_levels) - 1)
            l0 = np.floor(lod).astype(int)
            val = np.zeros(idx.size, np.float32)
            for L in np.unique(l0):
                sel = l0 == L
                f = (lod[sel] - L).astype(np.float32)
                acc = np.zeros(sel.sum(), np.float32)
                for LL, w in ((L, 1 - f), (min(L + 1, len(q.tex_levels) - 1), f)):
                    s = q.ppm / 2 ** LL
                    acc += w * sample(q.tex_levels[LL], best_a[idx][sel] * s, best_b[idx][sel] * s)
                val[sel] = acc
            img[idx] = val * q.shade
        img = img * gain + bias
        if rng is not None and noise > 0:
            img += rng.normal(0, noise, img.shape).astype(np.float32)
        img = np.clip(img, 0, 255).reshape(cam.height, cam.width)
        depth = best_t.reshape(cam.height, cam.width)
        return img.astype(np.uint8), depth


def sample_prior_map(quads, spacing=0.25, rng=None, noise=0.02, max_range=None):
    """Sample all surfaces into an (N,3) point cloud with (N,3) normals -- the 'prior map'."""
    pts, nrm = [], []
    for q in quads:
        sp = spacing if q.su * q.sv < 2000 else spacing * 2  # coarser on the huge ground plane
        a, b = np.meshgrid(np.arange(0, q.su, sp), np.arange(0, q.sv, sp))
        P = q.origin + a.reshape(-1, 1) * q.u + b.reshape(-1, 1) * q.v
        pts.append(P)
        nrm.append(np.repeat(q.normal[None], len(P), 0))
    P, N = np.concatenate(pts), np.concatenate(nrm)
    if rng is not None and noise > 0:
        P = P + rng.normal(0, noise, P.shape)
    return P, N
