"""Guidance-failure monitor, safe-stop planner and a pure-pursuit controller (US12315187 claim 1:
detect loss of the guidance connection -> visual odometry -> navigate to a safe shutdown area)."""
from dataclasses import dataclass

import numpy as np

from .geometry import wrap_angle


@dataclass
class SafeArea:
    name: str
    x: float          # centre
    y: float
    length: float = 8.0
    width: float = 2.5


class GuidanceMonitor:
    """Heart-beat watchdog on the GNSS / HD-map localisation link."""

    def __init__(self, timeout=0.3):
        self.timeout, self.last_msg, self.failed, self.fail_time = timeout, None, False, None

    def message(self, t):
        self.last_msg = t

    def check(self, t):
        if not self.failed and self.last_msg is not None and t - self.last_msg > self.timeout:
            self.failed, self.fail_time = True, t
        return self.failed


class Route:
    """Poly-line path with arc-length parameterisation."""

    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        seg = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])

    @property
    def length(self):
        return self.s[-1]

    def project(self, p):
        d = np.linalg.norm(self.xy - p, axis=1)
        i = int(np.argmin(d))
        return self.s[i]

    def point_at(self, s):
        s = np.clip(s, 0, self.length)
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])


def cruise_route(x0=0.0, x1=130.0, amp=0.8, period=15.0):
    x = np.arange(x0, x1, 0.25)
    return Route(np.stack([x, amp * np.sin(x / period)], 1))


def plan_safe_stop(pose_xy, heading, areas, min_dist=12.0, lane_change=12.0):
    """Pick the closest safe area ahead that can be reached comfortably and build a pull-over path."""
    ahead = [a for a in areas if (a.x - pose_xy[0]) * np.cos(heading) > min_dist]
    if not ahead:
        return None, None
    area = min(ahead, key=lambda a: a.x - pose_xy[0])
    x = np.arange(pose_xy[0], area.x + 0.01, 0.25)
    x_start = max(pose_xy[0] + 2.0, area.x - area.length / 2 - lane_change)
    blend = np.clip((x - x_start) / lane_change, 0, 1)
    blend = 0.5 - 0.5 * np.cos(np.pi * blend)          # smooth lateral transition
    y = (1 - blend) * pose_xy[1] + blend * area.y
    return area, Route(np.stack([x, y], 1))


class PurePursuit:
    def __init__(self, lookahead=4.0, v_cruise=4.0, a_brake=1.5):
        self.L, self.v_cruise, self.a_brake = lookahead, v_cruise, a_brake

    def command(self, route, x, y, yaw, stop_at_end=False):
        s = route.project(np.array([x, y]))
        tgt = route.point_at(s + self.L)
        alpha = wrap_angle(np.arctan2(tgt[1] - y, tgt[0] - x) - yaw)
        curvature = 2 * np.sin(alpha) / self.L
        v = self.v_cruise
        if stop_at_end:
            remaining = max(route.length - s, 0.0)
            v = min(v, np.sqrt(2 * self.a_brake * max(remaining - 0.3, 0.0)))
        return v, v * curvature


def step_vehicle(x, y, yaw, v, omega, dt):
    """Unicycle kinematics (the 'real' vehicle)."""
    return x + v * np.cos(yaw) * dt, y + v * np.sin(yaw) * dt, yaw + omega * dt
