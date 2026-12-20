from dataclasses import dataclass

import numpy as np


@dataclass
class PinholeCamera:
    width: int = 512
    height: int = 384
    fx: float = 300.0
    fy: float = 300.0
    cx: float = 255.5
    cy: float = 191.5

    def level(self, l):
        """Intrinsics of pyramid level l (cv2.pyrDown: level-l pixel i sits at level-0 pixel i*2^l)."""
        s = 2.0 ** l
        return PinholeCamera(int(self.width // s), int(self.height // s), self.fx / s, self.fy / s,
                             self.cx / s, self.cy / s)

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def rays(self, uv):
        """Pixel (N,2) -> normalised rays (N,3) with z = 1."""
        return np.stack([(uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy, np.ones(len(uv))], 1)

    def project(self, P):
        Z = P[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.stack([self.fx * P[:, 0] / Z + self.cx, self.fy * P[:, 1] / Z + self.cy], 1), Z

    def inside(self, uv, margin=2):
        return (uv[:, 0] >= margin) & (uv[:, 0] < self.width - 1 - margin) & \
               (uv[:, 1] >= margin) & (uv[:, 1] < self.height - 1 - margin)
