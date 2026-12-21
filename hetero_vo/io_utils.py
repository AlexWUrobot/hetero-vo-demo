import numpy as np


def write_ply(path, X, intensity=None):
    """Write an ASCII PLY point cloud; `intensity` (0..255) becomes a grey vertex colour."""
    X = np.asarray(X, np.float32).reshape(-1, 3)
    if intensity is None:
        intensity = np.full(len(X), 200.0)
    g = np.clip(np.asarray(intensity, float), 0, 255).astype(np.uint8)
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(X)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header")
    np.savetxt(path, np.column_stack([X, np.repeat(g[:, None], 3, 1)]),
               fmt=["%.4f"] * 3 + ["%d"] * 3, header=header, comments="")
