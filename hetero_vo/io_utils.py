import numpy as np


def write_ply(path, X, intensity=None):
    X = np.asarray(X, np.float32)
    if intensity is None:
        intensity = np.full(len(X), 200.0)
    g = np.clip(intensity, 0, 255).astype(np.uint8)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(X)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(X, g):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c} {c} {c}\n")
