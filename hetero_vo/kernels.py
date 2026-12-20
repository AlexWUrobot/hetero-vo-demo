"""Data-parallel image kernels -- the work US12315187 assigns to the GPU.

Every function here is embarrassingly parallel per pixel / per block / per seed, which is
exactly why the patent places it on a GPU.  The demo runs them through OpenCV / numpy
(which release the GIL, so they overlap with the CPU back-end thread); a CUDA build would
swap this module for cv2.cuda / CuPy kernels without touching the rest of the pipeline.
"""
import cv2
import numpy as np

# 5-pixel residual pattern (a wider pattern biases depth on slanted surfaces when unwarped)
PATTERN = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], np.float32)


def decode(raw, undistort_maps=None):
    """'Decode' a raw frame: undistort (optional) and convert to float32 greyscale."""
    img = raw
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if undistort_maps is not None:
        img = cv2.remap(img, *undistort_maps, cv2.INTER_LINEAR)
    return img.astype(np.float32)


def build_pyramid(img, levels):
    """Image pyramid: each level halves the size (e.g. 512x384 -> 256x192 -> 128x96 -> 64x48)."""
    pyr = [img]
    for _ in range(levels - 1):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def gradients(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return gx, gy


def select_seeds(img, gx, gy, block=8, min_grad=4.0, margin=6):
    """Pick the highest-gradient pixel of every block (if it beats an adaptive threshold)."""
    h, w = img.shape
    mag = np.sqrt(gx * gx + gy * gy)
    hb, wb = h // block, w // block
    m = mag[:hb * block, :wb * block].reshape(hb, block, wb, block).transpose(0, 2, 1, 3).reshape(hb, wb, -1)
    arg = m.argmax(-1)
    best = m.max(-1)
    # adaptive threshold: block median gradient over a 3x3 block neighbourhood + constant
    med = cv2.blur(np.median(m, -1).astype(np.float32), (3, 3))
    by, bx = np.nonzero(best > med + min_grad)
    a = arg[by, bx]
    u = bx * block + a % block
    v = by * block + a // block
    keep = (u >= margin) & (u < w - margin) & (v >= margin) & (v < h - margin)
    return np.stack([u[keep], v[keep]], 1).astype(np.float32)


def sample(img, u, v):
    """Bilinear sample img at float coordinates (any shape)."""
    shp = np.shape(u)
    n = int(np.prod(shp))
    if n == 0:
        return np.zeros(shp, np.float32)
    cols = 1024  # cv2.remap needs map dims < 32767 -> lay the samples out as a 2-D block
    rows = -(-n // cols)
    mx = np.zeros(rows * cols, np.float32)
    my = np.zeros(rows * cols, np.float32)
    mx[:n] = np.ravel(u)
    my[:n] = np.ravel(v)
    out = cv2.remap(img, mx.reshape(rows, cols), my.reshape(rows, cols), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    return out.ravel()[:n].reshape(shp)
