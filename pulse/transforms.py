"""Turning the raw ultrasound "fan" into a picture (polar -> Cartesian).

A raw ultrasound frame is stored as a grid of ``n_scanlines x n_depth`` samples,
but the probe actually sweeps those scanlines out in a *fan* shape. To see a normal
tongue image we have to "unfan" it: map every output pixel back to the polar
(angle, depth) sample it came from and read the brightness there.

This is the one bit of real signal processing the student does by hand in nb 01.
The heavy lifting is `scipy.ndimage.map_coordinates` (bilinear/spline resampling);
the interesting part is building the coordinate map.

CPU-only, adapted from `ultrasuite_analysis.transforms.polar` (the original also has
a CuPy GPU path we don't need here).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

# Cache the (output_pixel -> input_sample) map: it only depends on the geometry,
# so we compute it once per (params) and reuse it for every frame.
_coord_cache: dict = {}


def output_shape(num_vectors=63, pix_per_vector=412, zero_offset=50.0, pixels_per_mm=1.0):
    """The (height, width) of the Cartesian image these geometry params produce."""
    width = math.sqrt(num_vectors**2 + pix_per_vector**2) * 2 + zero_offset
    height = pix_per_vector + zero_offset * 1.5
    return (int(width // pixels_per_mm), int(height // pixels_per_mm))


def _coord_map(num_vectors, pix_per_vector, angle, zero_offset, pixels_per_mm):
    key = (num_vectors, pix_per_vector, angle, zero_offset, pixels_per_mm)
    if key not in _coord_cache:
        out_shape = output_shape(num_vectors, pix_per_vector, zero_offset, pixels_per_mm)
        origin = (out_shape[0] // 2, 0)  # probe sits at the top-center of the fan

        xx, yy = np.meshgrid(np.arange(out_shape[0]), np.arange(out_shape[1]))
        x = xx - origin[0]
        y = yy - origin[1]
        # Cartesian (x, y) -> polar (radius, angle), then back to (scanline, depth).
        r = np.sqrt(x**2 + y**2) * pixels_per_mm
        theta = np.arctan2(y, x)
        center_line = num_vectors // 2
        coords = (center_line - (theta - np.pi / 2) / angle, r - zero_offset)
        _coord_cache[key] = (coords, out_shape)
    return _coord_cache[key]


def polar_to_cartesian(
    frames: np.ndarray,
    num_vectors: int = 63,
    pix_per_vector: int = 412,
    angle: float = 0.038,
    zero_offset: float = 50.0,
    pixels_per_mm: float = 1.0,
    background: int = 255,
    interpolation_order: int = 2,
    n_workers: int = 8,
) -> np.ndarray:
    """Unfan raw ultrasound frame(s) into Cartesian image(s).

    Args:
        frames: ``(n_scanlines, n_depth)`` for one frame, or ``(T, n_scanlines, n_depth)``.
        num_vectors / pix_per_vector / angle / zero_offset / pixels_per_mm: probe
            geometry, normally taken straight from the ``.param`` file.
        background: fill value for pixels outside the fan.
        interpolation_order: 1 = bilinear (fast), 2-3 = smoother spline.

    Returns:
        ``(T, H, W)`` Cartesian frames (always 3-D, even for a single input frame).
    """
    if frames.ndim == 2:
        frames = frames[np.newaxis, ...]

    coords, out_shape = _coord_map(num_vectors, pix_per_vector, angle, zero_offset, pixels_per_mm)
    n = len(frames)
    result = np.empty((n, out_shape[0], out_shape[1]), dtype=frames.dtype)

    def one(i):
        result[i] = ndimage.map_coordinates(
            frames[i], coords, order=interpolation_order, cval=background
        ).T

    if n_workers > 1 and n > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(ex.map(one, range(n)))
    else:
        for i in range(n):
            one(i)
    return result
