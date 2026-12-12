from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[Any]
Camera = tuple[Array, Array, float]


def normalize(a: Array) -> Array:
    return np.asarray(a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15))


def basis(f: Array) -> tuple[Array, Array, Array]:
    f = normalize(f)
    up = np.array([0, 1, 0]) if abs(f[1]) < 0.999999 else np.array([0, 0, 1])
    r = normalize(np.cross(up, f))
    return f, r, np.cross(f, r)


def primary_rays(
    camera: Camera, w: int, h: int, start: int = 0, stop: int | None = None
) -> Array:
    _, f, fov = camera
    f, r, u = basis(f)
    k = np.tan(np.radians(fov / 2))
    x = (2 * (np.arange(w) + 0.5) / w - 1) * k
    y = (1 - 2 * (np.arange(start, h if stop is None else stop) + 0.5) / h) * k * h / w
    return normalize(f + x[None, :, None] * r + y[:, None, None] * u)
