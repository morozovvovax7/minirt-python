from typing import Any

import numpy as np

from .camera import Array, normalize

EPS = 1e-4


def dot(a: Array, b: Array) -> Array:
    return np.asarray(np.sum(a * b, axis=-1))


def intersect(o: Array, d: Array, obj: dict[str, Any]) -> tuple[Array, Array]:
    v = o - obj["center"]
    k = obj["kind"]
    n = len(d)
    best = np.full(n, np.inf)
    normals = np.zeros_like(d)

    def accept(t: Array, normal: Array, valid: Array | bool = True) -> None:
        nonlocal best, normals
        mask = (t > EPS) & (t < best) & valid
        best = np.where(mask, t, best)
        normals = np.where(mask[:, None], normal, normals)

    def roots(a: Array, b: Array, c: Array) -> list[Array]:
        disc = b * b - a * c
        q = np.sqrt(np.maximum(disc, 0))
        den = np.where(abs(a) > 1e-12, a, np.nan)
        return [
            np.where(disc >= 0, (-b - q) / den, np.nan),
            np.where(disc >= 0, (-b + q) / den, np.nan),
        ]

    if k == "sp":
        for t in roots(dot(d, d), dot(v, d), dot(v, v) - obj["radius"] ** 2):
            accept(t, normalize(v + t[:, None] * d))
    elif k == "pl":
        a = obj["axis"]
        den = dot(d, a)
        t = -dot(v, a) / np.where(abs(den) > 1e-12, den, np.nan)
        accept(t, a)
    else:
        a = obj["axis"]
        h = obj["height"]
        r = obj["radius"]
        vd = dot(v, a)
        dd = dot(d, a)
        vp = v - vd[:, None] * a
        dp = d - dd[:, None] * a
        slope = (r / h) ** 2 if k == "co" else 0
        for t in roots(
            dot(dp, dp) - slope * dd**2,
            dot(vp, dp) - slope * vd * dd,
            dot(vp, vp) - (slope * vd**2 if k == "co" else r * r),
        ):
            m = vd + t * dd
            radial = vp + t[:, None] * dp
            valid = (m >= 0) & (m <= h) if k == "co" else abs(m) <= h / 2
            accept(t, normalize(radial - slope * m[:, None] * a), valid)
        for cap in [h] if k == "co" else [-h / 2, h / 2]:
            t = (cap - vd) / np.where(abs(dd) > 1e-12, dd, np.nan)
            radial = vp + t[:, None] * dp
            accept(t, a * np.sign(cap), dot(radial, radial) <= r * r)
    return best, normals
