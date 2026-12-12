from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .camera import Array, normalize, primary_rays
from .parser import Scene
from .shapes import dot, intersect


def _strip(
    scene: Scene, w: int, h: int, specular: bool, samples: int, start: int, stop: int
) -> Array:
    d = primary_rays(
        scene["C"], w * samples, h * samples, start * samples, stop * samples
    ).reshape(-1, 3)
    o = np.broadcast_to(scene["C"][0], d.shape)
    best = np.full(len(d), np.inf)
    normal = np.zeros_like(d)
    color = np.zeros_like(d)
    for obj in scene["objects"]:
        t, n = intersect(o, d, obj)
        m = t < best
        best[m] = t[m]
        normal[m] = n[m]
        color[m] = obj["color"]
        if obj["checker"]:
            p = o[m] + t[m, None] * d[m]
            color[m] *= np.where((np.floor(p).sum(axis=1) % 2) == 0, 1, 0.25)[:, None]
    mask = np.isfinite(best)
    p = o[mask] + best[mask, None] * d[mask]
    n = normal[mask]
    n = np.where((dot(n, d[mask]) > 0)[:, None], -n, n)
    c = color[mask]
    ratio, ambient = scene["A"]
    result = c * ratio * ambient
    for pos, ratio, lc in scene["lights"]:
        shadow_start = p + n * 0.001
        delta = pos - shadow_start
        dist = np.linalg.norm(delta, axis=1)
        l = normalize(delta)
        visible = np.ones(len(p), dtype=bool)
        for obj in scene["objects"]:
            t, _ = intersect(shadow_start, l, obj)
            visible &= t >= dist
        lam = np.maximum(0, dot(n, l))
        result += c * lc * (ratio * lam * visible)[:, None]
        if specular:
            result += (
                lc
                * (
                    0.5
                    * ratio
                    * np.maximum(0, dot(n, normalize(l - d[mask]))) ** 32
                    * visible
                    * (lam > 0)
                )[:, None]
            )
    image = np.zeros_like(d)
    image[mask] = result
    image = (
        np.clip(image, 0, 1)
        .reshape(stop - start, samples, w, samples, 3)
        .mean(axis=(1, 3))
    )
    return np.asarray(np.rint(image * 255).astype(np.uint8))


def _job(args: tuple[Scene, int, int, bool, int, int, int]) -> Array:
    return _strip(*args)


def render(
    scene: Scene,
    w: int,
    h: int,
    specular: bool = False,
    samples: int = 1,
    workers: int = 1,
) -> Array:
    if min(w, h, samples, workers) < 1:
        raise ValueError("Размер, samples и workers должны быть положительными")
    workers = min(workers, h)
    if workers == 1:
        return _strip(scene, w, h, specular, samples, 0, h)
    jobs = [
        (scene, w, h, specular, samples, i * h // workers, (i + 1) * h // workers)
        for i in range(workers)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(_job, jobs)), axis=0)
