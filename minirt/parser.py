from pathlib import Path
from typing import Any

from .camera import Array

Scene = dict[str, Any]

import numpy as np


class RtError(Exception):
    pass


class SceneFormatError(RtError):
    pass


def parse_scene_text(text: str) -> Scene:
    scene: Scene = {"objects": [], "lights": []}

    def vec(s: str) -> Array:
        a = np.array([float(x) for x in s.split(",")])
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Неверный вектор")
        return a

    def color(s: str) -> Array:
        a = np.array([int(x) for x in s.split(",")])
        if a.shape != (3,) or np.any((a < 0) | (a > 255)):
            raise ValueError("Неверный цвет")
        return np.asarray(a / 255)

    def axis(s: str) -> Array:
        a = vec(s)
        n = np.linalg.norm(a)
        if not n or np.any(abs(a) > 1):
            raise ValueError("Неверное направление")
        return np.asarray(a / n)

    def num(s: str, lo: float, hi: float, strict: bool = False) -> float:
        a = float(s)
        if not np.isfinite(a) or not (lo < a < hi if strict else lo <= a <= hi):
            raise ValueError("Число вне диапазона")
        return a

    for i, line in enumerate(text.splitlines(), 1):
        p = line.split("#")[0].split()
        if not p:
            continue
        k, *v = p
        checker = bool(v and v[-1] == "checker")
        if checker:
            v.pop()
        try:
            if len(v) != {
                "A": 2,
                "C": 3,
                "L": 3,
                "sp": 3,
                "pl": 3,
                "cy": 5,
                "co": 5,
            }.get(k, -1) or (checker and k in ("A", "C", "L")):
                raise ValueError("Неверные поля")
            if k in ("A", "C") and k in scene:
                raise ValueError("Повтор элемента")
            if k == "A":
                scene[k] = (num(v[0], 0, 1), color(v[1]))
            elif k == "C":
                scene[k] = (vec(v[0]), axis(v[1]), num(v[2], 0, 180, True))
            elif k == "L":
                scene["lights"].append((vec(v[0]), num(v[1], 0, 1), color(v[2])))
            else:
                o: dict[str, Any] = {
                    "kind": k,
                    "center": vec(v[0]),
                    "color": color(v[-1]),
                    "checker": checker,
                }
                if k != "sp":
                    o["axis"] = axis(v[1])
                if k != "pl":
                    o["radius"] = num(v[1] if k == "sp" else v[2], 0, np.inf, True) / 2
                if k in ("cy", "co"):
                    o["height"] = num(v[3], 0, np.inf, True)
                scene["objects"].append(o)
        except ValueError as e:
            raise SceneFormatError(f"строка {i}: {e}") from None
    if not {"A", "C"} <= scene.keys() or not scene["lights"]:
        raise SceneFormatError("Нужны A, C и L")
    return scene


def parse_scene(path: str | Path) -> Scene:
    p = Path(path)
    if p.suffix != ".rt":
        raise SceneFormatError("Ожидается .rt")
    return parse_scene_text(p.read_text(encoding="utf-8"))
