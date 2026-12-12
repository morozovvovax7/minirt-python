import numpy as np
import pytest

from minirt.camera import basis
from minirt.parser import SceneFormatError, parse_scene, parse_scene_text
from minirt.render import render
from minirt.shapes import intersect


@pytest.mark.parametrize("f", [[0, 0, 1], [0, -1, 0], [1, 1, 1]])
def test_basis(f):
    b = np.array(basis(np.array(f)))
    assert np.allclose(b @ b.T, np.eye(3))


@pytest.mark.parametrize(
    "origin,direction,expected",
    [
        ([0, 0, 0], [0, 0, 1], 4),
        ([0, 0, 5], [0, 0, 1], 1),
        ([0, 0, 0], [0, 1, 0], np.inf),
        ([0, 0, 0], [0, 0, -1], np.inf),
    ],
)
def test_sphere(origin, direction, expected):
    t, _ = intersect(
        np.array([origin], dtype=float),
        np.array([direction], dtype=float),
        {"kind": "sp", "center": np.array([0, 0, 5]), "radius": 1},
    )
    assert t[0] == expected


@pytest.mark.parametrize(
    "text", ["", "A 2 255,255,255", "C 0,0,0 0,0,0 70", "sp 0,0,0 -1 0,0,0"]
)
def test_bad(text):
    with pytest.raises(SceneFormatError):
        parse_scene_text(text)


def test_image():
    s = parse_scene("scenes/three.rt")
    im = render(s, 80, 60)
    assert im.shape == (60, 80, 3) and im.dtype == np.uint8 and im.max() > 0


def test_parallel():
    s = parse_scene("scenes/three.rt")
    assert np.array_equal(render(s, 40, 31, True, 2), render(s, 40, 31, True, 2, 2))


def test_invalid_workers():
    with pytest.raises(ValueError):
        render(parse_scene("scenes/three.rt"), 20, 20, workers=0)
