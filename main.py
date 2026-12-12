import argparse
import sys
from time import perf_counter

from PIL import Image

from minirt.app import show
from minirt.parser import RtError, parse_scene
from minirt.render import render


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("scene")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--out")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--specular", action="store_true")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if min(a.width, a.height, a.samples, a.workers) < 1:
        p.error("Размер и samples должны быть положительными")
    try:
        s = parse_scene(a.scene)
        t = perf_counter()
        im = render(s, a.width, a.height, a.specular, a.samples, a.workers)
        print(f"{perf_counter() - t:.3f} s", file=sys.stderr)
        if a.out:
            Image.fromarray(im).save(a.out)
        if not a.no_window:
            show(im)
    except (RtError, OSError, ValueError) as e:
        print("Error\n" + str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
