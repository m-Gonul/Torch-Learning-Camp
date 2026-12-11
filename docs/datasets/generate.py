"""Generate the small synthetic datasets used in Torch Learning Camp."""

import csv
import math
import random
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent


def write_csv(name, columns, rows):
    with (ROOT / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{value:.8f}" if isinstance(value, float) else value for value in row])


def xor_rows():
    for x1, x2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
        yield x1, x2, x1 ^ x2


def gaussian_rows(rng):
    centers = ((-2, 0), (2, 0), (0, 3))
    for label, (center_x, center_y) in enumerate(centers):
        for _ in range(64):
            yield rng.gauss(center_x, .45), rng.gauss(center_y, .45), label


def moon_rows(rng):
    for label in range(2):
        for index in range(96):
            angle = math.pi * index / 95
            x, y = math.cos(angle), math.sin(angle)
            if label:
                x, y = 1 - x, .45 - y
            yield x + rng.gauss(0, .04), y + rng.gauss(0, .04), label


def sine_rows(rng):
    for index in range(96):
        t = index * 2 * math.pi / 95
        clean = math.sin(t)
        yield t, clean, clean + rng.gauss(0, .10)


def sensor_rows(rng):
    for index in range(24):
        yield index, rng.gauss(0, .6), rng.gauss(2, .8), 8.0


def main():
    write_csv("xor", ("x1", "x2", "label"), xor_rows())
    write_csv("gaussian", ("x", "y", "label"), gaussian_rows(random.Random(SEED)))
    write_csv("two-moons", ("x", "y", "label"), moon_rows(random.Random(SEED)))
    write_csv("sine", ("t", "clean", "noisy"), sine_rows(random.Random(SEED)))
    write_csv("sensor", ("sample", "feature_1", "feature_2", "constant"), sensor_rows(random.Random(SEED)))


if __name__ == "__main__":
    main()
