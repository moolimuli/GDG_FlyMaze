"""Generate random training maps for stage C (never reuse the validation maps).

Usage:
    uv run python tools/generate_training_maps.py --count 16 --seed 2026 --output maps/training

Each map is a one-cell-wide corridor (a tree, so there are no shortcuts) with a main
route from start to food plus up to 3 dead-end branches. Maps whose shape matches a
validation or public map (also after rotation / mirroring) are rejected.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from flymaze.custom_maps import GridMapSpec

Cell = tuple[int, int]
STEPS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
MAX_SIZE = 12


def _neighbors(cell: Cell) -> list[Cell]:
    return [(cell[0] + dx, cell[1] + dy) for dx, dy in STEPS]


def _can_add(cell: Cell, parent: Cell, cells: set[Cell], bounds: int) -> bool:
    """A new cell may touch only its parent: keeps corridors 1 wide and the maze a tree."""
    if cell in cells or not (0 <= cell[0] < bounds and 0 <= cell[1] < bounds):
        return False
    return all(n == parent or n not in cells for n in _neighbors(cell))


def _random_corridor(
    rng: random.Random, start: Cell, first: Cell, length: int, cells: set[Cell], bounds: int,
    min_run: int, max_run: int,
) -> list[Cell] | None:
    """Grow a corridor of straight runs; returns the new cells (excluding start)."""
    path = [start]
    direction = (first[0] - start[0], first[1] - start[1])
    run_left = rng.randint(min_run, max_run)
    added: list[Cell] = []
    while len(added) < length:
        if run_left == 0:
            turns = [d for d in STEPS if d != direction and d != (-direction[0], -direction[1])]
            direction = rng.choice(turns)
            run_left = rng.randint(min_run, max_run)
        current = path[-1]
        nxt = (current[0] + direction[0], current[1] + direction[1])
        if not _can_add(nxt, current, cells, bounds):
            return None
        cells.add(nxt)
        added.append(nxt)
        path.append(nxt)
        run_left -= 1
    return added


def _make_map(rng: random.Random, index: int) -> dict[str, object] | None:
    bounds = MAX_SIZE
    start = (0, rng.randint(2, bounds - 3))
    cells: set[Cell] = {start}
    length = rng.randint(6, 14)
    main = _random_corridor(rng, start, (1, start[1]), length, cells, bounds, 1, 4)
    if main is None:
        return None
    route = [start, *main]
    for _ in range(rng.randint(1, 3)):
        anchor = rng.choice(route[1:-1])
        options = [n for n in _neighbors(anchor) if _can_add(n, anchor, cells, bounds)]
        if not options:
            continue
        trial = set(cells)
        branch = _random_corridor(
            rng, anchor, rng.choice(options), rng.randint(1, 4), trial, bounds, 1, 2
        )
        if branch is not None:
            cells = trial
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    dx, dy = -min(xs), -min(ys)
    shifted = sorted((x + dx, y + dy) for x, y in cells)
    width, height = max(3, max(xs) + dx + 1), max(3, max(ys) + dy + 1)
    start_s = (start[0] + dx, start[1] + dy)
    food_s = (route[-1][0] + dx, route[-1][1] + dy)
    route_mm = (len(route) - 1) * 10
    turns = sum(
        1
        for a, b, c in zip(route, route[1:], route[2:])
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1])
    )
    if not 60 <= route_mm <= 140 or turns < 2:
        return None
    data = {
        "version": 1,
        "map_id": f"custom_train_{index:02d}",
        "width": width,
        "height": height,
        "cell_size_mm": 10.0,
        "start": list(start_s),
        "food": list(food_s),
        "cells": [list(c) for c in shifted],
        "timeout_seconds": float(math.ceil(route_mm / 7) + 2),
    }
    GridMapSpec.from_dict(data)  # raises if the map is invalid
    return data


Shape = frozenset[tuple[int, int, str]]


def shape_key(cells: list[list[int]], start: list[int], food: list[int]) -> Shape:
    """Canonical shape, identical for rotated or mirrored copies of the same map."""
    marks = {tuple(c): "o" for c in cells}
    marks[tuple(start)] = "S"
    marks[tuple(food)] = "F"
    variants = []
    for flip in (False, True):
        for rot in range(4):
            out = []
            for (x, y), m in marks.items():
                if flip:
                    x = -x
                for _ in range(rot):
                    x, y = -y, x
                out.append((x, y, m))
            mx = min(p[0] for p in out)
            my = min(p[1] for p in out)
            variants.append(frozenset((x - mx, y - my, m) for x, y, m in out))
    return min(variants, key=lambda v: sorted(v))


def _forbidden_shapes(paths: list[Path]) -> set[Shape]:
    shapes = set()
    for path in paths:
        raw = json.loads(path.read_text())
        shapes.add(shape_key(raw["cells"], raw["start"], raw["food"]))
    return shapes


def _ascii(data: dict[str, object]) -> str:
    spec = GridMapSpec.from_dict(data)
    route = set(spec.shortest_path())
    rows = []
    for y in range(spec.height - 1, -1, -1):
        row = []
        for x in range(spec.width):
            c = (x, y)
            row.append(
                "S" if c == spec.start else "F" if c == spec.food
                else "*" if c in route else "o" if c in spec.cells else "."
            )
        rows.append(f"y{y:<2} " + " ".join(row))
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="maps/training")
    args = parser.parse_args()

    forbidden = _forbidden_shapes(
        sorted(Path("maps/validation").glob("*.json")) + sorted(Path("maps").glob("custom_*.json"))
    )
    rng = random.Random(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    made: list[dict[str, object]] = []
    attempts = 0
    while len(made) < args.count and attempts < 100_000:
        attempts += 1
        data = _make_map(rng, len(made) + 1)
        if data is None:
            continue
        key = shape_key(data["cells"], data["start"], data["food"])  # type: ignore[arg-type]
        if key in forbidden:
            continue
        forbidden.add(key)
        made.append(data)

    lines = [
        "訓練地圖組（Stage C）：只用來訓練；驗證地圖不可放進來。",
        f"generator seed={args.seed}  count={len(made)}  timeout = ceil(route mm / 7) + 2 s",
        "S=起點 F=食物 *=最短路線 o=岔路/死路 .=牆",
        "",
    ]
    for data in made:
        path = output / f"{data['map_id']}.json"
        path.write_text(json.dumps(data, indent=2) + "\n")
        spec = GridMapSpec.from_dict(data)
        route_mm = (len(spec.shortest_path()) - 1) * 10
        branches = len(spec.cells) - len(spec.shortest_path())
        lines.append(
            f"{data['map_id']}  route {route_mm} mm  timeout {data['timeout_seconds']:.0f} s  "
            f"dead-end cells {branches}"
        )
        lines.append(_ascii(data))
        lines.append("")
    (output / "README.txt").write_text("\n".join(lines))
    print(f"wrote {len(made)} maps to {output} after {attempts} attempts")


if __name__ == "__main__":
    main()
