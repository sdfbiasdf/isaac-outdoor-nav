"""Seeded procedural placement for grassland props.

Pure numpy — no Isaac imports. Runnable standalone:

    python -m outdoor_nav.placement --seed 42
"""

from __future__ import annotations

import hashlib
import numpy as np

from .scenario_cfg import GrasslandScenarioCfg


def sample_positions(
    rng: np.random.Generator,
    n: int,
    area_size: tuple[float, float],
    min_dist: float,
    keepout_center: tuple[float, float],
    keepout_radius: float,
    existing: list[tuple[float, float]] | None = None,
    existing_clearance: float = 1.0,
    max_attempts_per_point: int = 100,
    polyline: np.ndarray | None = None,
    polyline_clearance: float = 0.0,
) -> list[tuple[float, float]]:
    """Min-distance rejection sampling inside a centered rectangle.

    Points keep ``min_dist`` from each other, ``existing_clearance`` from ``existing``
    points, and stay out of the robot keep-out disk. Returns fewer than ``n`` points
    if the area saturates (warns on shortfall).
    """
    half_x, half_y = area_size[0] / 2.0, area_size[1] / 2.0
    kx, ky = keepout_center
    accepted: list[tuple[float, float]] = []
    others = np.array(existing, dtype=np.float64) if existing else np.empty((0, 2))

    for _ in range(n):
        for _ in range(max_attempts_per_point):
            x = rng.uniform(-half_x, half_x)
            y = rng.uniform(-half_y, half_y)
            if (x - kx) ** 2 + (y - ky) ** 2 < keepout_radius**2:
                continue
            if accepted:
                arr = np.array(accepted)
                if np.min((arr[:, 0] - x) ** 2 + (arr[:, 1] - y) ** 2) < min_dist**2:
                    continue
            if len(others) > 0:
                if np.min((others[:, 0] - x) ** 2 + (others[:, 1] - y) ** 2) < existing_clearance**2:
                    continue
            if polyline is not None and dist_to_polyline(x, y, polyline) < polyline_clearance:
                continue
            accepted.append((x, y))
            break
    if len(accepted) < n:
        print(f"[WARN] placement: requested {n} points, placed {len(accepted)} (area saturated)")
    return accepted


def _catmull_rom(points: np.ndarray, samples_per_seg: int = 20) -> np.ndarray:
    """Sample a smooth curve through control points (Catmull-Rom, endpoint-clamped)."""
    pts = np.vstack([points[0], points, points[-1]])
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for t in np.linspace(0.0, 1.0, samples_per_seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(
                0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
            )
    out.append(points[-1])
    return np.array(out)


def generate_path(rng: np.random.Generator, area_size: tuple[float, float]) -> np.ndarray:
    """A smooth trail crossing the area through the center (robot spawn is on it).

    Returns a dense polyline (N, 2) sampled roughly every 0.5 m.
    """
    half_x, half_y = area_size[0] / 2.0, area_size[1] / 2.0
    # enter on the -x edge, exit on the +x edge, wander in between; pass near the origin
    y_in, y_out = rng.uniform(-half_y * 0.5, half_y * 0.5, size=2)
    control = np.array(
        [
            [-half_x, y_in],
            [-half_x * 0.5, rng.uniform(-half_y * 0.4, half_y * 0.4)],
            [0.0, rng.uniform(-1.0, 1.0)],  # near the robot spawn
            [half_x * 0.5, rng.uniform(-half_y * 0.4, half_y * 0.4)],
            [half_x, y_out],
        ]
    )
    dense = _catmull_rom(control, samples_per_seg=20)
    # resample to ~0.5 m spacing
    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    stations = np.arange(0.0, arc[-1], 0.5)
    x = np.interp(stations, arc, dense[:, 0])
    y = np.interp(stations, arc, dense[:, 1])
    return np.stack([x, y], axis=1)


def dist_to_polyline(px: float, py: float, polyline: np.ndarray) -> float:
    """Min distance from a point to a dense polyline (vertex approximation)."""
    return float(np.min(np.hypot(polyline[:, 0] - px, polyline[:, 1] - py)))


def generate_grassland_layout(cfg: GrasslandScenarioCfg) -> dict:
    """Generate the full prop layout for a scenario. Seed fully determines the result.

    Returns dict with keys "trees", "rocks", "grass"; each item is a dict of
    position, yaw and per-instance dimensions used by the asset factories.
    """
    rng = np.random.default_rng(cfg.seed)

    # path first: everything else keeps clear of it
    path = generate_path(rng, cfg.area_size) if cfg.with_path else None
    obstacle_path_clearance = (cfg.path_width / 2.0 + cfg.path_clearance) if path is not None else 0.0

    # houses beside the path (or free-standing if no path)
    houses = []
    house_pos: list[tuple[float, float]] = []
    for _ in range(cfg.num_houses):
        width, depth = rng.uniform(4.0, 6.0), rng.uniform(3.0, 4.5)
        for _ in range(100):
            if path is not None:
                # anchor at a random path station away from the spawn, offset perpendicular
                i = int(rng.integers(len(path) // 6, len(path) - len(path) // 6))
                tangent = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
                heading = np.arctan2(tangent[1], tangent[0])
                side = rng.choice([-1.0, 1.0])
                offset = rng.uniform(*cfg.house_offset_range) + max(width, depth) / 2.0
                x = path[i, 0] + np.cos(heading + side * np.pi / 2.0) * offset
                y = path[i, 1] + np.sin(heading + side * np.pi / 2.0) * offset
                yaw = heading + (np.pi / 2.0 if side < 0 else -np.pi / 2.0)  # face the path
            else:
                x = rng.uniform(-cfg.area_size[0] / 2.0, cfg.area_size[0] / 2.0)
                y = rng.uniform(-cfg.area_size[1] / 2.0, cfg.area_size[1] / 2.0)
                yaw = rng.uniform(0, 2 * np.pi)
            half = max(width, depth) / 2.0
            if abs(x) > cfg.area_size[0] / 2.0 - half or abs(y) > cfg.area_size[1] / 2.0 - half:
                continue
            house_keepout = max(cfg.robot_keepout_radius, 8.0)
            if (x - cfg.robot_spawn[0]) ** 2 + (y - cfg.robot_spawn[1]) ** 2 < (house_keepout + half) ** 2:
                continue
            if house_pos and min((hx - x) ** 2 + (hy - y) ** 2 for hx, hy in house_pos) < (half * 2 + 2.0) ** 2:
                continue
            house_pos.append((x, y))
            houses.append(
                {
                    "x": x, "y": y, "yaw": float(yaw),
                    "width": width, "depth": depth,
                    "wall_height": rng.uniform(2.2, 2.8),
                    "roof_height": rng.uniform(1.0, 1.5),
                }
            )
            break

    tree_pos = sample_positions(
        rng, cfg.num_trees, cfg.area_size, cfg.min_tree_spacing, cfg.robot_spawn, cfg.robot_keepout_radius,
        existing=house_pos, existing_clearance=5.0,
        polyline=path, polyline_clearance=obstacle_path_clearance,
    )
    trees = []
    for x, y in tree_pos:
        trunk_r = rng.uniform(*cfg.trunk_radius_range)
        trees.append(
            {
                "x": x,
                "y": y,
                "yaw": rng.uniform(0, 2 * np.pi),
                "trunk_radius": trunk_r,
                "trunk_height": rng.uniform(*cfg.trunk_height_range),
                "canopy_radius": trunk_r * rng.uniform(*cfg.canopy_radius_scale),
                "canopy_height": rng.uniform(1.5, 2.5),
            }
        )

    rock_pos = sample_positions(
        rng, cfg.num_rocks, cfg.area_size, cfg.min_rock_spacing, cfg.robot_spawn, cfg.robot_keepout_radius,
        existing=tree_pos + house_pos, existing_clearance=0.8,
        polyline=path, polyline_clearance=obstacle_path_clearance,
    )
    rocks = []
    for x, y in rock_pos:
        rocks.append(
            {
                "x": x,
                "y": y,
                "yaw": rng.uniform(0, 2 * np.pi),
                "radius": rng.uniform(*cfg.rock_radius_range),
                # grey tone jitter
                "grey": rng.uniform(0.35, 0.55),
            }
        )

    obstacle_pos = tree_pos + rock_pos + house_pos
    grass_pos = sample_positions(
        rng, cfg.num_grass, cfg.area_size, cfg.min_grass_spacing, cfg.robot_spawn, 1.0,
        existing=obstacle_pos, existing_clearance=0.4,
        polyline=path, polyline_clearance=cfg.path_width / 2.0 if path is not None else 0.0,
    )
    grass = []
    for x, y in grass_pos:
        grass.append(
            {
                "x": x,
                "y": y,
                "yaw": rng.uniform(0, 2 * np.pi),
                "radius": rng.uniform(*cfg.grass_radius_range),
                "height": rng.uniform(*cfg.grass_height_range),
                # green tone jitter
                "green": rng.uniform(0.35, 0.65),
            }
        )

    layout = {
        "trees": trees,
        "rocks": rocks,
        "grass": grass,
        "houses": houses,
        "path": path.tolist() if path is not None else [],
    }
    layout["checksum"] = layout_checksum(layout)
    return layout


def layout_checksum(layout: dict) -> str:
    """Stable hash of all prop transforms — for seed-determinism checks."""
    h = hashlib.md5()
    for key in ("trees", "rocks", "grass", "houses"):
        for item in layout.get(key, []):
            for k in sorted(item):
                h.update(f"{k}={item[k]:.6f};".encode())
    for x, y in layout.get("path", []):
        h.update(f"p={x:.4f},{y:.4f};".encode())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a grassland layout (no simulator needed).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scenario = GrasslandScenarioCfg(seed=args.seed)
    layout = generate_grassland_layout(scenario)
    print(
        f"seed={args.seed} trees={len(layout['trees'])} rocks={len(layout['rocks'])} "
        f"grass={len(layout['grass'])} houses={len(layout['houses'])} "
        f"path_pts={len(layout['path'])} checksum={layout['checksum']}"
    )
