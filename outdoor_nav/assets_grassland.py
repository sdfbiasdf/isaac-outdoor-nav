"""Spawner-config factories for grassland props.

Physics roles (per requirements):
- tree trunk, rock: static collider (``collision_props`` set)
- tree canopy, grass tuft: visual only (no ``collision_props`` → no collider)

Every spawner carries ``semantic_tags`` so semantic segmentation output is available
later (e.g. for Cosmos-Transfer conditioning) without touching the scene again.

Requires the simulator app to be launched before import (isaaclab.sim import).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils

# USD swap table — filled in after verifying Nucleus paths with scripts/check_assets.py.
# Each entry: list of UsdFileCfg-ready usd paths for random per-instance choice.
USD_PROP_TABLE: dict[str, list[str]] = {
    "tree": [],
    "rock": [],
    "grass": [],
}

TRUNK_COLOR = (0.35, 0.23, 0.12)
CANOPY_COLOR = (0.10, 0.35, 0.12)


def make_tree_trunk_spawn(trunk_radius: float, trunk_height: float) -> sim_utils.CylinderCfg:
    return sim_utils.CylinderCfg(
        radius=trunk_radius,
        height=trunk_height,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=TRUNK_COLOR, roughness=0.9),
        semantic_tags=[("class", "tree")],
    )


def make_tree_canopy_spawn(canopy_radius: float, canopy_height: float) -> sim_utils.ConeCfg:
    # no collision_props: canopy must not block the robot
    return sim_utils.ConeCfg(
        radius=canopy_radius,
        height=canopy_height,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=CANOPY_COLOR, roughness=1.0),
        semantic_tags=[("class", "tree")],
    )


def make_rock_spawn(radius: float, grey: float) -> sim_utils.SphereCfg:
    return sim_utils.SphereCfg(
        radius=radius,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(grey, grey, grey * 0.95), roughness=1.0),
        semantic_tags=[("class", "rock")],
    )


def make_grass_spawn(radius: float, height: float, green: float) -> sim_utils.ConeCfg:
    # no collision_props and no rigid_props: purely visual, zero physics cost
    return sim_utils.ConeCfg(
        radius=radius,
        height=height,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, green, 0.10), roughness=1.0),
        semantic_tags=[("class", "grass")],
    )


PATH_COLOR = (0.55, 0.45, 0.28)  # dry dirt
WALL_COLOR = (0.85, 0.80, 0.70)
ROOF_COLOR = (0.55, 0.15, 0.12)


def make_path_segment_spawn(length: float, width: float) -> sim_utils.CuboidCfg:
    # visual only — the terrain below provides physics; slab is sunk into the ground
    return sim_utils.CuboidCfg(
        size=(length, width, 0.12),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=PATH_COLOR, roughness=1.0),
        semantic_tags=[("class", "path")],
    )


def make_house_body_spawn(width: float, depth: float, wall_height: float) -> sim_utils.CuboidCfg:
    return sim_utils.CuboidCfg(
        size=(width, depth, wall_height),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=WALL_COLOR, roughness=0.9),
        semantic_tags=[("class", "building")],
    )


def make_house_roof_spawn(width: float, depth: float, roof_height: float) -> sim_utils.CuboidCfg:
    # flat overhanging slab roof (visual only)
    return sim_utils.CuboidCfg(
        size=(width + 0.6, depth + 0.6, roof_height),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=ROOF_COLOR, roughness=0.8),
        semantic_tags=[("class", "building")],
    )


def make_usd_prop_spawn(kind: str, usd_path: str, with_collision: bool) -> sim_utils.UsdFileCfg:
    """USD-asset variant used when GrasslandScenarioCfg.use_usd_assets is True."""
    if not usd_path:
        raise ValueError(
            f"USD_PROP_TABLE['{kind}'] is empty — run scripts/check_assets.py online to discover "
            "valid Nucleus vegetation/rock assets and fill the table."
        )
    return sim_utils.UsdFileCfg(
        usd_path=usd_path,
        collision_props=sim_utils.CollisionPropertiesCfg() if with_collision else None,
        semantic_tags=[("class", kind)],
    )
