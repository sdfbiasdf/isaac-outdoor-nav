"""Scenario configuration for procedural grassland scenes.

Plain dataclass (no Isaac imports) so it can be used and tested without the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GrasslandScenarioCfg:
    """One seed fully determines one scenario layout."""

    seed: int = 42

    # arena
    area_size: tuple[float, float] = (40.0, 40.0)
    """Usable terrain size in meters (x, y), centered at the world origin."""
    border_width: float = 5.0
    """Flat border added around the area by the terrain generator."""
    terrain_roughness: tuple[float, float] = (0.0, 0.04)
    """Height-field noise range in meters. Keep <= ~0.04 for the blind flat policy."""

    # prop counts
    num_trees: int = 25
    num_rocks: int = 40
    num_grass: int = 250

    # placement constraints (meters)
    min_tree_spacing: float = 3.0
    min_rock_spacing: float = 1.0
    min_grass_spacing: float = 0.5
    robot_spawn: tuple[float, float] = (0.0, 0.0)
    robot_keepout_radius: float = 2.5

    # prop dimension ranges (min, max), meters
    trunk_radius_range: tuple[float, float] = (0.12, 0.30)
    trunk_height_range: tuple[float, float] = (2.2, 4.0)
    canopy_radius_scale: tuple[float, float] = (3.0, 5.0)  # x trunk radius
    rock_radius_range: tuple[float, float] = (0.15, 0.60)
    grass_radius_range: tuple[float, float] = (0.04, 0.09)
    grass_height_range: tuple[float, float] = (0.15, 0.35)

    # path (dirt trail through the meadow; robot spawns on it)
    with_path: bool = True
    path_width: float = 1.5
    path_clearance: float = 0.5
    """Extra margin (m) beyond the path edge that trees/rocks must keep clear of."""

    # houses (landmarks beside the path, static colliders)
    num_houses: int = 2
    house_offset_range: tuple[float, float] = (4.0, 7.0)
    """Distance range (m) from the path centerline to a house center."""

    # asset source
    use_usd_assets: bool = False
    """False: primitive props (offline-safe). True: USD props from the Nucleus swap table."""

    # extension point (out of scope for now): dynamic agent spawn specs
    agents: list = field(default_factory=list)
