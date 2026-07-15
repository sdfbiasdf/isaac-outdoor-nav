"""Grassland scene assembly for Isaac Lab.

Builds an :class:`InteractiveSceneCfg` from a :class:`GrasslandScenarioCfg`.
Props are injected dynamically via ``setattr`` — ``InteractiveScene._add_entities_from_cfg``
iterates ``cfg.__dict__``, so dynamically added ``AssetBaseCfg`` entries spawn like
declared ones. The same helpers work on a ``ManagerBasedRLEnvCfg.scene`` (see
scripts/play_policy.py).

Requires the simulator app to be launched before import.
"""

from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains.height_field import HfRandomUniformTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

from . import assets_grassland as props
from .placement import generate_grassland_layout
from .scenario_cfg import GrasslandScenarioCfg

GRASS_GROUND_COLOR = (0.13, 0.30, 0.10)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """z-rotation as (w, x, y, z)."""
    return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


def make_terrain_cfg(scenario: GrasslandScenarioCfg) -> TerrainImporterCfg:
    """Gently-rough grassland ground (single mild height-field sub-terrain)."""
    generator = TerrainGeneratorCfg(
        seed=scenario.seed,
        size=scenario.area_size,
        num_rows=1,
        num_cols=1,
        border_width=scenario.border_width,
        horizontal_scale=0.1,
        vertical_scale=0.005,
        use_cache=False,
        sub_terrains={
            "grass_field": HfRandomUniformTerrainCfg(
                proportion=1.0,
                noise_range=scenario.terrain_roughness,
                noise_step=0.01,
                downsampled_scale=0.5,
            ),
        },
    )
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=generator,
        max_init_terrain_level=None,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=GRASS_GROUND_COLOR, roughness=1.0),
        debug_vis=False,
    )


# fixed colors so segmentation videos are consistent across clips/seeds (Cosmos conditioning)
SEMANTIC_MAPPING = {
    "class:tree": (34, 139, 34, 255),
    "class:rock": (128, 128, 128, 255),
    "class:grass": (0, 200, 80, 255),
    "class:ground": (80, 60, 20, 255),
    "class:path": (194, 178, 128, 255),
    "class:building": (178, 34, 34, 255),
    "class:robot": (204, 110, 248, 255),
    "class:UNLABELLED": (150, 150, 150, 255),
    "class:BACKGROUND": (135, 206, 235, 255),
}


_CAM_FORWARD_ROT = (0.5, -0.5, 0.5, -0.5)
"""ROS-convention camera (X right, Y down, Z optical) looking straight along robot +x."""


def _pitched_cam_rot(pitch_deg: float) -> tuple[float, float, float, float]:
    """Tilt the forward-looking camera down by ``pitch_deg`` about its own right (X) axis.

    Negated because a positive right-hand rotation about the ROS camera's X axis swings the
    optical axis toward -Y, i.e. *up*.
    """
    w1, x1, y1, z1 = _CAM_FORWARD_ROT
    half = math.radians(-pitch_deg) / 2.0
    w2, x2 = math.cos(half), math.sin(half)
    return (
        w1 * w2 - x1 * x2,
        w1 * x2 + x1 * w2,
        y1 * w2 + z1 * x2,
        z1 * w2 - y1 * x2,
    )


def make_front_camera_cfg(
    width: int = 640,
    height: int = 480,
    update_period: float = 0.1,
    with_segmentation: bool = False,
    mount_link: str = "base",
    mount_pos: tuple[float, float, float] = (0.28, 0.0, 0.08),
    hfov_deg: float = 90.0,
    pitch_deg: float = 15.0,
) -> CameraCfg:
    """RGB + depth (+ optional semantic seg) front camera, ROS convention.

    ``mount_link``/``mount_pos``: Go2 -> ("base", (0.28, 0, 0.08)); Spot -> ("body", (0.45, 0, 0.1)).
    Use ``update_period=0.0`` for per-step updates when recording video clips.

    ``hfov_deg`` 90 matches a RealSense-class nav camera; the ground ahead (and the path on
    it) has to be in frame for vision-driven steering, and a narrow lens fills the top of the
    image with sky instead. ``pitch_deg`` tilts down to trade that sky for nearby ground.
    """
    aperture = 20.955  # standard 1/1.8" sensor width used by Isaac's pinhole default
    focal_length = aperture / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))
    data_types = ["rgb", "distance_to_image_plane"]
    extra = {}
    if with_segmentation:
        data_types.append("semantic_segmentation")
        extra = {
            "colorize_semantic_segmentation": True,
            "semantic_segmentation_mapping": SEMANTIC_MAPPING,
        }
    return CameraCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{mount_link}/front_cam",
        update_period=update_period,
        height=height,
        width=width,
        data_types=data_types,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length, focus_distance=400.0, horizontal_aperture=aperture, clipping_range=(0.1, 1.0e5)
        ),
        offset=CameraCfg.OffsetCfg(pos=mount_pos, rot=_pitched_cam_rot(pitch_deg), convention="ros"),
        **extra,
    )


ISAACLAB_ROOT = os.environ.get("ISAACLAB_ROOT", "/home/maum/isaaclab_env/IsaacLab")
"""Isaac Lab checkout that holds the locomotion checkpoints. Override per machine:
``export ISAACLAB_ROOT=/path/to/IsaacLab`` (or pass --checkpoint to the scripts)."""

# robot-swap presets used by the scripts (env cfg class + checkpoint + camera mount)
ROBOT_PRESETS = {
    "go2": {
        "env_cfg": "isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg:UnitreeGo2FlatEnvCfg_PLAY",
        # locally trained (scripts/train_upright.py or Isaac Lab's own train.py)
        "checkpoint": f"{ISAACLAB_ROOT}/logs/rsl_rl/unitree_go2_flat/RUN_A/exported/policy.pt",
        "mount_link": "base",
        "mount_pos": (0.28, 0.0, 0.08),
        "heading_emulation": True,  # trained with heading controller -> emulate it in teleop
    },
    "spot": {
        "env_cfg": "isaaclab_tasks.manager_based.locomotion.velocity.config.spot.flat_env_cfg:SpotFlatEnvCfg_PLAY",
        # NVIDIA's pretrained checkpoint, fetched by Isaac Lab on first use
        "checkpoint": f"{ISAACLAB_ROOT}/.pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-Spot-v0/exported/policy.pt",
        "mount_link": "body",
        "mount_pos": (0.45, 0.0, 0.1),
        "heading_emulation": False,  # trained with direct ang-vel commands
    },
}


def load_robot_preset(name: str) -> dict:
    """Resolve a ROBOT_PRESETS entry, importing its env cfg class."""
    import importlib

    preset = dict(ROBOT_PRESETS[name])
    module_name, class_name = preset["env_cfg"].split(":")
    preset["env_cfg_class"] = getattr(importlib.import_module(module_name), class_name)
    return preset


def inject_props(scene_cfg, scenario: GrasslandScenarioCfg, layout: dict | None = None) -> dict:
    """Inject tree/rock/grass AssetBaseCfg entries into any InteractiveSceneCfg instance.

    Returns the layout used (generated from the scenario seed if not given).
    """
    if layout is None:
        layout = generate_grassland_layout(scenario)
    sink = 0.02  # bury prop bases slightly so nothing floats above terrain bumps

    for i, t in enumerate(layout["trees"]):
        rot = _yaw_quat(t["yaw"])
        if scenario.use_usd_assets:
            table = props.USD_PROP_TABLE["tree"]
            usd = table[i % len(table)] if table else ""
            setattr(
                scene_cfg,
                f"tree_{i:03d}",
                AssetBaseCfg(
                    prim_path=f"/World/Obstacles/Tree_{i:03d}",
                    spawn=props.make_usd_prop_spawn("tree", usd, with_collision=True),
                    init_state=AssetBaseCfg.InitialStateCfg(pos=(t["x"], t["y"], 0.0), rot=rot),
                ),
            )
        else:
            setattr(
                scene_cfg,
                f"tree_{i:03d}_trunk",
                AssetBaseCfg(
                    prim_path=f"/World/Obstacles/Tree_{i:03d}_trunk",
                    spawn=props.make_tree_trunk_spawn(t["trunk_radius"], t["trunk_height"]),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(t["x"], t["y"], t["trunk_height"] / 2.0 - sink), rot=rot
                    ),
                ),
            )
            setattr(
                scene_cfg,
                f"tree_{i:03d}_canopy",
                AssetBaseCfg(
                    prim_path=f"/World/Obstacles/Tree_{i:03d}_canopy",
                    spawn=props.make_tree_canopy_spawn(t["canopy_radius"], t["canopy_height"]),
                    init_state=AssetBaseCfg.InitialStateCfg(
                        pos=(t["x"], t["y"], t["trunk_height"] - sink + t["canopy_height"] / 2.0), rot=rot
                    ),
                ),
            )

    for i, r in enumerate(layout["rocks"]):
        setattr(
            scene_cfg,
            f"rock_{i:03d}",
            AssetBaseCfg(
                prim_path=f"/World/Obstacles/Rock_{i:03d}",
                spawn=props.make_rock_spawn(r["radius"], r["grey"]),
                # sink ~45% below grade for a boulder look
                init_state=AssetBaseCfg.InitialStateCfg(pos=(r["x"], r["y"], r["radius"] * 0.55), rot=_yaw_quat(r["yaw"])),
            ),
        )

    # dirt path: 1 m visual slabs along the polyline, sunk into the terrain (no colliders)
    path = layout.get("path", [])
    for i in range(0, len(path) - 2, 2):
        x0, y0 = path[i]
        x1, y1 = path[i + 2]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        seg_len = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        setattr(
            scene_cfg,
            f"path_{i // 2:03d}",
            AssetBaseCfg(
                prim_path=f"/World/Path/Seg_{i // 2:03d}",
                spawn=props.make_path_segment_spawn(seg_len * 1.2, scenario.path_width),
                # top of slab at ~0.08 m: clearly proud of the 0-4 cm terrain noise
                init_state=AssetBaseCfg.InitialStateCfg(pos=(cx, cy, 0.02), rot=_yaw_quat(yaw)),
            ),
        )

    for i, h in enumerate(layout.get("houses", [])):
        rot = _yaw_quat(h["yaw"])
        setattr(
            scene_cfg,
            f"house_{i:02d}_body",
            AssetBaseCfg(
                prim_path=f"/World/Obstacles/House_{i:02d}_body",
                spawn=props.make_house_body_spawn(h["width"], h["depth"], h["wall_height"]),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(h["x"], h["y"], h["wall_height"] / 2.0 - sink), rot=rot),
            ),
        )
        setattr(
            scene_cfg,
            f"house_{i:02d}_roof",
            AssetBaseCfg(
                prim_path=f"/World/Obstacles/House_{i:02d}_roof",
                spawn=props.make_house_roof_spawn(h["width"], h["depth"], h["roof_height"]),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(h["x"], h["y"], h["wall_height"] - sink + h["roof_height"] / 2.0), rot=rot
                ),
            ),
        )

    for i, g in enumerate(layout["grass"]):
        setattr(
            scene_cfg,
            f"grass_{i:03d}",
            AssetBaseCfg(
                prim_path=f"/World/Vegetation/Grass_{i:03d}",
                spawn=props.make_grass_spawn(g["radius"], g["height"], g["green"]),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(g["x"], g["y"], g["height"] / 2.0 - 0.01), rot=_yaw_quat(g["yaw"])),
            ),
        )
    return layout


@configclass
class GrasslandSceneCfg(InteractiveSceneCfg):
    """Static parts of the grassland scene (terrain is set in build_scene_cfg)."""

    terrain: TerrainImporterCfg = None

    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
    sun = AssetBaseCfg(
        prim_path="/World/sun",
        spawn=sim_utils.DistantLightCfg(intensity=3000.0, angle=0.53, color=(1.0, 0.98, 0.92)),
    )


def build_scene_cfg(
    scenario: GrasslandScenarioCfg,
    num_envs: int = 1,
    with_camera: bool = False,
) -> tuple[GrasslandSceneCfg, dict]:
    """Assemble the full scene cfg for a scenario. Returns (scene_cfg, layout)."""
    scene_cfg = GrasslandSceneCfg(num_envs=num_envs, env_spacing=2.5)
    scene_cfg.terrain = make_terrain_cfg(scenario)
    if with_camera:
        scene_cfg.front_camera = make_front_camera_cfg()
    layout = inject_props(scene_cfg, scenario)
    return scene_cfg, layout
