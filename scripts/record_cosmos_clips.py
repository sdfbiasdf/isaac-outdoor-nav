"""Record Cosmos-Transfer conditioning clips from the grassland scene.

Drives Go2 with the trained flat policy and captures synchronized
RGB / depth / semantic-segmentation (+ Canny edge) sequences, encoded as per-clip
MP4 videos plus a controlnet spec JSON — the input package for Cosmos Transfer
running on a separate GPU server.

Output layout (per clip):

    <output_dir>/seed<S>/clip_0000/
        rgb/frame_0000.png ...      rgb.mp4
        depth/frame_0000.png ...    depth.mp4        (normalized inverse depth)
        segmentation/...            segmentation.mp4 (fixed class colors)
        edge/...                    edge.mp4         (Canny from RGB)
        depth_raw.npz               (float16 meters, for custom preprocessing)
        segmentation_labels.json    (idToLabels from the renderer)
        controlnet_spec.json        (prompt + control weights template)

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/record_cosmos_clips.py \
        --seed 42 --headless --enable_cameras --num_clips 2 --frames_per_clip 121
"""

import argparse
import os

from isaaclab.app import AppLauncher

_ISAACLAB_ROOT = os.environ.get("ISAACLAB_ROOT", "/home/maum/isaaclab_env/IsaacLab")
DEFAULT_CHECKPOINT = f"{_ISAACLAB_ROOT}/logs/rsl_rl/unitree_go2_flat/RUN_A/exported/policy.pt"

parser = argparse.ArgumentParser(description="Record Cosmos conditioning clips in the grassland scene.")
parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
parser.add_argument("--seed", type=int, default=42, help="Scenario seed.")
parser.add_argument("--forward_vel", type=float, default=0.5)
parser.add_argument("--num_clips", type=int, default=2)
parser.add_argument("--frames_per_clip", type=int, default=121, help="121 is a common Cosmos clip length.")
parser.add_argument("--capture_every", type=int, default=2, help="Capture a frame every N env steps (2 -> 25 fps).")
parser.add_argument("--warmup_steps", type=int, default=100, help="Env steps before the first clip.")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--output_dir", type=str, default=None, help="Default: <repo>/cosmos_clips")
parser.add_argument(
    "--prompt",
    type=str,
    default=(
        "A photorealistic first-person video from a quadruped robot walking through a natural "
        "grassland meadow with scattered pine trees and granite boulders, soft afternoon "
        "sunlight, realistic grass, 4k nature documentary footage."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# cameras are mandatory for this script
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json

import cv2
import numpy as np
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sim.utils.semantics import add_labels
from isaaclab.sim.utils.stage import get_current_stage

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg_PLAY

from outdoor_nav.scenario_cfg import GrasslandScenarioCfg
from outdoor_nav.scene import inject_props, make_front_camera_cfg, make_terrain_cfg

DEPTH_MIN, DEPTH_MAX = 0.1, 30.0  # meters, for inverse-depth video normalization


def to_uint8_rgb(rgb_t: torch.Tensor) -> np.ndarray:
    rgb = rgb_t.detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    return rgb[..., :3]


def depth_to_uint8(depth_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Returns (raw float16 meters, uint8 inverse-depth visualization)."""
    depth = np.squeeze(depth_t.detach().cpu().numpy()).astype(np.float32)
    depth_clipped = np.clip(depth, DEPTH_MIN, DEPTH_MAX)
    inv = 1.0 / depth_clipped
    inv_norm = (inv - 1.0 / DEPTH_MAX) / (1.0 / DEPTH_MIN - 1.0 / DEPTH_MAX)
    return depth.astype(np.float16), (inv_norm * 255).astype(np.uint8)


def encode_mp4(frames: list[np.ndarray], path: str, fps: float):
    """Encode frames (uint8 HxW or HxWx3, RGB) to mp4."""
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        if f.ndim == 2:
            f = np.stack([f] * 3, axis=-1)
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def main():
    policy = torch.jit.load(args_cli.checkpoint, map_location=args_cli.device)
    scenario = GrasslandScenarioCfg(seed=args_cli.seed)

    env_cfg = UnitreeGo2FlatEnvCfg_PLAY()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.curriculum = None
    env_cfg.scene.terrain = make_terrain_cfg(scenario)
    layout = inject_props(env_cfg.scene, scenario)
    env_cfg.scene.front_camera = make_front_camera_cfg(
        width=args_cli.width, height=args_cli.height, update_period=0.0, with_segmentation=True
    )

    ranges = env_cfg.commands.base_velocity.ranges
    ranges.lin_vel_x = (args_cli.forward_vel, args_cli.forward_vel)
    ranges.lin_vel_y = (0.0, 0.0)
    ranges.ang_vel_z = (0.0, 0.0)
    ranges.heading = (0.0, 0.0)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0

    env = ManagerBasedRLEnv(cfg=env_cfg)

    # label prims that were not spawned with semantic_tags (props already carry theirs)
    stage = get_current_stage()
    add_labels(stage.GetPrimAtPath("/World/ground"), ["ground"])
    add_labels(stage.GetPrimAtPath("/World/envs/env_0/Robot"), ["robot"])

    out_root = args_cli.output_dir or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cosmos_clips"
    )
    out_root = os.path.join(out_root, f"seed{scenario.seed}")
    os.makedirs(out_root, exist_ok=True)
    fps = 1.0 / (env.step_dt * args_cli.capture_every)
    print(f"[SCENARIO] seed={scenario.seed} checksum={layout['checksum']} fps={fps:.1f}")

    camera = env.scene["front_camera"]
    obs, _ = env.reset()

    def policy_step(o):
        action = policy(o["policy"])
        return env.step(action)[0]

    with torch.inference_mode():
        for _ in range(args_cli.warmup_steps):
            obs = policy_step(obs)

        for clip_idx in range(args_cli.num_clips):
            clip_dir = os.path.join(out_root, f"clip_{clip_idx:04d}")
            for sub in ("rgb", "depth", "segmentation", "edge"):
                os.makedirs(os.path.join(clip_dir, sub), exist_ok=True)

            rgb_frames, depth_frames, seg_frames, edge_frames, depth_raw = [], [], [], [], []
            for frame_idx in range(args_cli.frames_per_clip):
                for _ in range(args_cli.capture_every):
                    obs = policy_step(obs)

                rgb = to_uint8_rgb(camera.data.output["rgb"][0])
                raw, depth_vis = depth_to_uint8(camera.data.output["distance_to_image_plane"][0])
                seg = camera.data.output["semantic_segmentation"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                edge = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)

                rgb_frames.append(rgb)
                depth_frames.append(depth_vis)
                seg_frames.append(seg)
                edge_frames.append(edge)
                depth_raw.append(raw)

                cv2.imwrite(os.path.join(clip_dir, "rgb", f"frame_{frame_idx:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(clip_dir, "depth", f"frame_{frame_idx:04d}.png"), depth_vis)
                cv2.imwrite(os.path.join(clip_dir, "segmentation", f"frame_{frame_idx:04d}.png"), cv2.cvtColor(seg, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(clip_dir, "edge", f"frame_{frame_idx:04d}.png"), edge)

            encode_mp4(rgb_frames, os.path.join(clip_dir, "rgb.mp4"), fps)
            encode_mp4(depth_frames, os.path.join(clip_dir, "depth.mp4"), fps)
            encode_mp4(seg_frames, os.path.join(clip_dir, "segmentation.mp4"), fps)
            encode_mp4(edge_frames, os.path.join(clip_dir, "edge.mp4"), fps)
            np.savez_compressed(os.path.join(clip_dir, "depth_raw.npz"), depth=np.stack(depth_raw))

            # renderer's id->label map for this clip
            info = camera.data.info[0].get("semantic_segmentation", {})
            with open(os.path.join(clip_dir, "segmentation_labels.json"), "w") as f:
                json.dump({str(k): str(v) for k, v in dict(info.get("idToLabels", {})).items()}, f, indent=2)

            # Cosmos-Transfer2.5 controlnet spec (schema per cosmos-transfer2.5/docs/inference.md).
            # Weights favor depth/seg so the model is free to replace primitive silhouettes
            # with realistic assets; raise edge/vis after switching to detailed USD props.
            with open(os.path.join(clip_dir, "prompt.json"), "w") as f:
                json.dump({"prompt": args_cli.prompt}, f, indent=2)
            spec = {
                "prompt": args_cli.prompt,  # inline; switch to {"prompt_path": "prompt.json"} if the version requires it
                "video_path": "rgb.mp4",
                "guidance": 3,
                "vis": {"control_weight": 0.15},
                "edge": {"control_path": "edge.mp4", "control_weight": 0.15},
                "depth": {"control_path": "depth.mp4", "control_weight": 0.6},
                "seg": {"control_path": "segmentation.mp4", "control_weight": 0.6},
                "_meta": {
                    "scenario_seed": scenario.seed,
                    "layout_checksum": layout["checksum"],
                    "fps": fps,
                    "resolution": [args_cli.width, args_cli.height],
                },
            }
            with open(os.path.join(clip_dir, "controlnet_spec.json"), "w") as f:
                json.dump(spec, f, indent=2)

            pos = env.scene["robot"].data.root_pos_w[0]
            print(f"[CLIP {clip_idx}] {args_cli.frames_per_clip} frames -> {clip_dir} (base at {pos[0]:.1f},{pos[1]:.1f})")

    print(f"[RESULT] {args_cli.num_clips} clips written to {out_root}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
