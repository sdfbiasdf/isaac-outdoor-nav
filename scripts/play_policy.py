"""Drive Go2 through the procedural grassland with the trained flat-terrain policy.

Loads the exported JIT policy and reuses the exact observation/action pipeline the
policy was trained with (UnitreeGo2FlatEnvCfg_PLAY), with the scene swapped for the
procedural grassland. Saves RGB/depth frames from the onboard camera.

.. code-block:: bash

    /home/maum/isaaclab_env/IsaacLab/isaaclab.sh -p scripts/play_policy.py \
        --seed 42 --enable_cameras --headless --num_steps 600
"""

import argparse
import os

from isaaclab.app import AppLauncher

# RUN_A: stock flat policy — smooth gait but low posture (~0.17 m). User prefers this.
# 2026-07-14_10-20-35_upright: +base_height_l2 reward — upright (~0.30 m) but choppier motion.
# RUN_B is a failed run (reward -1.89) — do not use.
_ISAACLAB_ROOT = os.environ.get("ISAACLAB_ROOT", "/home/maum/isaaclab_env/IsaacLab")
DEFAULT_CHECKPOINT = f"{_ISAACLAB_ROOT}/logs/rsl_rl/unitree_go2_flat/RUN_A/exported/policy.pt"

parser = argparse.ArgumentParser(description="Go2 flat policy in procedural grassland.")
parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Path to JIT-exported policy.pt")
parser.add_argument("--seed", type=int, default=42, help="Scenario seed.")
parser.add_argument("--forward_vel", type=float, default=0.5, help="Constant forward velocity command (m/s).")
parser.add_argument("--num_steps", type=int, default=0, help="Exit after N env steps (0 = run until closed).")
parser.add_argument("--save_every", type=int, default=50, help="Save camera frames every N env steps (0 = off).")
parser.add_argument("--output_dir", type=str, default=None, help="Frame output dir (default: <repo>/output).")
parser.add_argument("--stock_terrain", action="store_true", help="Keep the original flat plane (no grassland) for A/B debugging.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import numpy as np
import torch
from PIL import Image

from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg_PLAY

from outdoor_nav.scenario_cfg import GrasslandScenarioCfg
from outdoor_nav.scene import inject_props, make_front_camera_cfg, make_terrain_cfg


def save_frames(camera, output_dir: str, seed: int, step: int):
    rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
    if rgb.dtype != np.uint8:
        rgb = (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(os.path.join(output_dir, f"seed{seed}_step{step:05d}_rgb.png"))

    depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    depth = np.squeeze(depth)
    np.save(os.path.join(output_dir, f"seed{seed}_step{step:05d}_depth.npy"), depth)
    # 8-bit visualization: clip to 10 m
    depth_vis = (np.clip(depth, 0.0, 10.0) / 10.0 * 255).astype(np.uint8)
    Image.fromarray(depth_vis).save(os.path.join(output_dir, f"seed{seed}_step{step:05d}_depth.png"))


def main():
    policy = torch.jit.load(args_cli.checkpoint, map_location=args_cli.device)

    scenario = GrasslandScenarioCfg(seed=args_cli.seed)

    # base env cfg: exact obs/action pipeline the flat policy was trained with
    env_cfg = UnitreeGo2FlatEnvCfg_PLAY()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.curriculum = None

    # swap ground for the procedural grassland and inject props
    if not args_cli.stock_terrain:
        env_cfg.scene.terrain = make_terrain_cfg(scenario)
        layout = inject_props(env_cfg.scene, scenario)
        print(f"[SCENARIO] seed={scenario.seed} checksum={layout['checksum']}")
    else:
        print("[SCENARIO] stock flat plane (A/B debug mode)")

    # onboard camera: spawn whenever cameras are enabled; frame saving is a separate switch
    use_camera = args_cli.enable_cameras
    save_frames_enabled = use_camera and args_cli.save_every > 0
    if use_camera:
        env_cfg.scene.front_camera = make_front_camera_cfg()

    # spawn facing +x (path direction) instead of a random yaw, for consistent runs
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)

    # constant forward command (blind flat policy, heading held at 0)
    ranges = env_cfg.commands.base_velocity.ranges
    ranges.lin_vel_x = (args_cli.forward_vel, args_cli.forward_vel)
    ranges.lin_vel_y = (0.0, 0.0)
    ranges.ang_vel_z = (0.0, 0.0)
    ranges.heading = (0.0, 0.0)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0

    env = ManagerBasedRLEnv(cfg=env_cfg)

    output_dir = args_cli.output_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    if save_frames_enabled:
        os.makedirs(output_dir, exist_ok=True)

    obs, _ = env.reset()
    step = 0
    resets = 0
    with torch.inference_mode():
        while simulation_app.is_running():
            if args_cli.num_steps and step >= args_cli.num_steps:
                break
            action = policy(obs["policy"])
            obs, _, terminated, truncated, _ = env.step(action)
            if (terminated | truncated).any():
                resets += 1
                print(f"[RESET {resets}] at step {step} (terminated={terminated.any().item()})")
            step += 1
            if save_frames_enabled and step % args_cli.save_every == 0:
                save_frames(env.scene["front_camera"], output_dir, scenario.seed, step)
            if step % 100 == 0:
                pos = env.scene["robot"].data.root_pos_w[0]
                cmd = env.command_manager.get_command("base_velocity")[0]
                act_norm = action.norm().item()
                print(
                    f"[STEP {step}] base pos = ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) "
                    f"cmd = ({cmd[0]:.2f}, {cmd[1]:.2f}, {cmd[2]:.2f}) |action| = {act_norm:.2f}"
                )

    pos = env.scene["robot"].data.root_pos_w[0]
    print(f"[RESULT] steps={step} final base pos = ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})")
    if save_frames_enabled:
        print(f"[RESULT] frames saved to {output_dir}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
