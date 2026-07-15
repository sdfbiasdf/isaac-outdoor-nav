"""Keyboard teleoperation of Go2 in the grassland scene + robot pose streaming.

Drive with the keyboard while the trained locomotion policy handles walking.
Robot pose is appended to a JSONL file every N steps — the live map
(scripts/live_map.py) and any pipeline component can consume that stream.

Keys (click the viewport first so it has focus):
    Arrow Up / Down     forward / backward
    Arrow Left / Right  strafe left / right
    Z / X               turn left / right
    (Numpad 8/2/4/6/7/9 also work)

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/teleop.py --seed 42 --enable_cameras
"""

import argparse

from isaaclab.app import AppLauncher

DEFAULT_POSE_LOG = "/tmp/outdoor_nav_pose.jsonl"

parser = argparse.ArgumentParser(description="Keyboard teleop in the grassland scene.")
parser.add_argument("--robot", type=str, default="spot", choices=["go2", "spot"], help="Robot preset.")
parser.add_argument("--checkpoint", type=str, default=None, help="Override the preset policy checkpoint.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pose_log", type=str, default=DEFAULT_POSE_LOG, help="JSONL pose stream path.")
parser.add_argument("--pose_every", type=int, default=5, help="Write pose every N env steps (5 -> 10 Hz).")
parser.add_argument("--max_speed", type=float, default=0.8, help="Forward speed at full keyboard deflection (m/s).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.headless:
    raise SystemExit("teleop.py needs the GUI for keyboard input — run without --headless.")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import math
import os

import torch

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import ManagerBasedRLEnv

from outdoor_nav.scenario_cfg import GrasslandScenarioCfg
from outdoor_nav.scene import inject_props, load_robot_preset, make_front_camera_cfg, make_terrain_cfg


def yaw_from_quat_wxyz(q: torch.Tensor) -> float:
    w, x, y, z = q.tolist()
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main():
    preset = load_robot_preset(args_cli.robot)
    checkpoint = args_cli.checkpoint or preset["checkpoint"]
    policy = torch.jit.load(checkpoint, map_location=args_cli.device)
    scenario = GrasslandScenarioCfg(seed=args_cli.seed)

    env_cfg = preset["env_cfg_class"]()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device
    env_cfg.curriculum = None
    env_cfg.scene.terrain = make_terrain_cfg(scenario)
    layout = inject_props(env_cfg.scene, scenario)
    if args_cli.enable_cameras:
        env_cfg.scene.front_camera = make_front_camera_cfg(
            mount_link=preset["mount_link"], mount_pos=preset["mount_pos"]
        )
    print(f"[TELEOP] robot={args_cli.robot} checkpoint={checkpoint}")

    # teleop owns the command: no heading controller, no resampling
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    # no episode timeout: drive as long as you want (falling still resets)
    env_cfg.episode_length_s = 1.0e9

    env = ManagerBasedRLEnv(cfg=env_cfg)

    keyboard = Se2Keyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.max_speed,
            v_y_sensitivity=0.4,
            omega_z_sensitivity=1.0,
        )
    )
    print(f"[TELEOP] keys: {keyboard}")
    print(f"[TELEOP] pose stream -> {args_cli.pose_log} (every {args_cli.pose_every} steps)")

    # fresh pose log per session
    pose_f = open(args_cli.pose_log, "w", buffering=1)
    meta = {"type": "meta", "seed": scenario.seed, "checksum": layout["checksum"]}
    pose_f.write(json.dumps(meta) + "\n")

    obs, _ = env.reset()
    cmd_tensor = env.command_manager.get_command("base_velocity")
    robot = env.scene["robot"]
    step = 0

    # Go2's RUN_A was trained in heading mode: omega = stiffness * heading_error (small, smooth)
    # -> emulate that so its rotation command stays in the training distribution.
    # Spot was trained with direct ang-vel commands -> pass keyboard omega through.
    heading_emulation = preset["heading_emulation"]
    HEADING_STIFFNESS = 0.5  # matches UniformVelocityCommandCfg.heading_control_stiffness
    target_heading = 0.0

    with torch.inference_mode():
        while simulation_app.is_running():
            # keyboard -> command tensor (read by the policy obs next step)
            kb = keyboard.advance().to(env.device)
            if heading_emulation:
                target_heading += kb[2].item() * env.step_dt * 1.5  # Z/X turn the target heading
                target_heading = math.atan2(math.sin(target_heading), math.cos(target_heading))
                yaw = yaw_from_quat_wxyz(robot.data.root_quat_w[0])
                heading_err = math.atan2(math.sin(target_heading - yaw), math.cos(target_heading - yaw))
                omega = max(-1.0, min(1.0, HEADING_STIFFNESS * heading_err))
            else:
                omega = kb[2].item()
            cmd_tensor[:, 0] = kb[0]
            cmd_tensor[:, 1] = kb[1]
            cmd_tensor[:, 2] = omega

            action = policy(obs["policy"])
            obs, _, _, _, _ = env.step(action)
            step += 1

            if step % args_cli.pose_every == 0:
                pos = robot.data.root_pos_w[0]
                quat = robot.data.root_quat_w[0]
                lin = robot.data.root_lin_vel_b[0]
                pose_f.write(
                    json.dumps(
                        {
                            "t": round(step * env.step_dt, 3),
                            "x": round(pos[0].item(), 4),
                            "y": round(pos[1].item(), 4),
                            "z": round(pos[2].item(), 4),
                            "yaw": round(yaw_from_quat_wxyz(quat), 4),
                            "vx": round(lin[0].item(), 3),
                            "cmd": [round(kb[0].item(), 2), round(kb[1].item(), 2), round(omega, 2)],
                        }
                    )
                    + "\n"
                )

    pose_f.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
