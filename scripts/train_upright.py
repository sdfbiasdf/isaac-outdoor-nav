"""Retrain the Go2 flat velocity policy with an upright-posture reward.

The stock Isaac-Velocity-Flat-Unitree-Go2-v0 reward set has no base-height term,
so both our RUN_A and NVIDIA's published checkpoint converge to a low crouching
trot (base z ~= 0.15-0.20 m). This script trains the same task with one added
reward: ``base_height_l2`` toward ``--target_height`` (default 0.32 m).

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/train_upright.py --headless \
        --num_envs 4096 --max_iterations 300
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train Go2 flat velocity policy with upright posture reward.")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=300)
parser.add_argument("--target_height", type=float, default=0.32, help="Desired base height (m).")
parser.add_argument("--height_weight", type=float, default=-15.0, help="Weight of base_height_l2 penalty.")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import RewardTermCfg as RewTerm

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2FlatPPORunnerCfg,
)
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def main():
    env_cfg = UnitreeGo2FlatEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device
    env_cfg.seed = args_cli.seed

    # the one change vs stock: penalize deviation from the target base height
    env_cfg.rewards.base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=args_cli.height_weight,
        params={"target_height": args_cli.target_height},
    )

    agent_cfg = UnitreeGo2FlatPPORunnerCfg()
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.seed = args_cli.seed
    agent_cfg.run_name = "upright"

    log_root = "/home/maum/isaaclab_env/IsaacLab/logs/rsl_rl/unitree_go2_flat"
    log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_upright")
    os.makedirs(log_dir, exist_ok=True)
    print(f"[INFO] Logging to: {log_dir}")

    env = ManagerBasedRLEnv(cfg=env_cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    runner.save(os.path.join(log_dir, "model_final.pt"))

    # export JIT/ONNX (same logic as scripts/reinforcement_learning/rsl_rl/play.py)
    policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
    normalizer = getattr(policy_nn, "actor_obs_normalizer", None)
    export_dir = os.path.join(log_dir, "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_dir, filename="policy.onnx")
    print(f"[RESULT] training done. exported: {export_dir}/policy.pt")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
