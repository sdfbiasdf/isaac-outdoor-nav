"""Smoke-test the procedural grassland scene (no policy).

.. code-block:: bash

    # headless smoke test
    /home/maum/isaaclab_env/IsaacLab/isaaclab.sh -p scripts/view_scene.py --seed 42 --headless --max_steps 200
    # GUI inspection
    /home/maum/isaaclab_env/IsaacLab/isaaclab.sh -p scripts/view_scene.py --seed 42
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Procedural grassland scene smoke test.")
parser.add_argument("--seed", type=int, default=42, help="Scenario seed.")
parser.add_argument("--num_trees", type=int, default=None)
parser.add_argument("--num_rocks", type=int, default=None)
parser.add_argument("--num_grass", type=int, default=None)
parser.add_argument("--max_steps", type=int, default=0, help="Exit after N sim steps (0 = run until closed).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext
from isaaclab.utils import Timer

from outdoor_nav.scenario_cfg import GrasslandScenarioCfg
from outdoor_nav.scene import build_scene_cfg


def main():
    scenario = GrasslandScenarioCfg(seed=args_cli.seed)
    if args_cli.num_trees is not None:
        scenario.num_trees = args_cli.num_trees
    if args_cli.num_rocks is not None:
        scenario.num_rocks = args_cli.num_rocks
    if args_cli.num_grass is not None:
        scenario.num_grass = args_cli.num_grass

    sim = SimulationContext(sim_utils.SimulationCfg(dt=0.005, device=args_cli.device))
    sim.set_camera_view(eye=[8.0, 8.0, 5.0], target=[0.0, 0.0, 0.5])

    scene_cfg, layout = build_scene_cfg(scenario, num_envs=1, with_camera=args_cli.enable_cameras)
    print(
        f"[SCENARIO] seed={scenario.seed} trees={len(layout['trees'])} rocks={len(layout['rocks'])} "
        f"grass={len(layout['grass'])} checksum={layout['checksum']}"
    )
    with Timer("[INFO] Time to create scene: "):
        scene = InteractiveScene(scene_cfg)

    sim.reset()
    n_path = len(sim_utils.find_matching_prim_paths("/World/Path/.*"))
    n_house = len(sim_utils.find_matching_prim_paths("/World/Obstacles/House.*"))
    print(f"[PRIMS] path_segments={n_path} house_prims={n_house}")
    print("[INFO]: Setup complete. Go2 holding default pose.")

    robot = scene["robot"]
    sim_dt = sim.get_physics_dt()
    count = 0
    while simulation_app.is_running():
        if args_cli.max_steps and count >= args_cli.max_steps:
            break
        # hold default standing pose
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        count += 1
        scene.update(sim_dt)

    # report final robot height as a sanity signal (should be ~0.30-0.40 m if standing)
    base_z = robot.data.root_pos_w[0, 2].item()
    print(f"[RESULT] steps={count} base_height={base_z:.3f} m checksum={layout['checksum']}")


if __name__ == "__main__":
    main()
    simulation_app.close()
