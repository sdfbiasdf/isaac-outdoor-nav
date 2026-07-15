"""Probe Nucleus for usable vegetation/rock USD assets (needs network).

Lists candidate asset directories and prints what exists, so USD_PROP_TABLE in
outdoor_nav/assets_grassland.py can be filled with verified paths.

.. code-block:: bash

    /home/maum/isaaclab_env/IsaacLab/isaaclab.sh -p scripts/check_assets.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Probe Nucleus vegetation/rock assets.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import omni.client

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, NVIDIA_NUCLEUS_DIR

CANDIDATE_DIRS = [
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Vegetation",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Vegetation/Trees",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Vegetation/Shrub",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Vegetation/Plant_Tropical",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Natural",
    f"{NVIDIA_NUCLEUS_DIR}/Materials/Base/Natural",
    f"{ISAAC_NUCLEUS_DIR}/Environments",
    f"{ISAAC_NUCLEUS_DIR}/Props",
]


def list_dir(url: str, depth: int = 0, max_depth: int = 1):
    result, entries = omni.client.list(url)
    if result != omni.client.Result.OK:
        print(f"{'  ' * depth}[MISSING] {url}")
        return
    print(f"{'  ' * depth}[OK] {url} ({len(entries)} entries)")
    for e in entries[:40]:
        name = e.relative_path
        is_dir = e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN
        print(f"{'  ' * (depth + 1)}- {name}{'/' if is_dir else ''}")
        if is_dir and depth < max_depth and ("Tree" in name or "Rock" in name or "Grass" in name or "Plant" in name):
            list_dir(f"{url}/{name}", depth + 1, max_depth)


def main():
    print(f"NVIDIA_NUCLEUS_DIR = {NVIDIA_NUCLEUS_DIR}")
    print(f"ISAAC_NUCLEUS_DIR  = {ISAAC_NUCLEUS_DIR}")
    for url in CANDIDATE_DIRS:
        list_dir(url)
        print()


if __name__ == "__main__":
    main()
    simulation_app.close()
