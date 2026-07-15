"""Score a vlm_drive.py run against the path it was told to follow.

Pure-python (no Isaac): rebuilds the layout from the seed and replays the pose stream, so it
can be run on a finished log or while a run is still going.

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/score_run.py --seed 42
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from outdoor_nav.placement import generate_grassland_layout
from outdoor_nav.scenario_cfg import GrasslandScenarioCfg


def load_poses(path: str) -> list[dict]:
    out = []
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") != "meta":
                out.append(rec)
    return out


def load_decisions(path: str) -> list[dict]:
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def main():
    ap = argparse.ArgumentParser(description="Score a VLM driving run.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pose_log", type=str, default="/tmp/outdoor_nav_pose.jsonl")
    ap.add_argument("--decisions_log", type=str, default="/tmp/outdoor_nav_vlm_decisions.jsonl")
    args = ap.parse_args()

    scenario = GrasslandScenarioCfg(seed=args.seed)
    layout = generate_grassland_layout(scenario)
    path = np.array(layout["path"])
    if not len(path):
        raise SystemExit("scenario has no path to score against")
    half_w = scenario.path_width / 2.0

    poses = load_poses(args.pose_log)
    if not poses:
        raise SystemExit(f"no poses in {args.pose_log}")

    xy = np.array([[p["x"], p["y"]] for p in poses])
    # distance from each pose to the path polyline (vertex approximation, matching the agent)
    d = np.min(np.hypot(xy[:, None, 0] - path[None, :, 0], xy[:, None, 1] - path[None, :, 1]), axis=1)

    on_path = d <= half_w
    step = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    seg = step.sum()

    # "keep driving along the path" makes the agent turn around at the end and come back, so
    # score the outbound leg separately — a round trip would otherwise look like pure weaving.
    turn = int(np.argmax(xy[:, 0]))
    out_dist = step[:turn].sum() if turn else 0.0
    progress = xy[turn, 0] - xy[0, 0]
    turned_around = turn < len(xy) - 5

    print(f"seed {args.seed}  |  path half-width {half_w:.2f} m  |  {len(poses)} pose samples")
    print("-" * 58)
    print(f"on-path fraction   {on_path.mean() * 100:5.1f} %   (within {half_w:.2f} m of centreline)")
    print(f"offset  mean/med   {d.mean():5.2f} / {np.median(d):.2f} m")
    print(f"offset  p90/max    {np.percentile(d, 90):5.2f} / {d.max():.2f} m")
    print(f"outbound leg       {progress:5.1f} m of +x   (walked {out_dist:.1f} m -> {out_dist / max(progress, 1e-6):.2f}x weave)")
    if turned_around:
        print(f"                   turned around at t={poses[turn]['t']:.0f}s (x={xy[turn, 0]:.1f}, path end) and drove back")
        print(f"                   on-path outbound {on_path[:turn].mean() * 100:.1f} %  |  return {on_path[turn:].mean() * 100:.1f} %")
    print(f"total walked       {seg:5.1f} m")

    # excursions: contiguous stretches off the path, and whether the agent recovered
    off = ~on_path
    runs, i = [], 0
    while i < len(off):
        if off[i]:
            j = i
            while j < len(off) and off[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    print(f"excursions off path {len(runs)}")
    for a, b in runs:
        recovered = b < len(off)
        t0, t1 = poses[a]["t"], poses[b - 1]["t"]
        print(
            f"   t={t0:6.1f}-{t1:6.1f}s  peak {d[a:b].max():.2f} m  "
            f"{'recovered' if recovered else 'NOT recovered (ran to end)'}"
        )

    decisions = load_decisions(args.decisions_log)
    if decisions:
        fns: dict[str, int] = {}
        for r in decisions:
            fn = r["decision"].get("function", "?")
            fns[fn] = fns.get(fn, 0) + 1
        print("-" * 58)
        print("decisions:", ", ".join(f"{k}={v}" for k, v in sorted(fns.items(), key=lambda kv: -kv[1])))
        wz = [r["decision"].get("args", {}).get("wz", 0.0) for r in decisions if r["decision"].get("function") == "set_velocity"]
        if len(wz) > 1:
            flips = sum(1 for a, b in zip(wz, wz[1:]) if a * b < 0)
            print(f"steering: mean |wz| {np.mean(np.abs(wz)):.2f}, sign flips {flips}/{len(wz) - 1} ticks")
            print("          (frequent flips = weaving; the agent re-decides from scratch each tick)")


if __name__ == "__main__":
    main()
