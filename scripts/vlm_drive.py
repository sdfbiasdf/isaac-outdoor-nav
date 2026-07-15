"""VLM closed-loop driving agent in the grassland scene.

Every decision tick, the front-camera RGB + robot pose + the task instruction are
sent to a vision-language model (OpenAI-compatible endpoint). The VLM replies with
ONE function call as JSON; the sim executes it and the loop repeats.

Functions exposed to the VLM:
    set_velocity(vx, vy, wz)   -- apply this command until the next decision
    stop()                     -- zero velocity
    get_robot_pose()           -- query: x, y, yaw (world frame)
    get_path_waypoints(n)      -- query: next n path waypoints ahead (privileged cheat)
    get_obstacles(radius)      -- query: nearby obstacles within radius (privileged cheat)
    done(reason)               -- declare the task finished

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/vlm_drive.py --robot spot \
        --instruction "길을 따라서 계속 주행해줘" --enable_cameras
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="VLM closed-loop driving in the grassland scene.")
parser.add_argument("--robot", type=str, default="spot", choices=["go2", "spot"])
parser.add_argument("--checkpoint", type=str, default=None, help="Override locomotion policy checkpoint.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--instruction", type=str, default="길을 따라서 계속 주행해줘. 장애물은 피해서.")
parser.add_argument("--vlm_url", type=str, default="http://localhost:18000/v1/chat/completions")
parser.add_argument("--vlm_model", type=str, default="qwen36-27b")
parser.add_argument("--tick_steps", type=int, default=75, help="Env steps between VLM decisions (75 -> 1.5 s).")
parser.add_argument("--max_ticks", type=int, default=200)
parser.add_argument("--max_queries_per_tick", type=int, default=3, help="get_* calls allowed before moving.")
parser.add_argument(
    "--oracle",
    type=str,
    default="none",
    choices=["none", "path", "all"],
    help="Privileged sim queries offered to the VLM. 'none' = vision only (odometry still given); "
    "'path' adds get_path_waypoints; 'all' adds get_obstacles too. Ground-truth waypoints hand the "
    "agent the answer, so keep this at 'none' to measure what the camera alone supports.",
)
parser.add_argument("--pose_log", type=str, default="/tmp/outdoor_nav_pose.jsonl")
parser.add_argument("--decisions_log", type=str, default="/tmp/outdoor_nav_vlm_decisions.jsonl")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# camera is mandatory here
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import base64
import json
import math
import re
import time

import cv2
import numpy as np
import requests
import torch

from isaaclab.envs import ManagerBasedRLEnv

from outdoor_nav.placement import dist_to_polyline
from outdoor_nav.scenario_cfg import GrasslandScenarioCfg
from outdoor_nav.scene import inject_props, load_robot_preset, make_front_camera_cfg, make_terrain_cfg

_PROMPT_HEAD = """You control a quadruped robot walking in an outdoor meadow. Each turn you receive
the robot's front-camera image, its pose, and the task instruction. Reply with EXACTLY ONE
function call as a JSON object — no other text, no markdown fences.

Functions:
  {"function": "set_velocity", "args": {"vx": <float -1..1>, "vy": <float -0.5..0.5>, "wz": <float -1..1>}, "reason": "<short>"}
      Body-frame velocity command held until your next decision (vx: forward+, wz: turn-left+).
  {"function": "stop", "args": {}, "reason": "<short>"}
  {"function": "get_robot_pose", "args": {}, "reason": "<short>"}
      The robot's own odometry (x, y, yaw). Says nothing about where the path is.
"""

_PROMPT_ORACLE_PATH = """  {"function": "get_path_waypoints", "args": {"n": <int 1..10>}, "reason": "<short>"}
      Next n waypoints of the dirt path AHEAD of the robot, in robot frame (x forward, y left, meters).
"""

_PROMPT_ORACLE_OBSTACLES = """  {"function": "get_obstacles", "args": {"radius": <float m>}, "reason": "<short>"}
      Nearby obstacles (trees/rocks/houses) in robot frame.
"""

_PROMPT_TAIL = """  {"function": "done", "args": {"reason": "<why>"}, "reason": "<short>"}

Rules:
- The dirt path is the wide BROWN/TAN strip on the ground; everything else underfoot is green grass.
- Steer from what you actually SEE. If the path is left of the image centre, turn left (wz > 0);
  if right, turn right (wz < 0); if it runs straight ahead, keep wz near 0.
- Trees are brown pillars with green cones on top; rocks are white spheres; both are solid.
- Prefer moderate speed (vx ~0.5). Query functions cost a turn but no sim time; movement
  functions execute for ~1.5 seconds."""

_PROMPT_LOST_VISION = """
- If you cannot see the path, say so in your reason and turn to look for it — do NOT guess a
  direction you have no evidence for."""

_PROMPT_LOST_ORACLE = """
- If you cannot see the path, say so in your reason and either turn to look for it or call
  get_path_waypoints — do NOT guess a direction you have no evidence for."""

ORACLE_FUNCTIONS = {"path": ["get_path_waypoints"], "all": ["get_path_waypoints", "get_obstacles"]}


def build_prompt(oracle: str) -> str:
    """Only advertise the functions this run actually allows.

    get_path_waypoints/get_obstacles read the layout straight out of the sim, so offering them
    makes a run privileged, not vision-only — the agent can simply be told where the path is.
    """
    body = _PROMPT_HEAD
    if oracle in ("path", "all"):
        body += _PROMPT_ORACLE_PATH
    if oracle == "all":
        body += _PROMPT_ORACLE_OBSTACLES
    return body + _PROMPT_TAIL + (_PROMPT_LOST_ORACLE if oracle in ("path", "all") else _PROMPT_LOST_VISION)


SYSTEM_PROMPT = build_prompt(args_cli.oracle)
ALLOWED_FUNCTIONS = ["set_velocity", "stop", "get_robot_pose", "done"] + ORACLE_FUNCTIONS.get(args_cli.oracle, [])


# Constrained decoding: the reply can only ever be one well-formed function call.
# "reason" is first so the model commits to a rationale before the function token.
DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "function": {"type": "string", "enum": ALLOWED_FUNCTIONS},
        "args": {
            "type": "object",
            "properties": {
                "vx": {"type": "number"},
                "vy": {"type": "number"},
                "wz": {"type": "number"},
                "n": {"type": "integer"},
                "radius": {"type": "number"},
                "reason": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    "required": ["reason", "function", "args"],
    "additionalProperties": False,
}


def encode_image_b64(rgb: np.ndarray, width: int = 512) -> str:
    h, w = rgb.shape[:2]
    scale = width / w
    small = cv2.resize(rgb, (width, int(h * scale)))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode()


def yaw_from_quat_wxyz(q: torch.Tensor) -> float:
    w, x, y, z = q.tolist()
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_robot_frame(px: float, py: float, rx: float, ry: float, ryaw: float) -> tuple[float, float]:
    dx, dy = px - rx, py - ry
    c, s = math.cos(-ryaw), math.sin(-ryaw)
    return (c * dx - s * dy, s * dx + c * dy)


def parse_decision(text: str) -> dict | None:
    """Extract the first JSON object from the VLM reply (tolerates fences/prose)."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) and "function" in obj else None
    except json.JSONDecodeError:
        return None


class GrasslandTools:
    """The six functions, grounded in the sim + layout."""

    def __init__(self, env, layout, robot):
        self.env = env
        self.layout = layout
        self.robot = robot
        self.path = np.array(layout["path"]) if layout["path"] else np.empty((0, 2))

    def pose(self) -> tuple[float, float, float]:
        p = self.robot.data.root_pos_w[0]
        yaw = yaw_from_quat_wxyz(self.robot.data.root_quat_w[0])
        return p[0].item(), p[1].item(), yaw

    def dist_to_path(self) -> float | None:
        """Scoring only — never shown to the VLM (see get_robot_pose)."""
        x, y, _ = self.pose()
        return dist_to_polyline(x, y, self.path) if len(self.path) else None

    def get_robot_pose(self) -> dict:
        """Odometry a real robot would have. Deliberately excludes distance-to-path: it is
        unsigned, so it cannot answer "steer left or right?" — the model just confabulates a
        side to justify it. Path following has to come from the camera."""
        x, y, yaw = self.pose()
        return {"x": round(x, 2), "y": round(y, 2), "yaw_deg": round(math.degrees(yaw))}

    def get_path_waypoints(self, n: int = 5) -> dict:
        if not len(self.path):
            return {"waypoints": [], "note": "no path in this scenario"}
        x, y, yaw = self.pose()
        # nearest path index, then waypoints ahead of it
        idx = int(np.argmin(np.hypot(self.path[:, 0] - x, self.path[:, 1] - y)))
        ahead = self.path[idx : idx + int(n) * 2 : 2]  # every ~1 m
        rel = [to_robot_frame(px, py, x, y, yaw) for px, py in ahead]
        return {"waypoints_robot_frame": [[round(a, 2), round(b, 2)] for a, b in rel]}

    def get_obstacles(self, radius: float = 5.0) -> dict:
        x, y, yaw = self.pose()
        out = []
        for kind, items, key in (
            ("tree", self.layout["trees"], "trunk_radius"),
            ("rock", self.layout["rocks"], "radius"),
            ("house", self.layout.get("houses", []), "width"),
        ):
            for it in items:
                d = math.hypot(it["x"] - x, it["y"] - y)
                if d <= radius:
                    rx, ry = to_robot_frame(it["x"], it["y"], x, y, yaw)
                    out.append({"kind": kind, "pos_robot_frame": [round(rx, 2), round(ry, 2)], "size": round(it[key], 2)})
        out.sort(key=lambda o: math.hypot(*o["pos_robot_frame"]))
        return {"obstacles": out[:12]}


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
    env_cfg.scene.front_camera = make_front_camera_cfg(mount_link=preset["mount_link"], mount_pos=preset["mount_pos"])
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.events.reset_base.params["pose_range"]["yaw"] = (0.0, 0.0)
    env_cfg.episode_length_s = 1.0e9

    env = ManagerBasedRLEnv(cfg=env_cfg)
    robot = env.scene["robot"]
    camera = env.scene["front_camera"]
    tools = GrasslandTools(env, layout, robot)
    cmd_tensor = env.command_manager.get_command("base_velocity")

    pose_f = open(args_cli.pose_log, "w", buffering=1)
    pose_f.write(json.dumps({"type": "meta", "seed": scenario.seed, "checksum": layout["checksum"]}) + "\n")
    dec_f = open(args_cli.decisions_log, "w", buffering=1)

    obs, _ = env.reset()
    print(f"[VLM-DRIVE] robot={args_cli.robot} model={args_cli.vlm_model} instruction={args_cli.instruction!r}")
    print(f"[VLM-DRIVE] oracle={args_cli.oracle} functions={ALLOWED_FUNCTIONS}")

    def run_steps(n: int, cmd: tuple[float, float, float]):
        nonlocal obs
        cmd_tensor[:, 0], cmd_tensor[:, 1], cmd_tensor[:, 2] = cmd
        for i in range(n):
            action = policy(obs["policy"])
            obs, _, _, _, _ = env.step(action)
            if i % 5 == 0:
                x, y, yaw = tools.pose()
                pose_f.write(json.dumps({"t": round(env.common_step_counter * env.step_dt, 2), "x": round(x, 3), "y": round(y, 3), "z": round(robot.data.root_pos_w[0, 2].item(), 3), "yaw": round(yaw, 3), "vx": round(robot.data.root_lin_vel_b[0, 0].item(), 2), "cmd": list(cmd)}) + "\n")

    use_schema = [True]  # server may not support guided decoding — fall back once and stay there
    timing = {"vlm_s": 0.0, "queries": 0}

    def query_vlm(messages: list) -> str:
        payload = {"model": args_cli.vlm_model, "messages": messages, "max_tokens": 400, "temperature": 0.2}
        if use_schema[0]:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "decision", "schema": DECISION_SCHEMA, "strict": True},
            }
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        t_req = time.time()
        r = requests.post(args_cli.vlm_url, json=payload, timeout=120)
        timing["vlm_s"] += time.time() - t_req
        timing["queries"] += 1
        if r.status_code == 400 and use_schema[0]:
            print(f"[VLM-DRIVE] guided decoding rejected ({r.text[:200]}) — falling back to free-form JSON")
            use_schema[0] = False
            return query_vlm(messages)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    current_cmd = (0.0, 0.0, 0.0)
    run_steps(50, current_cmd)  # settle

    with torch.inference_mode():
        for tick in range(args_cli.max_ticks):
            if not simulation_app.is_running():
                break
            t_tick, vlm_s0, q0 = time.time(), timing["vlm_s"], timing["queries"]
            rgb = camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            pose_info = tools.get_robot_pose()
            user_content = [
                {"type": "text", "text": f"Instruction: {args_cli.instruction}\nCurrent pose: {json.dumps(pose_info)}\nFront camera view:"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image_b64(rgb)}"}},
            ]
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_content}]

            decision = None
            for _ in range(args_cli.max_queries_per_tick + 1):
                try:
                    reply = query_vlm(messages)
                except Exception as e:
                    print(f"[TICK {tick}] VLM query failed: {e!r} — keeping last command")
                    break
                decision = parse_decision(reply)
                if decision is None:
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": "Reply with exactly one JSON function call."})
                    continue
                fn = decision.get("function")
                fa = decision.get("args", {}) or {}
                dec_f.write(json.dumps({"tick": tick, "decision": decision, "dist_to_path_m": tools.dist_to_path()}) + "\n")
                if fn in ("get_robot_pose", "get_path_waypoints", "get_obstacles"):
                    # guard the oracle even if guided decoding fell back to free-form JSON
                    if fn not in ALLOWED_FUNCTIONS:
                        result = {"error": f"{fn} is not available in this run"}
                    else:
                        result = getattr(tools, fn)(**fa)
                    messages.append({"role": "assistant", "content": json.dumps(decision)})
                    messages.append({"role": "user", "content": f"{fn} result: {json.dumps(result)}\nNow choose your next action."})
                    decision = None
                    continue
                break

            if decision is None:
                run_steps(args_cli.tick_steps, current_cmd)
                continue

            fn = decision.get("function")
            fa = decision.get("args", {}) or {}
            reason = decision.get("reason", "")
            if fn == "set_velocity":
                current_cmd = (
                    max(-1.0, min(1.0, float(fa.get("vx", 0.0)))),
                    max(-0.5, min(0.5, float(fa.get("vy", 0.0)))),
                    max(-1.0, min(1.0, float(fa.get("wz", 0.0)))),
                )
            elif fn == "stop":
                current_cmd = (0.0, 0.0, 0.0)
            elif fn == "done":
                print(f"[VLM-DRIVE] done at tick {tick}: {fa.get('reason', reason)}")
                break
            x, y, _ = tools.pose()
            run_steps(args_cli.tick_steps, current_cmd)
            dt = time.time() - t_tick
            vlm_dt, nq = timing["vlm_s"] - vlm_s0, timing["queries"] - q0
            print(
                f"[TICK {tick}] {fn}{fa} | {reason} | pos=({x:.1f},{y:.1f}) | "
                f"{dt:.1f}s/tick ({1.0 / dt:.2f} Hz) vlm={vlm_dt:.1f}s x{nq} sim={dt - vlm_dt:.1f}s"
            )

    x, y, yaw = tools.pose()
    d = tools.dist_to_path()
    print(f"[RESULT] final pos=({x:.2f}, {y:.2f}) dist_to_path={d if d is None else round(d, 2)}")
    if timing["queries"]:
        print(f"[RESULT] mean VLM round-trip {timing['vlm_s'] / timing['queries']:.2f}s over {timing['queries']} queries")
    pose_f.close()
    dec_f.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
