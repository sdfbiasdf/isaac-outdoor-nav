# outdoor_nav

Procedural outdoor grassland scenarios for quadruped navigation research in
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), plus a closed-loop **VLM driving agent** that
steers the robot from its front camera alone.

One integer seed determines the whole scene — terrain, a winding dirt path, trees, rocks, houses,
grass. Trees, rocks and houses are collidable; grass and the path surface are visual only.
Everything is built from primitives, so it runs with no asset downloads.

```
seed 42  ->  path + 25 trees + 40 rocks + 2 houses + 250 grass tufts, checksum 12d2ad1a6a4dd814
```

| | |
|---|---|
| **Robots** | Unitree Go2, Boston Dynamics Spot (swap with `--robot`) |
| **Sensors** | RGB + depth + optional semantic segmentation; 90° HFOV, pitched 15° down |
| **Control** | keyboard teleop, policy playback, or a VLM driving a six-function API |
| **Extras** | live web map, Cosmos-Transfer conditioning clips, run scoring |

Built for testing policy-based navigation (CAP / socialNav / logoplanner-style), generating
sim-to-real data with Cosmos Transfer, and as a possible benchmark base. Pedestrians are out of
scope for now but the prop-injection mechanism extends to them.

---

## Requirements

- Isaac Sim 5.1 + Isaac Lab 2.3 (developed against an editable Isaac Lab checkout)
- Python 3.10+, an RTX GPU (developed on a 16 GB RTX 5080)
- For `vlm_drive.py`: any OpenAI-compatible vision endpoint (tested with Qwen3.6-27B on vLLM)

```bash
pip install -e .                       # into the Isaac Sim python environment

export ISAACLAB_ROOT=/path/to/IsaacLab # if not /home/maum/isaaclab_env/IsaacLab
```

Run everything with the Isaac python interpreter, not a bare `python`:

```bash
ISAAC_PY=/home/maum/isaaclab_env/bin/python
```

---

## Quick start

```bash
# 0) layout only — no simulator, ~1 s. Prints the placement and its checksum.
$ISAAC_PY -m outdoor_nav.placement --seed 42

# 1) look at the scene (no policy)
$ISAAC_PY scripts/view_scene.py --seed 42

# 2) drive a trained locomotion policy around, saving camera frames
$ISAAC_PY scripts/play_policy.py --seed 42 --enable_cameras --num_steps 600 --save_every 100

# 3) drive it yourself (arrow keys + Z/X), with a live map at http://localhost:8300
$ISAAC_PY scripts/teleop.py --robot spot --enable_cameras &
$ISAAC_PY scripts/live_map.py --seed 42

# 4) let a VLM drive from the camera
$ISAAC_PY -u scripts/vlm_drive.py --robot spot \
    --instruction "Follow the path. Avoid obstacles." \
    --vlm_url http://localhost:18000/v1/chat/completions --vlm_model qwen36-27b

# 5) score what happened
$ISAAC_PY scripts/score_run.py --seed 42
```

A different `--seed` gives a completely different layout; the same seed always reproduces the same
one (verify with the printed checksum).

> Use `python -u` for long runs. Stdout is block-buffered when redirected, and Isaac Sim tends to
> exit hard enough to lose the tail of the log.

---

## The VLM driving agent

`scripts/vlm_drive.py` closes a perception → decision → action loop around any vision LLM. Each tick
it sends the front-camera frame (512 px JPEG as a base64 data URI), the instruction and the robot's
odometry, and gets back exactly one function call:

```json
{"reason": "The dirt path is visible on the right side of the image. I need to turn right to align with it.",
 "function": "set_velocity", "args": {"vx": 0.5, "vy": 0.0, "wz": -0.5}}
```

Three control rates are stacked:

| layer | rate | who |
|---|---|---|
| physics | 500 Hz | PhysX |
| locomotion policy | 50 Hz | pretrained RL policy (joint targets) |
| **VLM decision** | **0.67 Hz** | `set_velocity(vx, vy, wz)`, held until the next decision |

The VLM never touches joints — it issues body-frame velocity commands that the locomotion policy
executes. Queries are synchronous, so sim time is frozen while the model thinks: wall-clock is
~5.5 s/tick, but the control loop is an exact 0.67 Hz in sim time. The bottleneck is rendering
(~4.0 s), not the model (~1.4 s).

**No memory.** The message list is rebuilt every tick, so the model sees only the current frame. It
does not know what it did 1.5 s ago.

### Function API

| function | availability |
|---|---|
| `set_velocity(vx, vy, wz)`, `stop()`, `done(reason)` | always |
| `get_robot_pose()` → x, y, yaw | always (odometry a real robot has) |
| `get_path_waypoints(n)` → path ahead, robot frame | `--oracle path` |
| `get_obstacles(radius)` → trees/rocks/houses, robot frame | `--oracle all` |

`--oracle` (default `none`) gates privileged sim queries. These read the layout straight out of the
simulator, so offering them makes a run privileged rather than vision-only. Gating is enforced in
three places: the prompt omits the function, the JSON schema's enum excludes it, and the dispatcher
refuses it.

`get_robot_pose` deliberately does **not** report distance-to-path. That distance is unsigned, so it
cannot answer "steer left or right?" — feeding it to the model just makes it invent a side to
justify the number. Path following has to come from the camera. The distance is still computed, but
only for scoring.

### Output is schema-constrained

Replies go through vLLM guided decoding (`response_format: json_schema`), so prose, markdown fences
and truncated reasoning are impossible. `reason` is the schema's first field, which makes the model
state a rationale before committing to a function. Without this, Qwen3.6 spent its whole token
budget thinking out loud and never reached the JSON.

---

## Results (seed 42, Spot, Qwen3.6-27B, 80 ticks per run)

| | **vision only** | with path oracle |
|---|---|---|
| on-path fraction | 66.3 % | 68.9 % |
| offset mean | 0.57 m | 0.61 m |
| offset p90 / max | **0.96 / 1.21 m** | 1.17 / 2.00 m |
| outbound leg | 19.5 m (1.24× weave) | 21.1 m (1.21×) |
| excursions off path | **9** | 12 |
| steering sign flips | 39/79 ticks | 38/79 ticks |

On-path means within 0.75 m of the centreline (the path is 1.5 m wide). Both runs drove the full
~20 m path, reached its far end, turned around and drove back — the instruction said to *keep*
following the path, and neither called `done()`.

Two findings, on a single run per condition (n = 1, so treat small gaps as noise):

1. **The oracle barely helped.** Exact path waypoints moved on-path fraction by ~2.6 pp and made the
   tails worse. The camera alone is sufficient for this task.
2. **Weaving is a memory problem, not a perception problem.** Steering direction flips on about half
   of all ticks, *identically* in both runs. Perfect path knowledge did not damp it, because the
   agent re-decides from scratch each tick and cannot know which way it just turned.

Scoring separates the outbound leg from the return trip. A round trip scored as one leg inflates the
weave ratio to 2.8× and hides what actually happened.

---

## Layout

```
outdoor_nav/
  scenario_cfg.py      GrasslandScenarioCfg — seed, area, densities, path/house params (no Isaac deps)
  placement.py         seed -> layout: rejection sampling + Catmull-Rom path (numpy only, standalone)
  assets_grassland.py  primitive spawner factories (+ USD swap table, semantic tags)
  scene.py             InteractiveSceneCfg assembly, camera cfg, robot presets
scripts/
  view_scene.py        scene smoke test
  play_policy.py       policy playback + RGB/depth frame capture
  teleop.py            keyboard driving + pose stream
  live_map.py          web map on :8300 (pure python, tails the pose stream)
  vlm_drive.py         closed-loop VLM driving agent
  score_run.py         score a run against the path (pure python)
  record_cosmos_clips.py  Cosmos-Transfer conditioning clips (rgb/depth/seg/edge + spec)
  train_upright.py     Go2 flat + base_height_l2 reward variant
  check_assets.py      probe Nucleus for vegetation USDs
```

**Prop injection.** `InteractiveScene._add_entities_from_cfg` iterates `cfg.__dict__`, so procedural
props go in with `setattr(scene_cfg, "tree_001", AssetBaseCfg(...))` and are picked up like declared
entities. Works on `ManagerBasedRLEnvCfg.scene` too.

**Collision semantics** come from the spawner: `collision_props=CollisionPropertiesCfg()` makes a
collider, omitting it makes the prop visual-only. Tree trunks, rocks and house bodies collide;
canopies, grass and the path slab do not.

**Semantic tags.** Every prop carries a class label, so adding `"semantic_segmentation"` to the
camera's `data_types` is enough to get segmentation out. Class colours are pinned in
`scene.SEMANTIC_MAPPING`.

**Pose stream.** `teleop.py` and `vlm_drive.py` both write `/tmp/outdoor_nav_pose.jsonl` (10 Hz
JSONL) in the same format, so the live map and the scorer work with either.

**USD assets.** Run `scripts/check_assets.py` online to resolve Nucleus vegetation paths, fill in
`assets_grassland.USD_PROP_TABLE`, then set `use_usd_assets=True`.

---

## Camera

`make_front_camera_cfg(hfov_deg=90, pitch_deg=15)`. Both defaults matter for vision-driven control:

- **90° HFOV** (`focal = aperture / (2·tan(hfov/2))`). Isaac's 24 mm default gives 47°, too narrow to
  see a path beside the robot, and it fills the top of the frame with sky.
- **15° down.** In the ROS camera convention (X right, Y down, Z optical), a *positive* rotation
  about X swings the optical axis **up**, so the pitch quaternion negates the angle. Verify by
  rendering rather than by trusting the maths: at 15° down the horizon sits ~30 % from the top.

## Locomotion checkpoints

- Spot uses NVIDIA's pretrained `Isaac-Velocity-Flat-Spot-v0` checkpoint (upright, ~0.53 m) and was
  trained with direct angular-velocity commands.
- Go2 uses a locally trained flat policy. It was trained in *heading* mode, so teleop emulates a
  heading controller (`omega = clamp(0.5 · heading_error)`) to keep its command in-distribution;
  injecting raw ωz makes its turning look wrong.
- Flat policies here are blind (no height scan) — keep `terrain_roughness` ≤ 4 cm.
- If an exported policy just stands still, suspect a stale `exported/policy.pt` and re-export it from
  the checkpoint you actually mean to use.

## Cosmos Transfer capture

Capture conditioning clips locally, run the transfer on a bigger GPU elsewhere.

```bash
$ISAAC_PY scripts/record_cosmos_clips.py --seed 42 --headless --num_clips 4
```

Writes `cosmos_clips/seed<S>/clip_XXXX/` — `rgb.mp4`, `depth.mp4` (inverse-depth normalised),
`segmentation.mp4` (fixed class colours), `edge.mp4` (Canny), `depth_raw.npz` (float16 metres),
`segmentation_labels.json`, `controlnet_spec.json`. 121 frames at 1280×720 per clip.

For primitive scenes the defaults weight depth/seg high (0.6) and edge/vis low (0.15), so Cosmos is
free to replace a cone silhouette with a real tree. After switching to USD assets, raise edge/vis to
pin the structure harder. Check `controlnet_spec.json` field names against the cosmos-transfer
version you actually run — the schema moves.

## Extending

- **Pedestrians / dynamic agents**: reserve `/World/Agents/*`, add spawn specs to
  `GrasslandScenarioCfg`, inject with the same `setattr` mechanism.
- **A gym navigation task**: feed `build_scene_cfg()` into `ManagerBasedRLEnvCfg.scene` and register
  it following `isaaclab_tasks/manager_based/navigation/`.
- **Memory for the VLM agent**: the weaving result above suggests putting the previous command in the
  prompt is the cheapest thing to try next.

## License

MIT
