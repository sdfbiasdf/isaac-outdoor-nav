"""Live 2D map of the grassland scene with the robot's position.

Pure-python (no Isaac): rebuilds the layout from the seed, serves a small web
page that draws the map on a canvas and follows the pose stream written by
scripts/teleop.py (or any writer of the same JSONL format).

.. code-block:: bash

    /home/maum/isaaclab_env/bin/python scripts/live_map.py --seed 42
    # then open http://localhost:8300
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from outdoor_nav.placement import generate_grassland_layout
from outdoor_nav.scenario_cfg import GrasslandScenarioCfg

parser = argparse.ArgumentParser(description="Live web map for the grassland scene.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pose_log", type=str, default="/tmp/outdoor_nav_pose.jsonl")
parser.add_argument("--port", type=int, default=8300)
parser.add_argument("--trail", type=int, default=2000, help="Max trail points kept.")
args = parser.parse_args()

scenario = GrasslandScenarioCfg(seed=args.seed)
layout = generate_grassland_layout(scenario)

STATE = {"pose": None, "trail": [], "meta": None}
_lock = threading.Lock()


def follow_pose_log():
    """Tail the JSONL pose stream (survives file truncation/recreation)."""
    pos = 0
    while True:
        try:
            size = os.path.getsize(args.pose_log)
            if size < pos:  # truncated -> restart
                pos = 0
                with _lock:
                    STATE["trail"].clear()
            with open(args.pose_log) as f:
                f.seek(pos)
                while True:
                    line = f.readline()
                    if not line or not line.endswith("\n"):
                        break  # EOF or partial line — retry next poll
                    pos = f.tell()
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    with _lock:
                        if rec.get("type") == "meta":
                            STATE["meta"] = rec
                        else:
                            STATE["pose"] = rec
                            STATE["trail"].append([rec["x"], rec["y"]])
                            if len(STATE["trail"]) > args.trail:
                                del STATE["trail"][: len(STATE["trail"]) - args.trail]
        except FileNotFoundError:
            pass
        except Exception as e:  # keep the follower alive; surface the problem
            print(f"[MAP] pose follower error: {e!r}")
        threading.Event().wait(0.1)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>outdoor_nav live map</title>
<style>body{margin:0;background:#161616;color:#ddd;font-family:monospace}
#info{padding:6px 12px}</style></head><body>
<div id="info">loading...</div><canvas id="c" width="900" height="900"></canvas>
<script>
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
let L=null;
const S=cv.width/__AREA__;  // px per meter (area+border)
function w2c(x,y){return [cv.width/2+x*S, cv.height/2-y*S];}
async function loadLayout(){L=await (await fetch('/layout')).json();}
function drawLayout(){
  ctx.fillStyle='#2c4a22';ctx.fillRect(0,0,cv.width,cv.height);
  // path
  if(L.path.length){ctx.strokeStyle='#a08050';ctx.lineWidth=L.path_width*S;ctx.lineCap='round';ctx.beginPath();
    L.path.forEach((p,i)=>{const[cx,cy]=w2c(p[0],p[1]);i?ctx.lineTo(cx,cy):ctx.moveTo(cx,cy);});ctx.stroke();}
  // grass (dots)
  ctx.fillStyle='#3f7a2f';L.grass.forEach(g=>{const[cx,cy]=w2c(g[0],g[1]);ctx.fillRect(cx-1,cy-1,2,2);});
  // rocks
  ctx.fillStyle='#909090';L.rocks.forEach(r=>{const[cx,cy]=w2c(r[0],r[1]);ctx.beginPath();ctx.arc(cx,cy,Math.max(r[2]*S,2),0,7);ctx.fill();});
  // trees (canopy circle + trunk dot)
  L.trees.forEach(t=>{const[cx,cy]=w2c(t[0],t[1]);
    ctx.fillStyle='rgba(30,110,40,0.85)';ctx.beginPath();ctx.arc(cx,cy,Math.max(t[3]*S,3),0,7);ctx.fill();
    ctx.fillStyle='#6b4a2a';ctx.beginPath();ctx.arc(cx,cy,Math.max(t[2]*S,1.5),0,7);ctx.fill();});
  // houses (rotated rects)
  ctx.fillStyle='#b03030';
  L.houses.forEach(h=>{const[cx,cy]=w2c(h[0],h[1]);ctx.save();ctx.translate(cx,cy);ctx.rotate(-h[2]);
    ctx.fillRect(-h[3]*S/2,-h[4]*S/2,h[3]*S,h[4]*S);ctx.restore();});
}
async function tick(){
  const st=await (await fetch('/state')).json();
  if(!L){await loadLayout();}
  drawLayout();
  // trail
  if(st.trail.length>1){ctx.strokeStyle='#30c8ff';ctx.lineWidth=2;ctx.beginPath();
    st.trail.forEach((p,i)=>{const[cx,cy]=w2c(p[0],p[1]);i?ctx.lineTo(cx,cy):ctx.moveTo(cx,cy);});ctx.stroke();}
  // robot
  if(st.pose){const p=st.pose,[cx,cy]=w2c(p.x,p.y);
    ctx.save();ctx.translate(cx,cy);ctx.rotate(-p.yaw);
    ctx.fillStyle='#ffd020';ctx.beginPath();ctx.moveTo(10,0);ctx.lineTo(-6,6);ctx.lineTo(-6,-6);ctx.closePath();ctx.fill();ctx.restore();
    document.getElementById('info').textContent=
      `seed __SEED__ | t=${p.t.toFixed(1)}s  pos=(${p.x.toFixed(2)}, ${p.y.toFixed(2)})  yaw=${(p.yaw*57.3).toFixed(0)}°  vx=${p.vx}  cmd=${JSON.stringify(p.cmd)}`;
  } else {document.getElementById('info').textContent='seed __SEED__ | 포즈 스트림 대기 중... (teleop.py를 실행하세요)';}
}
setInterval(tick,200);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence request logging
        pass

    def _json(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/state":
            with _lock:
                self._json({"pose": STATE["pose"], "trail": STATE["trail"][-1500:]})
        elif self.path == "/layout":
            self._json(
                {
                    "path": layout["path"],
                    "path_width": scenario.path_width,
                    "trees": [[t["x"], t["y"], t["trunk_radius"], t["canopy_radius"]] for t in layout["trees"]],
                    "rocks": [[r["x"], r["y"], r["radius"]] for r in layout["rocks"]],
                    "grass": [[g["x"], g["y"]] for g in layout["grass"]],
                    "houses": [[h["x"], h["y"], h["yaw"], h["width"], h["depth"]] for h in layout["houses"]],
                }
            )
        else:
            page = PAGE.replace("__AREA__", str(scenario.area_size[0] + 2 * scenario.border_width)).replace(
                "__SEED__", str(scenario.seed)
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page.encode())


def main():
    threading.Thread(target=follow_pose_log, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[MAP] http://localhost:{args.port}  (seed {scenario.seed}, checksum {layout['checksum']})")
    server.serve_forever()


if __name__ == "__main__":
    main()
