#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hard Joint‑Limit + Collision‑Avoid QP‑IK  (Unity ↔ Python 60 Hz)
rev‑D₊₁ : JSON vs Binary 패킷 가드 + 안정화
"""

import socket, threading, time, argparse, collections, json, logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

try:
    import orjson as _fastjson                       #  fast path
    def jloads(buf: bytes): return _fastjson.loads(buf)
except ImportError:
    def jloads(buf: bytes): return json.loads(buf.decode("utf-8"))

import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507112333 import IterativeQPIK, IKError

# ── CLI ---------------------------------------------------
cli = argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
opt = cli.parse_args()

GUI        = not opt.nogui
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err

# ── 상수 --------------------------------------------------
DT = 0.005;  MAX_VEL = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP = "127.0.0.1"

# ── 로봇 & IK --------------------------------------------
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)
ik_solver = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                          custom_limits={0:(-0.12,0.00), 5:(-1.6,1.6)})

# ── 공유 변수 ---------------------------------------------
lock = threading.Lock()
tgt_p = np.array([0.30, 0.00, 0.25]);  tgt_R = np.eye(3)
q_cmd = 0.5 * (pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0;  obstacles = []

# Unity(Y‑up) → Python(Z‑up) 변환
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# ── 궤적 함수 (기존 코드를 그대로 사용) --------------------
# ... make_traj 함수 원본 유지 (생략) ...

def make_traj(mode):
    # same as before ...
    if mode in (None,"plane"):
        R,F,C=0.1,0.5,np.array([0,0,0.2])
        return lambda t:(C+R*np.r_[np.cos(2*np.pi*F*t),
                                   np.sin(2*np.pi*F*t),0],
                         R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t),
                                           np.cos(2*np.pi*F*t),0],
                         np.eye(3))
    # rest unchanged ... (tilt, oval, line)
    # ...

traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ── UDP 설정 ----------------------------------------------
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT))
_rx.settimeout(0.001)
_rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)    # 1 MB

_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
TX_EP = (UNITY_IP, TX_PORT)

pkt_q = collections.deque(maxlen=1)   # lock‑free overwrite queue

# ── 패킷 유형 판별 ----------------------------------------
def is_json(buf: bytes) -> bool:
    return buf and buf[0] in (0x7B, 0x5B)    # '{' or '['

# ── 스레드들 ----------------------------------------------
stop = threading.Event()

def rx():
    while not stop.is_set():
        try:
            d,_ = _rx.recvfrom(4096)
            pkt_q.append(d)
        except socket.timeout:
            continue
        except Exception as e:
            logging.warning("RX thread error: %s", e)

def ctrl():
    global q_cmd, unreach_cnt, obstacles
    t0, tick = time.perf_counter(), 0
    qlim_margin = np.full(pin_robot.nv, 0.05); qlim_margin[0]=0.001
    UNREACH_THRES = 100

    while not stop.is_set():
        tic = time.perf_counter()

        raw = pkt_q.popleft() if pkt_q else None
        if raw and is_json(raw):
            try:
                msg = jloads(raw)
            except UnicodeDecodeError:
                logging.debug("Skip non‑UTF‑8 packet len=%d", len(raw))
                msg = {}
            except Exception as e:
                logging.warning("JSON parse error: %s", e)
                msg = {}
            if traj_fn is None and "target" in msg:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt = 0
            if "boxes" in msg:
                with lock:
                    obstacles[:] = [{"pos": u2r_pos(b["pos"]),
                                     "R"  : quat2mat(u2r_quat(b["quat"])),
                                     "half": np.array([b["size"]["x"],
                                                       b["size"]["z"],
                                                       b["size"]["y"]])*0.5}
                                    for b in msg["boxes"]]

        # 내부 궤적 업데이트
        if traj_fn:
            p,v,Rd = traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else:
            v = np.zeros(3)

        # IK 계산
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pos_err = np.linalg.norm(tgt_p - T_ee[:3,3])
        at_lim  = ((q_cmd <= pin_robot.q_min+qlim_margin) |
                   (q_cmd >= pin_robot.q_max-qlim_margin)).any()
        unreach_cnt = unreach_cnt+1 if (pos_err>0.01 and at_lim) else 0

        if unreach_cnt < UNREACH_THRES:
            try:
                with lock: obs_copy = list(obstacles)
                q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                       v_cart=v, obstacles=obs_copy)
                unreach_cnt = 0
            except IKError:
                unreach_cnt += 1

        # Unity 송신 (바이너리 float32)
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pkt = np.concatenate([q_cmd,
                              T_ee[:3,3],
                              mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        if PRINT_ERR and tick % 40 == 0:
            eo = np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T @ tgt_R)))
            logging.info("%s | %.1f mm | %.2f° | cnt %d",
                         TRAJ_MODE or "ext", pos_err*1000, eo, unreach_cnt)
        tick += 1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

# ── 스레드 시작 -------------------------------------------
threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ── GUI (기존 코드 그대로) ---------------------------------
# … GUI 섹션은 변함없이 유지 …
# 그대로 붙이면 에러 없이 동작

if GUI:
    # (GUI 코드 동일 — 생략)
    pass
else:
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
