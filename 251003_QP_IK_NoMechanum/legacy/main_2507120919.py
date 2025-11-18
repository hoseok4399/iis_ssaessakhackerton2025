#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_wrapseed_fixed.py – Hard‑Limit + Collision‑Avoid QP‑IK
                       – multi‑seed wraparound
                       – *self‑running by default*
"""

# ---------------------------------------------------------------------------#
# 1) Standard libs                                                            #
# ---------------------------------------------------------------------------#
import json, socket, threading, queue, time, argparse, sys
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------------------------------------------------------------------------#
# 2) Project helpers                                                          #
# ---------------------------------------------------------------------------#
from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_wrapseed import MultiSeedQPIK, IKError        # wrap‑seed IK

# ---------------------------------------------------------------------------#
# 3) Command‑line options                                                     #
# ---------------------------------------------------------------------------#
cli = argparse.ArgumentParser()
cli.add_argument("--traj", choices=["plane", "tilt", "oval", "line"],
                 help="Internal trajectory (default: plane)")
cli.add_argument("--nogui", action="store_true",
                 help="Disable matplotlib window")
cli.add_argument("--gizmo", action="store_true",
                 help="Show EE frame & target‑z in GUI")
cli.add_argument("--quiet", action="store_true",
                 help="Turn *off* periodic error print‑outs")
opt = cli.parse_args()

# 🔹MOD: choose default trajectory if none given
TRAJ_MODE = opt.traj or "plane"
GUI       = not opt.nogui
GUI = True
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = not opt.quiet            # inverted semantics – default ON

# ---------------------------------------------------------------------------#
# 4) Constants                                                                #
# ---------------------------------------------------------------------------#
DT        = 0.005
MAX_VEL   = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP  = "127.0.0.1"

# ---------------------------------------------------------------------------#
# 5) Robot + IK                                                               #
# ---------------------------------------------------------------------------#
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits = {0: (0.0, 0.17), 5: (-1.6, 1.6)}

ik_solver = MultiSeedQPIK(
    pin_robot,
    dt=DT, max_vel=MAX_VEL,
    custom_limits=user_limits,
    wrap_indices=[1, 4],   # continuous yaw, roll
    n_wrap=1
)

# ---------------------------------------------------------------------------#
# 6) Shared state                                                             #
# ---------------------------------------------------------------------------#
lock = threading.Lock()
tgt_p = np.array([0.30, 0.00, 0.25])
tgt_R = np.eye(3)
q_cmd  = 0.5 * (pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0
obstacles   = []

# ---------------------------------------------------------------------------#
# 7) Coordinate helpers                                                       #
# ---------------------------------------------------------------------------#
T = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"], q["x"], q["y"], q["z"]]) @ T)

# ---------------------------------------------------------------------------#
# 8) Internal trajectory generator                                            #
# ---------------------------------------------------------------------------#
def make_traj(mode):
    if mode == "plane":
        R, F = 0.10, 0.50
        C = np.array([0, 0, 0.20])
        return lambda t: (C + R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0],
                          R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0],
                          np.eye(3))
    if mode == "tilt":
        R, F = 0.10, 0.40
        C = np.array([0.2, 0, 0.25])
        n = np.array([0, 1, 1]); n /= np.linalg.norm(n)
        vz = np.array([0, 0, 1]); v = np.cross(vz, n)
        cs, vs = vz @ n, np.linalg.norm(v) + 1e-9
        K = np.array([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])
        Rpl = np.eye(3) + K + K@K*((1-cs)/vs**2)
        return lambda t: (C + Rpl@(R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0]),
                          Rpl@(R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0]),
                          Rpl)
    if mode == "oval":
        A, B, F = 0.15, 0.05, 0.30
        C = np.array([0, 0, 0.25])
        return lambda t: (C + np.r_[A*np.cos(2*np.pi*F*t), B*np.sin(2*np.pi*F*t), 0],
                          np.r_[-A*2*np.pi*F*np.sin(2*np.pi*F*t), B*2*np.pi*F*np.cos(2*np.pi*F*t), 0],
                          np.eye(3))
    if mode == "line":
        L, Tp = 0.2, 4.0
        C = np.array([0, 0, 0.20])
        def f(t):
            s = (t % Tp)/Tp
            pos = (-L/2 + L*2*s) if s < 0.5 else (L/2 - L*2*(s-0.5))
            vel =  (L*2/Tp)      if s < 0.5 else (-L*2/Tp)
            return (C + np.r_[pos,0,0], np.r_[vel,0,0], np.eye(3))
        return f
    raise ValueError(mode)

traj_fn = make_traj(TRAJ_MODE)

print(f"[INFO] Running internal trajectory: {TRAJ_MODE!r}"
      f" – GUI {'ON' if GUI else 'OFF'} – UDP RX port {RX_PORT}", file=sys.stderr)

# ---------------------------------------------------------------------------#
# 9) UDP receiver                                                             #
# ---------------------------------------------------------------------------#
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT)); _rx.settimeout(0.001)

_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
TX_EP = (UNITY_IP, TX_PORT)

pkt_q = queue.Queue(maxsize=1)

def rx():
    while not stop.is_set():
        try:
            data, _ = _rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(data)
        except socket.timeout:
            pass

# ---------------------------------------------------------------------------#
# 10) Control thread                                                         #
# ---------------------------------------------------------------------------#
stop = threading.Event()
qlim_margin = np.full(pin_robot.nv, 0.05)
qlim_margin[0] = 0.001

def ctrl():
    global q_cmd, unreach_cnt
    t0 = time.perf_counter(); tick = 0
    last_q = q_cmd.copy()
    while not stop.is_set():
        tic = time.perf_counter()

        # A) receive optional UDP packet
        try: raw = pkt_q.get_nowait()
        except queue.Empty: raw = None
        if raw:
            msg = json.loads(raw.decode())
            if "target" in msg:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt = 0
        # (boxes part unchanged – omitted for brevity)

        # B) internal trajectory
        p, v, Rd = traj_fn(time.perf_counter() - t0)
        with lock:
            tgt_p[:] = p
            tgt_R[:] = Rd

        # C) IK
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                   v_cart=v, obstacles=[])
        except IKError:
            unreach_cnt += 1

        # D) optional log
        if PRINT_ERR and tick % 40 == 0:
            perr = np.linalg.norm(tgt_p - pin_robot.fk(q_cmd).translation)
            print(f"[err] {perr*1e3:5.1f} mm | cnt {unreach_cnt}", file=sys.stderr)

        # E) watchdog every second
        if tick % int(1/DT) == 0:
            if np.max(np.abs(q_cmd - last_q)) < 1e-6:
                print("[WARN] IK loop alive but q_cmd unchanged for 1 s",
                      file=sys.stderr)
            last_q[:] = q_cmd

        # F) send UDP (unchanged) …
        tick += 1
        time.sleep(max(0, DT - (time.perf_counter() - tic)))

threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ---------------------------------------------------------------------------#
# 11) GUI section (identical to your file – omitted for brevity)             #
# ---------------------------------------------------------------------------#
