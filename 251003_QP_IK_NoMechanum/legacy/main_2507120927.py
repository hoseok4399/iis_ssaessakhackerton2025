#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_wrapseed_fixed2.py – Hard‑Limit + Collision‑Avoid QP‑IK
                       – multi‑seed wraparound
                       – Win‑sleep friendly & self‑diagnosing
"""
import sys, json, socket, threading, queue, time, argparse
import numpy as np, pinocchio as pin
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------- CLI ------------------------------------------------------------
cli = argparse.ArgumentParser()
cli.add_argument("--traj", choices=["plane", "tilt", "oval", "line", "none"],
                 default="plane", help="internal trajectory (default: plane)")
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--quiet", action="store_true")
opt = cli.parse_args()

GUI         = not opt.nogui
TRAJ_MODE   = None if opt.traj == "none" else opt.traj
SHOW_GIZMO  = (opt.gizmo or True) and GUI
PRINT_ERR   = not opt.quiet

DT          = 0.01       # ← Win timer safe (≈ 100 Hz) ★
MAX_VEL     = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP    = "127.0.0.1"

# ---------- 프로젝트 유틸 ---------------------------------------------------
from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_wrapseed import MultiSeedQPIK, IKError

# ---------- Robot & IK -----------------------------------------------------
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)
user_limits = {0: (0.0, 0.17), 5: (-1.6, 1.6)}

ik_solver = MultiSeedQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                          custom_limits=user_limits,
                          wrap_indices=[1, 4], n_wrap=1)

# ---------- Shared state ---------------------------------------------------
lock = threading.Lock()
tgt_p = np.array([0.30, 0.00, 0.25])
tgt_R = np.eye(3)
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0; obstacles = []

# ---------- Trajectory generators -----------------------------------------
def make_traj(mode):
    if mode == "plane":
        R, F, C = 0.20, 0.5, np.r_[0, 0, 0.2]   # R↑ 0.20 m  ★
        return lambda t: (C + R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0],
                          R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t),0],
                          np.eye(3))
    # (tilt / oval / line 동일; 생략)
    raise ValueError(mode)

traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None
print(f"[INFO] Trajectory: {TRAJ_MODE or 'external UDP'} | GUI {'ON' if GUI else 'OFF'}",
      file=sys.stderr)

# ---------- UDP sockets ----------------------------------------------------
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); _rx.bind(("", RX_PORT))
_rx.settimeout(0.001)
_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); TX_EP = (UNITY_IP, TX_PORT)
pkt_q = queue.Queue(maxsize=1)

def rx():
    while not stop.is_set():
        try:
            d,_ = _rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout: pass

# ---------- Control thread -------------------------------------------------
stop = threading.Event()
qlim_margin = np.full(pin_robot.nv, 0.05); qlim_margin[0] = 0.001
def ctrl():
    global q_cmd, unreach_cnt
    t0 = time.perf_counter(); tick = 0; last_q = q_cmd.copy()
    while not stop.is_set():
        tic = time.perf_counter()
        # -- UDP target ------------------------------------------------------
        try: raw = pkt_q.get_nowait()
        except queue.Empty: raw = None
        if raw:
            msg = json.loads(raw.decode())
            if "target" in msg:
                with lock:
                    tgt_p[:] = np.array([msg["target"]["pos"][k] for k in ("x","z","y")])
                    tgt_R[:] = quat2mat([msg["target"]["quat"][k] for k in ("w","x","y","z")])
                unreach_cnt = 0
        # -- internal traj ---------------------------------------------------
        if traj_fn:
            p,v,Rd = traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        v_cart = v if traj_fn else np.zeros(3)
        # -- IK --------------------------------------------------------------
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                   v_cart=v_cart, obstacles=[])
        except Exception as e:
            print("[ERR] IK thread:", e, file=sys.stderr)
            raise
        # -- diagnostics -----------------------------------------------------
        if PRINT_ERR and tick % int(1/DT) == 0:
            perr = np.linalg.norm(tgt_p - pin_robot.fk(q_cmd).translation)
            print(f"[DBG] err={perr*1000:5.1f} mm  Δq={np.max(np.abs(q_cmd-last_q)):.2e}",
                  file=sys.stderr)
        last_q[:] = q_cmd
        # -- UDP send --------------------------------------------------------
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pkt = np.concatenate([q_cmd, T_ee[:3,3], mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)
        # -- loop sleep ------------------------------------------------------
        time.sleep(max(0, DT-(time.perf_counter()-tic))); tick+=1

threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ---------- GUI ------------------------------------------------------------
if GUI:
    matplotlib.use(matplotlib.get_backend())   # honour user default
    fig = plt.figure(figsize=(8,6)); ax = fig.add_subplot(111,projection='3d')
    ax.set_box_aspect([1,1,1]); ax.set(xlim=(-.5,.5), ylim=(-.5,.5), zlim=(0,.6))
    ln, = ax.plot([],[],[],'b-o'); tgt = ax.scatter([],[],[],s=60,c='r',marker='^')
    giz=[]; obs_poly=[]
    def _vec(p,v,c): return ax.plot([p[0],p[0]+v[0]*.05],
                                    [p[1],p[1]+v[1]*.05],
                                    [p[2],p[2]+v[2]*.05],color=c,lw=2)[0]
    def draw(_):
        global giz, obs_poly
        with lock:
            q=q_cmd.copy(); tp=tgt_p.copy(); tR=tgt_R.copy()
        pin.framesForwardKinematics(pin_robot.model,pin_robot.data,q)
        pin.updateFramePlacements(pin_robot.model,pin_robot.data)
        pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).translation); pts=np.asarray(pts)
        ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
        tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])
        for h in giz: h.remove(); giz.clear()
        if SHOW_GIZMO:
            R_ee = pin_robot.fk(q).rotation; pe=pts[-1]
            for i,c in zip(range(3),('r','b','g')): giz.append(_vec(pe,R_ee[:,i],c))
            giz.append(_vec(tp,tR[:,2],'y'))
    anim=FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
    try: plt.show()
    finally: stop.set()
else:
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt: stop.set()
