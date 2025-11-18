#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_wrapseed_fixed3.py – multi‑seed QP‑IK 데모 (안정화 버전)
"""
import sys, json, socket, threading, queue, time, argparse
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_wrapseed import MultiSeedQPIK, IKError

# ── CLI ──────────────────────────────────────────────────────────────
cli = argparse.ArgumentParser()
cli.add_argument("--traj", choices=["plane","tilt","oval","line","none"],
                 default="plane")
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--quiet", action="store_true")
opt = cli.parse_args()

GUI       = not opt.nogui
TRAJ_MODE = None if opt.traj=="none" else opt.traj
PRINT_ERR = not opt.quiet
DT, MAX_VEL = 0.01, 4.0                 # 100 Hz

# ── 로봇 & IK ────────────────────────────────────────────────────────
pin_robot = PinRobot(xacro_to_urdf("haptic.urdf.xacro"))
user_limits = {0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver = MultiSeedQPIK(
    pin_robot,
    dt=DT, max_vel=MAX_VEL,
    custom_limits=user_limits,
    wrap_indices=[1,4], n_wrap=1,
    ik_kwargs=dict(max_iter=80,        # ★ 반복 횟수 ↑
                   eps_o = 0.05)       # ★ Orient tol 완화
)

# ── 상태 변수 ────────────────────────────────────────────────────────
lock=threading.Lock()
tgt_p=np.array([0.30,0,0.25]); tgt_R=np.eye(3)
q_cmd=0.5*(pin_robot.q_min+pin_robot.q_max)

# ── 내부 궤적 ────────────────────────────────────────────────────────
def make_traj(mode):
    if mode=="plane":
        R,F,C=0.10,0.5,np.array([0,0,0.20])       # R=0.10 m 다시 ↓
        return lambda t:(C+R*np.r_[np.cos(2*np.pi*F*t), np.abs(np.sin(2*np.pi*F*t)),0],
                         R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t),
                                            np.cos(2*np.pi*F*t),0], np.eye(3))
    raise ValueError(mode)
traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None
print(f"[INFO] Trajectory: {TRAJ_MODE or 'UDP external'} | GUI {GUI}")

# ── UDP 통신 ─────────────────────────────────────────────────────────
_rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); _rx.bind(("",9000)); _rx.settimeout(0.001)
_tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); TX_EP=("127.0.0.1",9100)
pkt_q=queue.Queue(maxsize=1)
def rx():
    while not stop.is_set():
        try:
            d,_=_rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout: pass

# ── 제어 스레드 ─────────────────────────────────────────────────────
stop=threading.Event()
def ctrl():
    global q_cmd
    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        tic=time.perf_counter()
        try: raw=pkt_q.get_nowait()
        except queue.Empty: raw=None
        if raw:                                  # (UDP 타깃 생략)

            pass
        # 내부 궤적
        if traj_fn:
            p,v,Rd=traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                   v_cart=v if traj_fn else np.zeros(3),
                                   obstacles=[])
        except IKError as e:                     # ★ 스레드 살리고 경고만
            if PRINT_ERR: print("[WARN]", e)
        # Unity 송신
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pkt=np.concatenate([q_cmd,T_ee[:3,3],mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(),TX_EP)
        # 디버그
        if PRINT_ERR and tick%int(1/DT)==0:
            err=np.linalg.norm(tgt_p-T_ee[:3,3])
            print(f"[DBG] pos err {err*1000:5.1f} mm")
        time.sleep(max(0,DT-(time.perf_counter()-tic))); tick+=1
threading.Thread(target=rx,daemon=True).start()
threading.Thread(target=ctrl,daemon=True).start()

# ── GUI (이전과 동일 / 생략 가능) ───────────────────────────────────
if GUI:
    fig=plt.figure(figsize=(7,6)); ax=fig.add_subplot(111,projection='3d')
    ax.set_box_aspect([1,1,1]); ax.set(xlim=(-.4,.4),ylim=(-.4,.4),zlim=(0,.5))
    ln,=ax.plot([],[],[],'b-o'); tgt=ax.scatter([],[],[],s=60,c='r',marker='^')
    def draw(_):
        with lock:
            q=q_cmd.copy(); tp=tgt_p.copy()
        pin.framesForwardKinematics(pin_robot.model,pin_robot.data,q)
        pin.updateFramePlacements(pin_robot.model,pin_robot.data)
        pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).translation); pts=np.asarray(pts)
        ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
        tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])
    FuncAnimation(fig,draw,interval=33); plt.show(); stop.set()
else:
    try:  
        while True: 
            time.sleep(1)
    except KeyboardInterrupt: stop.set()
