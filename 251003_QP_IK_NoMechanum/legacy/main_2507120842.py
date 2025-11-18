#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – Hard Joint‑Limit + Collision‑Avoid QP‑IK
· 랜덤 seed 재시도 + Orientation 180° flip + Null‑space centering
· Unity ↔ Python UDP 60 Hz
(백엔드 자동 선택 + GUI/CLI 모두 안전)
"""
import os, sys, json, socket, threading, queue, time, argparse, random
import numpy as np, pinocchio as pin
import matplotlib

# ── 0. 백엔드 자동 선택 ------------------------------------
def select_backend():
    """
    Windows/macOS: inter­active 백엔드 우선
    Linux: DISPLAY 없으면 Agg, 있으면 기본
    """
    if sys.platform.startswith("win") or sys.platform == "darwin":
        for cand in ("QtAgg", "TkAgg", "MacOSX"):
            try:
                matplotlib.use(cand, force=True)  # 먼저 지정
                import matplotlib.pyplot as _plt  # noqa: F401
                return cand
            except Exception:
                continue
        matplotlib.use("Agg", force=True)
        return "Agg"
    else:  # Linux
        if os.environ.get("DISPLAY", "") == "":
            matplotlib.use("Agg", force=True)
            return "Agg"
        return matplotlib.get_backend()

BACKEND = select_backend()

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ── 1. CLI 인자 -------------------------------------------
cli = argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
opt = cli.parse_args()

backend_interactive = not BACKEND.lower().endswith("agg")
GUI        = (not opt.nogui) and backend_interactive
GUI = True
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err

# ── 2. 상수 ------------------------------------------------
DT = 0.005;   MAX_VEL = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP = "127.0.0.1"

# ── 3. 로봇 & IK ------------------------------------------
from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507120826 import IterativeQPIK, IKError

URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits = {0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver   = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                            custom_limits=user_limits,
                            w_null=1e-3)

# ── 4. 상태 변수 ------------------------------------------
lock = threading.Lock()
tgt_p = np.array([0.30,0.00,0.25])
tgt_R = np.eye(3)
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0
obstacles   = []

T_Y2Z = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T_Y2Z.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T_Y2Z)

traj_fn = None  # 외부 목표만 사용

# ── 5. UDP 소켓 -------------------------------------------
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT));  _rx.settimeout(0.001)
_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM);  TX_EP = (UNITY_IP, TX_PORT)
pkt_q = queue.Queue(maxsize=1)

# ── 6. 스레드 / 이벤트 -------------------------------------
stop = threading.Event()
UNREACH_THRES, RETRY_SEEDS, FLIP_AT = 120, 8, 40

def random_seed():
    span = pin_robot.q_max - pin_robot.q_min
    return np.random.uniform(pin_robot.q_min + 0.2*span,
                             pin_robot.q_max - 0.2*span)

# 6‑1. 수신 스레드
def rx():
    while not stop.is_set():
        try:
            data, _ = _rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(data)
        except socket.timeout:
            continue

# 6‑2. 제어 스레드
def ctrl():
    global q_cmd, unreach_cnt, obstacles, tgt_R
    t0 = time.perf_counter(); tick = 0
    while not stop.is_set():
        tic = time.perf_counter()
        try: raw = pkt_q.get_nowait()
        except queue.Empty: raw = None
        if raw:
            msg = json.loads(raw.decode())
            if "target" in msg and traj_fn is None:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt = 0
            if "boxes" in msg:
                new=[]
                for b in msg["boxes"]:
                    new.append({"pos": u2r_pos(b["pos"]),
                                "R"  : quat2mat(u2r_quat(b["quat"])),
                                "half": np.array([b["size"]["x"],
                                                  b["size"]["z"],
                                                  b["size"]["y"]])*0.5})
                with lock: obstacles[:] = new

        if traj_fn:
            p,v,Rd = traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else: v = np.zeros(3)

        success=False
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R, v_cart=v,
                                   obstacles=list(obstacles))
            success=True; unreach_cnt=0
        except IKError:
            unreach_cnt+=1

        if not success:
            if unreach_cnt==FLIP_AT:
                R_flip = tgt_R @ np.diag([-1,-1,1])
                try:
                    q_cmd = ik_solver.step(q_cmd, tgt_p, R_flip,
                                           obstacles=list(obstacles))
                    tgt_R[:] = R_flip; success=True; unreach_cnt=0
                except IKError: pass
            if unreach_cnt>=UNREACH_THRES:
                for _ in range(RETRY_SEEDS):
                    try:
                        q_cmd = ik_solver.step(random_seed(), tgt_p, tgt_R,
                                               obstacles=list(obstacles))
                        success=True; unreach_cnt=0; break
                    except IKError: continue
                if not success: unreach_cnt = 0

        T_ee = pin_robot.fk(q_cmd).homogeneous
        payload = np.concatenate([q_cmd, T_ee[:3,3],
                                  mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(payload.tobytes(), TX_EP)

        if PRINT_ERR and tick%40==0:
            pos_err = np.linalg.norm(tgt_p-T_ee[:3,3])
            ori_err = np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@tgt_R)))
            print(f"[err] p {pos_err*1e3:5.1f} mm | o {ori_err:4.1f}° | cnt {unreach_cnt}")
        tick+=1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

# 스레드 실행
th_rx  = threading.Thread(target=rx);     th_rx.start()
th_ctrl= threading.Thread(target=ctrl);   th_ctrl.start()

# ── 7. GUI -------------------------------------------------
anim = None   # 전역 보존
try:
    if GUI:
        fig = plt.figure(figsize=(8,6))
        ax  = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([1,1,1])
        ax.set(xlim=(-.5,.5), ylim=(-.5,.5), zlim=(0,.6))
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ln, = ax.plot([],[],[],'b-o'); tgt=ax.scatter([],[],[],s=60,c='r',marker='^')
        giz, obs_poly = [], []

        def _vec(p,v,c):
            return ax.plot([p[0],p[0]+v[0]*0.05],
                           [p[1],p[1]+v[1]*0.05],
                           [p[2],p[2]+v[2]*0.05], color=c, lw=2)[0]
        def draw(_):
            global giz, obs_poly
            with lock:
                q=q_cmd.copy(); tp=tgt_p.copy(); tR=tgt_R.copy(); obs=list(obstacles)
            pin.framesForwardKinematics(pin_robot.model, pin_robot.data, q)
            pin.updateFramePlacements(pin_robot.model, pin_robot.data)
            pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
            pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts=np.asarray(pts)
            ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
            tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])
            for h in giz: h.remove(); giz=[]
            for p in obs_poly: p.remove(); obs_poly=[]
            for o in obs:
                h,R,c=o["half"],o["R"],o["pos"]
                corners=np.array([[ x,y,z ] for x in ( h[0],-h[0])
                                            for y in ( h[1],-h[1])
                                            for z in ( h[2],-h[2])])
                world=(R@corners.T).T+c
                faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],
                       [2,3,7,6],[0,2,6,4],[1,3,7,5]]
                poly=Poly3DCollection([[world[i] for i in f] for f in faces],
                                      facecolors=(0,1,1,0.3), edgecolors=(0,0,0,0.2))
                ax.add_collection3d(poly); obs_poly.append(poly)
            if SHOW_GIZMO:
                R_ee=pin_robot.fk(q).homogeneous[:3,:3]; pe=pts[-1]
                for i,c in zip(range(3),('r','b','g')):
                    giz.append(_vec(pe,R_ee[:,i],c))
                giz.append(_vec(tp,tR[:,2],'y'))

        anim = FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
        plt.show()
    else:
        while not stop.is_set():
            time.sleep(1)
finally:
    stop.set(); th_ctrl.join(); th_rx.join()
