#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – Hard Joint‑Limit + Collision‑Avoid QP‑IK  (GUI/CLI 완전판)
· 랜덤 seed 재시도 + Orientation 180° flip + Null‑space centering
· Unity ↔ Python UDP 60 Hz
"""
import json, socket, threading, queue, time, argparse, random, sys, os
import numpy as np, pinocchio as pin
import matplotlib
# 백엔드 자동 선택: GUI 없으면 Agg
if os.environ.get("DISPLAY", "") == "":
    matplotlib.use("Agg")      # 헤드리스용
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507120826 import IterativeQPIK, IKError    # ← 실제 파일명 확인!

# ── CLI ---------------------------------------------------
cli = argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
opt = cli.parse_args()

GUI        = (not opt.nogui) and matplotlib.get_backend() != "Agg"
GUI = True
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err

# ── 파라미터 ----------------------------------------------
DT = 0.005;   MAX_VEL = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP = "127.0.0.1"

# ── 로봇 & IK ---------------------------------------------
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits = {0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver   = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                            custom_limits=user_limits,
                            w_null=1e-3)          # Null‑space 비용

# ── 공유 상태 ---------------------------------------------
lock = threading.Lock()
tgt_p = np.array([0.30,0.00,0.25])
tgt_R = np.eye(3)
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0
obstacles   = []

# Unity(Y‑up LH) → Python(Z‑up RH) -------------------------
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# (선택) 궤적 함수 -----------------------------------------
traj_fn = None       # 예시: 외부 목표만 사용

# ── UDP 소켓 ----------------------------------------------
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT));  _rx.settimeout(0.001)
_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM);  TX_EP = (UNITY_IP, TX_PORT)
pkt_q = queue.Queue(maxsize=1)

# ── 스레드/이벤트 -----------------------------------------
stop = threading.Event()
UNREACH_THRES = 120
RETRY_SEEDS   = 8
FLIP_AT       = 40
qlim_margin   = np.full(pin_robot.nv, 0.05);  qlim_margin[0] = 0.001

def random_seed():
    span = pin_robot.q_max - pin_robot.q_min
    return np.random.uniform(pin_robot.q_min + 0.2*span,
                             pin_robot.q_max - 0.2*span)

# ---------- 수신 스레드 -----------------------------------
def rx():
    while not stop.is_set():
        try:
            data, _ = _rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(data)
        except socket.timeout:
            continue

# ---------- 제어 스레드 -----------------------------------
def ctrl():
    global q_cmd, unreach_cnt, obstacles, tgt_R
    t0 = time.perf_counter()
    tick = 0
    while not stop.is_set():
        tic = time.perf_counter()

        # 최신 패킷
        try:
            raw = pkt_q.get_nowait()
        except queue.Empty:
            raw = None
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

        # 내부 궤적
        if traj_fn:
            p,v,Rd = traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else:
            v = np.zeros(3)

        # IK 실행
        success=False
        obs_copy = list(obstacles)
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                   v_cart=v, obstacles=obs_copy)
            success=True; unreach_cnt=0
        except IKError:
            unreach_cnt+=1

        # 실패 보강
        if not success:
            if unreach_cnt==FLIP_AT:
                R_flip = tgt_R @ np.diag([-1,-1,1])
                try:
                    q_try = ik_solver.step(q_cmd, tgt_p, R_flip,
                                           obstacles=obs_copy)
                    tgt_R[:] = R_flip
                    q_cmd[:] = q_try
                    success=True; unreach_cnt=0
                except IKError:
                    pass
            if unreach_cnt>=UNREACH_THRES:
                for _ in range(RETRY_SEEDS):
                    q_seed = random_seed()
                    try:
                        q_try = ik_solver.step(q_seed, tgt_p, tgt_R,
                                               obstacles=obs_copy)
                        q_cmd[:] = q_try
                        success=True; unreach_cnt=0
                        break
                    except IKError:
                        continue
                if not success: unreach_cnt = 0    # 다음 주기 재시도

        # Unity 송신
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pkt  = np.concatenate([q_cmd,
                               T_ee[:3,3],
                               mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        # 디버그
        if PRINT_ERR and tick%40==0:
            pos_err = np.linalg.norm(tgt_p-T_ee[:3,3])
            eo      = np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@tgt_R)))
            print(f"[err] p {pos_err*1e3:5.1f} mm | o {eo:4.1f}° | cnt {unreach_cnt}")
        tick += 1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

# ---------- 스레드 시작 -----------------------------------
th_rx  = threading.Thread(target=rx)
th_ctrl= threading.Thread(target=ctrl)
th_rx.start();   th_ctrl.start()

# ---------- GUI / CLI 루프 -------------------------------
try:
    if GUI:
        # --- Figure & Animation 복원 ----------------------
        fig = plt.figure(figsize=(8,6))
        ax  = fig.add_subplot(111, projection='3d')
        ax.set_box_aspect([1,1,1])
        ax.set(xlim=(-.5,.5), ylim=(-.5,.5), zlim=(0,.6))
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ln, = ax.plot([],[],[],'b-o'); tgt=ax.scatter([],[],[],s=60,c='r',marker='^')
        giz=[]; obs_poly=[]

        def _vec(p, v, c):
            return ax.plot([p[0], p[0]+v[0]*0.05],
                           [p[1], p[1]+v[1]*0.05],
                           [p[2], p[2]+v[2]*0.05], color=c, lw=2)[0]

        def draw(_):
            global giz, obs_poly
            with lock:
                q = q_cmd.copy(); tp = tgt_p.copy(); tR = tgt_R.copy(); obs = list(obstacles)
            pin.framesForwardKinematics(pin_robot.model, pin_robot.data, q)
            pin.updateFramePlacements(pin_robot.model, pin_robot.data)
            pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
            pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts=np.asarray(pts)
            ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
            tgt._offsets3d = ([tp[0]],[tp[1]],[tp[2]])
            for h in giz: h.remove()
            giz.clear()
            for p in obs_poly: p.remove()
            obs_poly.clear()
            for o in obs:
                h=o["half"]; R=o["R"]; c=o["pos"]
                corners=np.array([[ h[0], h[1], h[2]],[ h[0], h[1],-h[2]],
                                  [ h[0],-h[1], h[2]],[ h[0],-h[1],-h[2]],
                                  [-h[0], h[1], h[2]],[-h[0], h[1],-h[2]],
                                  [-h[0],-h[1], h[2]],[-h[0],-h[1],-h[2]]])
                world=(R@corners.T).T + c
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
        plt.show()                        # <‑‑ 창을 띄우고 블록
    else:
        while not stop.is_set():
            time.sleep(1)
finally:
    stop.set()
    th_ctrl.join(); th_rx.join()
