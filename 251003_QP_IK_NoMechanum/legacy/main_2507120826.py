#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – Hard Joint‑Limit + Collision‑Avoid QP‑IK  (보강판)
· 랜덤 seed 재시도 + Orientation 180° flip + Null‑space centering
· Unity ↔ Python UDP 60 Hz
"""
import json, socket, threading, queue, time, argparse, random
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507120826 import IterativeQPIK, IKError   # ← 보강된 IK

# ── CLI ---------------------------------------------------
cli=argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
opt=cli.parse_args()

GUI        = not opt.nogui
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err

# ── 상수 --------------------------------------------------
DT=0.005; MAX_VEL=4.0
RX_PORT,TX_PORT=9000,9100
UNITY_IP="127.0.0.1"

# ── 로봇 & IK --------------------------------------------
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits={0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                          custom_limits=user_limits,
                          w_null=1e-3)             # ★ Null‑space 비용 가중치

# ── 공유 변수 ---------------------------------------------
lock=threading.Lock()
tgt_p=np.array([0.30,0.00,0.25]); tgt_R=np.eye(3)
q_cmd=0.5*(pin_robot.q_min+pin_robot.q_max)
unreach_cnt=0; obstacles=[]

# Unity(Y‑up LH) → Python(Z‑up RH) -------------------------
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# (선택) 내부 궤적 함수 ------------------------------------
#  ... (기존 traj_fn 구현 그대로) ...

traj_fn = None  # 내부 궤적 사용 안 함 예시

# ── UDP 스레드 --------------------------------------------
_rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
_rx.bind(("",RX_PORT)); _rx.settimeout(0.001)
_tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); TX_EP=(UNITY_IP,TX_PORT)
pkt_q=queue.Queue(maxsize=1)
def rx():
    while not stop.is_set():
        try:
            d,_=_rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout: pass

# ── 제어 스레드 -------------------------------------------
stop=threading.Event()
UNREACH_THRES=120          # 0.6 s ≃ 120 loop
RETRY_SEEDS   = 8          # 최대 재시도 수
FLIP_AT       = 40         # cnt==40이면 orientation flip 시도
qlim_margin=np.full(pin_robot.nv,0.05); qlim_margin[0]=0.001

def random_seed():
    """관절 중앙 부근 난수 시드"""
    span = pin_robot.q_max - pin_robot.q_min
    return np.random.uniform(pin_robot.q_min+0.2*span,
                             pin_robot.q_max-0.2*span)

def ctrl():
    global q_cmd, unreach_cnt, obstacles, tgt_R
    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        tic=time.perf_counter()

        # ── 최신 패킷 수신 --------------------------------
        try: raw=pkt_q.get_nowait()
        except queue.Empty: raw=None
        if raw:
            msg=json.loads(raw.decode())
            if "target" in msg and traj_fn is None:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt=0
            if "boxes" in msg:
                new=[]
                for b in msg["boxes"]:
                    new.append({"pos": u2r_pos(b["pos"]),
                                "R"  : quat2mat(u2r_quat(b["quat"])),
                                "half": np.array([b["size"]["x"],
                                                  b["size"]["z"],
                                                  b["size"]["y"]])*0.5})
                with lock:
                    obstacles[:] = new

        # 내부 궤적 실행 -----------------------------------
        if traj_fn:
            p,v,Rd=traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else:
            v=np.zeros(3)

        # ── IK 정상 반복 -----------------------------------
        success=False
        obs_copy=list(obstacles)  # thread‑safe 스냅샷
        try:
            q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R,
                                   v_cart=v, obstacles=obs_copy)
            success=True; unreach_cnt=0
        except IKError:
            unreach_cnt+=1

        # ── 실패 누적 시 보강 동작 --------------------------
        if not success:
            # ① orientation flip : 한 번만 시도
            if unreach_cnt==FLIP_AT:
                R_flip = tgt_R @ np.diag([-1,-1,1])  # Z축 유지·XY반전
                try:
                    q_try = ik_solver.step(q_cmd, tgt_p, R_flip,
                                           obstacles=obs_copy)
                    tgt_R[:] = R_flip        # 목표 자체를 뒤집어 채택
                    q_cmd[:] = q_try
                    success=True; unreach_cnt=0
                except IKError:
                    pass

            # ② 랜덤 seed 재시도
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
                if not success:        # 마지막 수단 : 관절 그대로 두기
                    unreach_cnt=0      # 재시도 주기를 재가동

        # ── Unity로 송신 -----------------------------------
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pkt=np.concatenate([q_cmd,T_ee[:3,3],mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        # 디버그 출력
        if PRINT_ERR and tick%40==0:
            pos_err=np.linalg.norm(tgt_p-T_ee[:3,3])
            eo=np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@tgt_R)))
            print(f"[err] p {pos_err*1e3:5.1f} mm | o {eo:4.1f}° | cnt {unreach_cnt}")
        tick+=1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ── (GUI 파트는 종전과 동일, 생략 가능) --------------------
if GUI:
    # ... 기존 3‑D 애니메이션 코드 그대로 ...
    pass
else:
    try:  # CLI 모드 keep‑alive
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
