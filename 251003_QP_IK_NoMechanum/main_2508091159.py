#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – FSM(Active/Standby) + 히스테리시스 + Active Box
· Unity ↔ Python UDP 60 Hz
· matplotlib 3‑D GUI
· fsm_config.json (있으면) 실시간 hot‑reload로 Standby/Active 박스 조정

기존 파일들(URDF/IK/UDP 변환 등)은 그대로 사용.
"""

import json, socket, threading, queue, time, argparse, os, pathlib
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from enum import IntEnum

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507112333_fixed import IterativeQPIK, IKError   # 그대로 사용

# ───────────────────────────── CLI ─────────────────────────────
cli = argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
cli.add_argument("--cfg",   type=str, default="fsm_config.json",
                 help="Standby/Active 박스 설정 파일 경로(JSON)")
opt = cli.parse_args()

GUI        = not opt.nogui
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err
CFG_PATH   = opt.cfg

# ───────────────────────────── 상수 ─────────────────────────────
DT=0.005; MAX_VEL=4.0
RX_PORT,TX_PORT=9000,9100
UNITY_IP="127.0.0.1"

# ───────────────────────────── 로봇 & IK ─────────────────────────
URDF      = xacro_to_urdf("haptic7dof_250809.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits = {0:(0.0,0.17), 5:(-1.6,1.6)}  # 예시 (기존 값 유지)
ik_solver = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                          custom_limits=user_limits)

# ───────────────────────────── 공유 변수 ─────────────────────────
lock=threading.Lock()

# 외부 목표 (Unity 또는 내부 궤적)
tgt_p = np.array([0.30, 0.00, 0.25], float)
tgt_R = np.eye(3, dtype=float)

# 명령 관절값 초기화 (중간값)
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)

# 상태 관리
class Mode(IntEnum):
    STANDBY = 0
    ACTIVE  = 1

mode = Mode.STANDBY
last_switch = time.perf_counter()
last_rx = time.perf_counter()

# IK/한계 관련
unreach_cnt = 0
UNREACH_THRES = 100
qlim_margin = np.full(pin_robot.nv, 0.05, float); qlim_margin[0] = 0.001

# 장애물
obstacles=[]

# ───────────────────── 좌표 변환 (Unity↔Python) ───────────────────
# Unity(Y‑up LH) → Python(Z‑up RH)
T = np.array([[1,0,0],[0,0,1],[0,1,0]], float)
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]], float)
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# ───────────────────── Standby/Active 박스 설정 ──────────────────
# 기본값(사용자 요구 반영): XY = 1.5 m × 3.0 m, Z = 0.6 m 높이
# - 중심은 베이스 앞중앙 높이 0.3 m로 가정 (자유 변경 가능)
# - 히스테리시스: deactivate 박스는 activate 박스보다 margin만큼 큼
STANDBY_P = np.array([0.20, 0.00, 0.25], float)  # 기본 Standby 위치
STANDBY_R = np.eye(3, float)                     # 기본 Standby 자세

ACTIVE_BOX_CENTER = np.array([0.00, 0.00, 0.30], float)
ACTIVE_BOX_SIZE   = np.array([1.50, 3.00, 0.60], float)  # 전체 길이(전축)
HYST_MARGIN_M     = 0.05  # [m] 박스 반길이에 더해 이탈 기준을 넓힘
MIN_STATE_DWELL   = 0.60  # [s] 상태 변경 최소 체류시간
STALE_RX          = 0.50  # [s] UDP 수신 끊김 시 Standby

_cfg_mtime = None

def _load_fsm_config(path: str):
    """외부 JSON 설정 로드 (존재 시). 포맷:
    {
      "standby": {"pos":[x,y,z], "quat":[w,x,y,z]}  // 또는 "euler_deg":[r,p,y]
      "active_box": {"center":[x,y,z], "size":[Lx,Ly,Lz], "hyst_margin_m":0.05}
    }
    """
    p = pathlib.Path(path)
    if not p.exists():
        return False
    try:
        with p.open("r", encoding="utf-8") as f:
            cfg = json.load(f)

        if "standby" in cfg:
            sb = cfg["standby"]
            if "pos" in sb:
                globals()["STANDBY_P"][:] = np.array(sb["pos"], float)
            if "quat" in sb:
                q = np.array(sb["quat"], float)
                R = quat2mat(q)
                globals()["STANDBY_R"][:] = R
            elif "euler_deg" in sb:
                # 간단 구현: ZYX Euler(deg) → 회전행렬
                r,p,y = np.deg2rad(sb["euler_deg"])
                Rz = np.array([[np.cos(y),-np.sin(y),0],
                               [np.sin(y), np.cos(y),0],
                               [0,0,1]])
                Ry = np.array([[np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]])
                Rx = np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
                globals()["STANDBY_R"][:] = Rz @ Ry @ Rx

        if "active_box" in cfg:
            ab = cfg["active_box"]
            if "center" in ab:
                globals()["ACTIVE_BOX_CENTER"][:] = np.array(ab["center"], float)
            if "size" in ab:
                globals()["ACTIVE_BOX_SIZE"][:]   = np.array(ab["size"], float)
            if "hyst_margin_m" in ab:
                globals()["HYST_MARGIN_M"] = float(ab["hyst_margin_m"])
        return True
    except Exception as e:
        print(f"[CFG] load error: {e}")
        return False

def _maybe_reload_config(path: str):
    global _cfg_mtime
    p = pathlib.Path(path)
    if not p.exists(): return
    try:
        mt = p.stat().st_mtime
        if _cfg_mtime is None or mt > _cfg_mtime:
            if _load_fsm_config(path):
                _cfg_mtime = mt
                print("[CFG] reloaded:", path)
    except Exception as e:
        print(f"[CFG] stat error: {e}")

def _in_box(p: np.ndarray, center: np.ndarray, size: np.ndarray, margin: float=0.0) -> bool:
    """size=전체길이 → 반길이로 환산해 판정. margin은 반길이에 가산."""
    half = size * 0.5 + margin
    return np.all(np.abs(p - center) <= half + 1e-9)

# ───────────────────── (선택) 내부 궤적 생성기 ────────────────────
def make_traj(mode):
    if mode in (None,"plane"):
        R,F,C=0.1,0.5,np.array([0,0,0.2])
        return lambda t:(C+R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t),0],
                         R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t),0],
                         np.eye(3))
    if mode=="tilt":
        R,F,C=0.1,0.4,np.array([0.2,0,0.25])
        n=np.array([0,1,1],float); n/=np.linalg.norm(n)
        vz=np.array([0,0,1]); v=np.cross(vz,n)
        cs,vs=vz@n, np.linalg.norm(v)+1e-9
        K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        Rpl=np.eye(3)+K+K@K*((1-cs)/vs**2)
        return lambda t:(C+Rpl@(R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t),0]),
                         Rpl@(R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t),0]),
                         Rpl)
    if mode=="oval":
        A,B,F,C=0.15,0.05,0.3,np.array([0,0,0.25])
        return lambda t:(C+np.r_[A*np.cos(2*np.pi*F*t), B*np.sin(2*np.pi*F*t),0],
                         np.r_[-A*2*np.pi*F*np.sin(2*np.pi*F*t), B*2*np.pi*F*np.cos(2*np.pi*F*t),0],
                         np.eye(3))
    if mode=="line":
        L,Tp,C=0.2,4.0,np.array([0,0,0.2])
        def f(t):
            s=(t%Tp)/Tp
            if s<0.5: pos,vel=-L/2+L*2*s, L*2/Tp
            else:     pos,vel= L/2-L*2*(s-0.5), -L*2/Tp
            return C+np.r_[pos,0,0], np.r_[vel,0,0], np.eye(3)
        return f
    raise ValueError(mode)
traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ───────────────────────────── UDP 수신 ───────────────────────────
_rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
_rx.bind(("",RX_PORT)); _rx.settimeout(0.001)
_tx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); TX_EP=(UNITY_IP,TX_PORT)
pkt_q=queue.Queue(maxsize=1)

def rx():
    global last_rx
    while not stop.is_set():
        try:
            d,_=_rx.recvfrom(4096)
            last_rx = time.perf_counter()  # ★ 마지막 수신 시각
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout:
            pass

# ───────────────────────────── 제어 스레드 ────────────────────────
stop=threading.Event()

def ctrl():
    global q_cmd, unreach_cnt, obstacles, mode, last_switch
    # 최초 설정 로드
    _maybe_reload_config(CFG_PATH)

    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        tic=time.perf_counter()

        # 설정 핫리로드(1 Hz 수준)
        if tick % 200 == 0:
            _maybe_reload_config(CFG_PATH)

        # 패킷
        try: raw=pkt_q.get_nowait()
        except queue.Empty: raw=None
        if raw:
            msg=json.loads(raw.decode())
            if traj_fn is None and "target" in msg:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt=0
            if "boxes" in msg:
                new=[]
                for b in msg["boxes"]:
                    new.append({
                        "pos": u2r_pos(b["pos"]),
                        "R"  : quat2mat(u2r_quat(b["quat"])),
                        "half": np.array(
                            [b["size"]["x"], b["size"]["z"], b["size"]["y"]],
                            float
                        )*0.5
                    })
                with lock:
                    obstacles.clear(); obstacles.extend(new)

        # 내부 궤적
        if traj_fn:
            p,v,Rd=traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else:
            v=np.zeros(3)

        # 현재 EE pose
        T_ee=pin_robot.fk(q_cmd).homogeneous
        ee_p=T_ee[:3,3]

        # 상태 전환 판단 값
        now=time.perf_counter()
        rx_stale=(now - last_rx) > STALE_RX
        at_lim=((q_cmd<=pin_robot.q_min+qlim_margin)|
                (q_cmd>=pin_robot.q_max-qlim_margin)).any()

        # IK 실패 카운트(목표와의 위치 오차 >1cm && 한계에 붙었을 때만 증가)
        pos_err=np.linalg.norm(tgt_p-ee_p)
        unreach_cnt = unreach_cnt+1 if (pos_err>0.01 and at_lim) else 0

        # 히스테리시스 박스(내/외) 판정
        in_activate_box   = _in_box(ee_p, ACTIVE_BOX_CENTER, ACTIVE_BOX_SIZE, margin=0.0)
        in_deactivate_box = _in_box(ee_p, ACTIVE_BOX_CENTER, ACTIVE_BOX_SIZE, margin= HYST_MARGIN_M)

        # FSM: 상태 전환
        if mode == Mode.ACTIVE:
            should_deactivate = (not in_deactivate_box) or at_lim or (unreach_cnt>=UNREACH_THRES) or rx_stale
            if should_deactivate and (now - last_switch) > MIN_STATE_DWELL:
                mode = Mode.STANDBY
                last_switch = now
        else:  # STANDBY
            should_activate = in_activate_box and (not at_lim) and (not rx_stale)
            if should_activate and (now - last_switch) > MIN_STATE_DWELL:
                mode = Mode.ACTIVE
                last_switch = now

        # 모드별 목표 선택
        if mode == Mode.ACTIVE:
            p_des, R_des = tgt_p, tgt_R
            v_ref = v
        else:
            p_des, R_des = STANDBY_P, STANDBY_R
            v_ref = np.zeros(3)

        # IK
        try:
            with lock: obs_copy=list(obstacles)
            q_cmd = ik_solver.step(q_cmd, p_des, R_des,
                                   v_cart=v_ref, obstacles=obs_copy)
            if mode == Mode.ACTIVE:
                unreach_cnt=0
        except IKError:
            unreach_cnt += 1

        # Unity 송신
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pkt=np.concatenate([q_cmd, T_ee[:3,3], mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        # 로그
        if PRINT_ERR and tick%40==0:
            eo=np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@R_des)))
            print(f"[{mode.name}] pos {pos_err*1000:5.1f} mm | ori {eo:5.2f}° | "
                  f"cnt {unreach_cnt} | rx_stale {rx_stale}")

        tick+=1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

# 스레드 시작
threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ───────────────────────────── GUI ───────────────────────────────
def _draw_box(ax, center, size, color=(0,1,0,0.12)):
    half=size*0.5
    corners_local = np.array([[x, y, z]
                              for x in (-half[0], half[0])
                              for y in (-half[1], half[1])
                              for z in (-half[2], half[2])])
    world = corners_local + center
    faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],
           [2,3,7,6],[0,2,6,4],[1,3,7,5]]
    poly=Poly3DCollection([[world[i] for i in f] for f in faces],
                          facecolors=color, edgecolors=(0,0.3,0,0.3))
    ax.add_collection3d(poly)
    return poly

if GUI:
    fig=plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect([1,1,1])
    ax.set(xlim=(-.5,.5), ylim=(-.5,.5), zlim=(0,.6))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ln, = ax.plot([],[],[],'b-o'); tgt=ax.scatter([],[],[],s=60,c='r',marker='^')
    giz=[]; obs_poly=[]; active_poly=None

    def _vec(p, v, c):
        return ax.plot([p[0], p[0]+v[0]*0.05],
                       [p[1], p[1]+v[1]*0.05],
                       [p[2], p[2]+v[2]*0.05], color=c, lw=2)[0]

    def draw(_):
        nonlocal active_poly, giz, obs_poly
        with lock:
            q = q_cmd.copy(); tp = tgt_p.copy(); tR = tgt_R.copy()
            obs = list(obstacles)
        pin.framesForwardKinematics(pin_robot.model, pin_robot.data, q)
        pin.updateFramePlacements(pin_robot.model, pin_robot.data)
        pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts=np.asarray(pts)
        ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
        tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])

        for h in giz: h.remove(); giz.clear()
        for p in obs_poly: p.remove(); obs_poly.clear()
        if active_poly is not None: active_poly.remove(); active_poly=None

        # 장애물
        for o in obs:
            h=o["half"]; R=o["R"]; c=o["pos"]
            corners=np.array([[ h[0], h[1], h[2]],
                              [ h[0], h[1],-h[2]],
                              [ h[0],-h[1], h[2]],
                              [ h[0],-h[1],-h[2]],
                              [-h[0], h[1], h[2]],
                              [-h[0], h[1],-h[2]],
                              [-h[0],-h[1], h[2]],
                              [-h[0],-h[1],-h[2]]])
            world=(R@corners.T).T + c
            faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],
                   [2,3,7,6],[0,2,6,4],[1,3,7,5]]
            poly=Poly3DCollection([[world[i] for i in f] for f in faces],
                                  facecolors=(0,1,1,0.3), edgecolors=(0,0,0,0.2))
            ax.add_collection3d(poly); obs_poly.append(poly)

        # Active Box(내부 박스)와 Deactivate 박스(외부 박스) 시각화
        active_poly = _draw_box(ax, ACTIVE_BOX_CENTER, ACTIVE_BOX_SIZE, color=(0,1,0,0.08))
        _ = _draw_box(ax, ACTIVE_BOX_CENTER, ACTIVE_BOX_SIZE + 2*HYST_MARGIN_M, color=(0,0.6,0,0.04))

        if SHOW_GIZMO:
            R_ee=pin_robot.fk(q).homogeneous[:3,:3]; pe=pts[-1]
            for i,c in zip(range(3),('r','b','g')): giz.append(_vec(pe,R_ee[:,i],c))
            giz.append(_vec(tp,tR[:,2],'y'))

    anim=FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
    try: plt.show()
    finally: stop.set()
else:
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
