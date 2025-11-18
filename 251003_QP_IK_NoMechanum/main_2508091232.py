#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – Hard Joint-Limit + Collision-Avoid QP-IK  실시간 시뮬
· Unity ↔ Python UDP 60 Hz
· matplotlib 3-D GUI
· 상태기계 + 히스테리시스 + 주기적 IK-probe 재진입
"""
import json, socket, threading, queue, time, argparse
from enum import Enum
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507112333_fixed import IterativeQPIK, IKError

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
DT = 0.005
MAX_VEL = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP = "127.0.0.1"

# ── 로봇 & IK --------------------------------------------
URDF      = xacro_to_urdf("haptic7dof_250809.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits = {0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL,
                          custom_limits=user_limits)

# ── 공유 변수 ---------------------------------------------
lock = threading.Lock()
tgt_p = np.array([0.30, 0.00, 0.25]); tgt_R = np.eye(3)
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)
unreach_cnt = 0
obstacles = []

# Unity(Y-up LH) → Python(Z-up RH)
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# ── (선택) 내부 궤적 ---------------------------------------
def make_traj(mode):
    if mode in (None, "plane"):
        R,F,C = 0.1, 0.5, np.array([0,0,0.2])
        return lambda t: (C + R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0],
                          R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0],
                          np.eye(3))
    if mode == "tilt":
        R,F,C = 0.1, 0.4, np.array([0.2,0,0.25])
        n = np.array([0,1,1],float); n /= np.linalg.norm(n)
        vz = np.array([0,0,1]); v = np.cross(vz,n)
        cs, vs = vz@n, np.linalg.norm(v)+1e-9
        K = np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        Rpl = np.eye(3) + K + K@K*((1-cs)/vs**2)
        return lambda t: (C + Rpl@(R*np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0]),
                          Rpl@(R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0]),
                          Rpl)
    if mode == "oval":
        A,B,F,C = 0.15, 0.05, 0.3, np.array([0,0,0.25])
        return lambda t: (C + np.r_[A*np.cos(2*np.pi*F*t), B*np.sin(2*np.pi*F*t), 0],
                          np.r_[-A*2*np.pi*F*np.sin(2*np.pi*F*t), B*2*np.pi*F*np.cos(2*np.pi*F*t), 0],
                          np.eye(3))
    if mode == "line":
        L,Tp,C = 0.2, 4.0, np.array([0,0,0.2])
        def f(t):
            s = (t%Tp)/Tp
            if s < 0.5: pos,vel = -L/2 + L*2*s,  L*2/Tp
            else:       pos,vel =  L/2 - L*2*(s-0.5), -L*2/Tp
            return C+np.r_[pos,0,0], np.r_[vel,0,0], np.eye(3)
        return f
    raise ValueError(mode)
traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ── UDP ---------------------------------------------------
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT)); _rx.settimeout(0.001)
_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); TX_EP = (UNITY_IP, TX_PORT)
pkt_q = queue.Queue(maxsize=1)

def rx():
    while not stop.is_set():
        try:
            d,_ = _rx.recvfrom(4096)
            if pkt_q.full(): pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout:
            pass

# ── 제어(상태기계) ----------------------------------------
stop = threading.Event()
UNREACH_THRES = 100
qlim_margin = np.full(pin_robot.nv, 0.05); qlim_margin[0] = 0.001

# 히스테리시스 및 재진입
R_ENTER = 0.020     # (m)   작업 진입 안정 거리 (참고: 너무 작으면 채터링)
R_EXIT  = 0.060     # (m)   작업 이탈 거리  → R_EXIT > R_ENTER
STBY_DWELL   = 0.5  # (s)   Standby 최소 대기
PROBE_PERIOD = 0.20 # (s)   Standby에서 IK-probe 간격
REQ_STABLE   = 12   # (ticks) APPROACH 안정 판정
STBY_SPEED   = 0.8 * MAX_VEL

# Standby 포즈
q_mid = 0.5*(pin_robot.q_min + pin_robot.q_max)
q_standby = q_mid.copy()
q_standby[0] = 0.06

class Mode(Enum):
    TRACK    = 1
    STANDBY  = 2
    APPROACH = 3

mode = Mode.TRACK
last_mode_change = time.perf_counter()
last_probe = 0.0
approach_stable = 0

def step_to_posture(q, q_goal, speed=STBY_SPEED):
    dq_des = (q_goal - q) / DT
    dq_lim = np.clip(dq_des, -speed, speed)
    q_next = q + dq_lim * DT
    return np.clip(q_next, pin_robot.q_min, pin_robot.q_max)

def ik_probe(q_seed, p_des, R_des, obstacles_copy):
    """해 가능성만 빠르게 확인 (성공/실패, trial q)"""
    q_try = q_seed.copy()
    try:
        q_try = ik_solver.step(q_try, p_des, R_des,
                               v_cart=np.zeros(3), obstacles=obstacles_copy)
        T_try = pin_robot.fk(q_try).homogeneous
        err = np.linalg.norm(p_des - T_try[:3,3])
        return True, err, q_try
    except IKError:
        return False, np.inf, q_seed

def ctrl():
    global q_cmd, unreach_cnt, obstacles, mode, last_mode_change, last_probe, approach_stable
    t0 = time.perf_counter(); tick = 0
    while not stop.is_set():
        tic = time.perf_counter()

        # 수신
        try:
            raw = pkt_q.get_nowait()
        except queue.Empty:
            raw = None
        if raw:
            msg = json.loads(raw.decode())
            if traj_fn is None and "target" in msg:
                with lock:
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
                unreach_cnt = 0
            if "boxes" in msg:
                new = []
                for b in msg["boxes"]:
                    new.append({
                        "pos" : u2r_pos(b["pos"]),
                        "R"   : quat2mat(u2r_quat(b["quat"])),
                        "half": np.array([b["size"]["x"], b["size"]["z"], b["size"]["y"]]) * 0.5
                    })
                with lock:
                    obstacles.clear(); obstacles.extend(new)

        # 내부 궤적
        if traj_fn:
            p, v, Rd = traj_fn(time.perf_counter() - t0)
            with lock:
                tgt_p[:] = p; tgt_R[:] = Rd
        else:
            v = np.zeros(3)

        # 오차/한계
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pos_err = np.linalg.norm(tgt_p - T_ee[:3,3])
        at_lim  = ((q_cmd <= pin_robot.q_min+qlim_margin) |
                   (q_cmd >= pin_robot.q_max-qlim_margin)).any()
        unreach_cnt = unreach_cnt + 1 if (pos_err > 0.01 and at_lim) else 0

        now = time.perf_counter()
        with lock:
            obs_copy = list(obstacles)

        # ----------------- 상태기계 -----------------
        if mode == Mode.TRACK:
            if (pos_err > R_EXIT) or (unreach_cnt >= UNREACH_THRES):
                if PRINT_ERR:
                    print(f"→ STANDBY (pos_err={pos_err:.3f}, at_lim={at_lim}, cnt={unreach_cnt})")
                mode = Mode.STANDBY
                last_mode_change = now
                approach_stable = 0
            else:
                try:
                    q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R, v_cart=v, obstacles=obs_copy)
                except IKError:
                    if PRINT_ERR:
                        print("IKError in TRACK → STANDBY")
                    mode = Mode.STANDBY
                    last_mode_change = now
                    approach_stable = 0

        elif mode == Mode.STANDBY:
            # 대기자세 유지/복귀
            q_cmd = step_to_posture(q_cmd, q_standby, speed=STBY_SPEED)
            dwell_ok = (now - last_mode_change) >= STBY_DWELL

            # 🔁 주기적 probe: 거리 조건 없이 '해 가능성'만 판정
            if dwell_ok and (now - last_probe >= PROBE_PERIOD):
                last_probe = now
                ok, err_try, q_try = ik_probe(q_cmd, tgt_p, tgt_R, obs_copy)
                if PRINT_ERR:
                    print(f"[probe] ok={ok} err_try={err_try*1000:.1f} mm")
                if ok:
                    mode = Mode.APPROACH
                    last_mode_change = now
                    approach_stable = 0

        elif mode == Mode.APPROACH:
            try:
                q_cmd = ik_solver.step(q_cmd, tgt_p, tgt_R, v_cart=0.5*v, obstacles=obs_copy)
                T_ee = pin_robot.fk(q_cmd).homogeneous
                pos_err = np.linalg.norm(tgt_p - T_ee[:3,3])
                if pos_err <= R_ENTER and not at_lim:
                    approach_stable += 1
                else:
                    approach_stable = 0

                if approach_stable >= REQ_STABLE:
                    if PRINT_ERR:
                        print("→ TRACK (approach stabilized)")
                    mode = Mode.TRACK
                    last_mode_change = now
            except IKError:
                if PRINT_ERR:
                    print("IKError in APPROACH → STANDBY")
                mode = Mode.STANDBY
                last_mode_change = now
                approach_stable = 0

        # Unity 송신
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pkt = np.concatenate([q_cmd, T_ee[:3,3], mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        # 디버그
        if PRINT_ERR and tick % 40 == 0:
            eo = np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T @ tgt_R)))
            print(f"[{mode.name}] {pos_err*1000:5.1f} mm | {eo:5.2f}° | cnt {unreach_cnt}")

        tick += 1
        time.sleep(max(0, DT - (time.perf_counter()-tic)))

# 스레드 시작
threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ── GUI ----------------------------------------------------
if GUI:
    fig = plt.figure(figsize=(8,6))
    ax  = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect([1,1,1])
    ax.set(xlim=(-.5,.5), ylim=(-.5,.5), zlim=(0,.6))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ln, = ax.plot([],[],[],'b-o'); tgt = ax.scatter([],[],[],s=60,c='r',marker='^')
    giz = []; obs_poly = []

    def _vec(p, v, c):
        return ax.plot([p[0], p[0]+v[0]*0.05],
                       [p[1], p[1]+v[1]*0.05],
                       [p[2], p[2]+v[2]*0.05], color=c, lw=2)[0]

    def draw(_):
        with lock:
            q  = q_cmd.copy(); tp = tgt_p.copy(); tR = tgt_R.copy()
            obs = list(obstacles)
        # Pinocchio Jacobian/Frame 업데이트 순서 유의
        pin.forwardKinematics(pin_robot.model, pin_robot.data, q)
        pin.updateFramePlacements(pin_robot.model, pin_robot.data)
        pts = [pin_robot.data.oMi[i].translation for i in range(1, pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts = np.asarray(pts)
        ln.set_data_3d(pts[:,0], pts[:,1], pts[:,2])
        tgt._offsets3d = ([tp[0]],[tp[1]],[tp[2]])

        # gizmo & obstacles
        for h in giz: h.remove(); giz.clear()
        for p in obs_poly: p.remove(); obs_poly.clear()
        for o in obs:
            h = o["half"]; R = o["R"]; c = o["pos"]
            corners = np.array([[ h[0], h[1], h[2]],
                                [ h[0], h[1],-h[2]],
                                [ h[0],-h[1], h[2]],
                                [ h[0],-h[1],-h[2]],
                                [-h[0], h[1], h[2]],
                                [-h[0], h[1],-h[2]],
                                [-h[0],-h[1], h[2]],
                                [-h[0],-h[1],-h[2]]])
            world = (R @ corners.T).T + c
            faces = [[0,1,3,2],[4,5,7,6],[0,1,5,4],
                     [2,3,7,6],[0,2,6,4],[1,3,7,5]]
            poly  = Poly3DCollection([[world[i] for i in f] for f in faces],
                                     facecolors=(0,1,1,0.3), edgecolors=(0,0,0,0.2))
            ax.add_collection3d(poly); obs_poly.append(poly)

        if SHOW_GIZMO:
            R_ee = pin_robot.fk(q).homogeneous[:3,:3]; pe = pts[-1]
            for i,c in zip(range(3),('r','b','g')):
                giz.append(_vec(pe, R_ee[:,i], c))
            giz.append(_vec(tp, tR[:,2], 'y'))

    anim = FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
else:
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
