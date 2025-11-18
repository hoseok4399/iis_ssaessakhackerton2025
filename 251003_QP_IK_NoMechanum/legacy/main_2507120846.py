#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_wrapseed.py  – Hard‑Limit + Collision‑Avoid QP‑IK  (multi‑seed wraparound)
· Unity ↔ Python UDP 60 Hz
· matplotlib 3‑D GUI
──────────────────────────────────────────────────────────────────────────────
변경 사항
  • qp_ik_wrapseed.MultiSeedQPIK 사용 (wrap_indices = [1,4], n_wrap = 1)
  • ctrl() 스레드 내부 IK 호출부 한 줄 교체
나머지 코드는 원본(main_2507112333.py)과 동일
"""

# ---------------------------------------------------------------------------#
# 1) 표준 / 서드 파티 모듈                                                   #
# ---------------------------------------------------------------------------#
import json, socket, threading, queue, time, argparse
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ---------------------------------------------------------------------------#
# 2) 프로젝트 내부 유틸                                                      #
# ---------------------------------------------------------------------------#
from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat

# ★ 래퍼 IK (multi‑seed wraparound)
from qp_ik_wrapseed import MultiSeedQPIK, IKError

# ---------------------------------------------------------------------------#
# 3) 커맨드 라인 옵션                                                        #
# ---------------------------------------------------------------------------#
cli = argparse.ArgumentParser()
cli.add_argument("--traj",  choices=["plane", "tilt", "oval", "line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err",   action="store_true")
opt = cli.parse_args()

GUI        = not opt.nogui
TRAJ_MODE  = opt.traj
SHOW_GIZMO = (opt.gizmo or True) and GUI    # 기본 ON
PRINT_ERR  = opt.err

# ---------------------------------------------------------------------------#
# 4) 전역 상수                                                               #
# ---------------------------------------------------------------------------#
DT = 0.005                    # 제어 주기 (s)
MAX_VEL = 4.0                 # 관절 속도 제한 (rad/s 또는 m/s)
RX_PORT, TX_PORT = 9000, 9100 # Unity UDP 포트
UNITY_IP = "127.0.0.1"

# ---------------------------------------------------------------------------#
# 5) 로봇 & IK 초기화                                                        #
# ---------------------------------------------------------------------------#
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

# (선택) 사용자 정의 관절 한계 덮어쓰기
user_limits = {0: (0.0, 0.17),    # prismatic joint0
               5: (-1.6, 1.6)}    # wrist pitch joint5

# ★ MultiSeedQPIK: wrap_indices 지정 (joint1, joint4  → 360° 이상 회전 가능)
ik_solver = MultiSeedQPIK(
    pin_robot,
    dt=DT,
    max_vel=MAX_VEL,
    custom_limits=user_limits,
    wrap_indices=[1, 4],
    n_wrap=1                      # ±1 rev 시드
)

# ---------------------------------------------------------------------------#
# 6) 공유 변수 (스레드 간)                                                   #
# ---------------------------------------------------------------------------#
lock = threading.Lock()           # GUI ↔ 제어 데이터 보호
tgt_p = np.array([0.30, 0.00, 0.25])
tgt_R = np.eye(3)
q_cmd = 0.5 * (pin_robot.q_min + pin_robot.q_max)   # 초기 자세
unreach_cnt = 0
obstacles = []                    # Unity → Python 송신 박스들

# ---------------------------------------------------------------------------#
# 7) 좌표계 변환 함수 (Unity LH‑Yup → RH‑Zup)                                 #
# ---------------------------------------------------------------------------#
T = np.array([[1, 0, 0],
              [0, 0, 1],
              [0, 1, 0]])
def u2r_pos(v):
    return np.array([v["x"], v["z"], v["y"]])

def u2r_quat(q):
    return mat2quat(T.T @ quat2mat([q["w"], q["x"], q["y"], q["z"]]) @ T)

# ---------------------------------------------------------------------------#
# 8) (옵션) 내부 궤적 함수                                                   #
# ---------------------------------------------------------------------------#
def make_traj(mode):
    if mode in (None, "plane"):
        R, F = 0.1, 0.5
        C = np.array([0, 0, 0.2])
        return lambda t: (
            C + R * np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0],
            R*2*np.pi*F * np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0],
            np.eye(3)
        )
    if mode == "tilt":
        R, F = 0.1, 0.4
        C = np.array([0.2, 0, 0.25])
        n = np.array([0, 1, 1], float); n /= np.linalg.norm(n)
        vz = np.array([0, 0, 1]); v = np.cross(vz, n)
        cs, vs = vz @ n, np.linalg.norm(v) + 1e-9
        K = np.array([[0, -v[2], v[1]],
                      [v[2], 0, -v[0]],
                      [-v[1], v[0], 0]])
        Rpl = np.eye(3) + K + K @ K * ((1 - cs) / vs**2)
        return lambda t: (
            C + Rpl @ (R * np.r_[np.cos(2*np.pi*F*t), np.sin(2*np.pi*F*t), 0]),
            Rpl @ (R*2*np.pi*F * np.r_[-np.sin(2*np.pi*F*t), np.cos(2*np.pi*F*t), 0]),
            Rpl
        )
    if mode == "oval":
        A, B, F = 0.15, 0.05, 0.3
        C = np.array([0, 0, 0.25])
        return lambda t: (
            C + np.r_[A*np.cos(2*np.pi*F*t), B*np.sin(2*np.pi*F*t), 0],
            np.r_[-A*2*np.pi*F*np.sin(2*np.pi*F*t), B*2*np.pi*F*np.cos(2*np.pi*F*t), 0],
            np.eye(3)
        )
    if mode == "line":
        L, Tp = 0.2, 4.0
        C = np.array([0, 0, 0.2])
        def f(t):
            s = (t % Tp) / Tp
            if s < 0.5:
                pos, vel = -L/2 + L*2*s, L*2/Tp
            else:
                pos, vel = L/2 - L*2*(s-0.5), -L*2/Tp
            return C + np.r_[pos, 0, 0], np.r_[vel, 0, 0], np.eye(3)
        return f
    raise ValueError(mode)

traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ---------------------------------------------------------------------------#
# 9) UDP 수신 스레드                                                         #
# ---------------------------------------------------------------------------#
_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx.bind(("", RX_PORT))
_rx.settimeout(0.001)

_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
TX_EP = (UNITY_IP, TX_PORT)

pkt_q = queue.Queue(maxsize=1)

def rx():
    while not stop.is_set():
        try:
            d, _ = _rx.recvfrom(4096)
            if pkt_q.full():
                pkt_q.get_nowait()
            pkt_q.put_nowait(d)
        except socket.timeout:
            pass

# ---------------------------------------------------------------------------#
# 10) 제어(IK) 스레드                                                       #
# ---------------------------------------------------------------------------#
stop = threading.Event()
UNREACH_THRES = 100
qlim_margin = np.full(pin_robot.nv, 0.05)
qlim_margin[0] = 0.001       # prismatic 더 타이트

def ctrl():
    global q_cmd, unreach_cnt, obstacles
    t0 = time.perf_counter()
    tick = 0
    while not stop.is_set():
        tic = time.perf_counter()

        # ----- 10‑A) 입력 패킷 -------------------------------------------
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
                        "pos":  u2r_pos(b["pos"]),
                        "R":    quat2mat(u2r_quat(b["quat"])),
                        "half": np.array([b["size"]["x"],
                                          b["size"]["z"],
                                          b["size"]["y"]]) * 0.5
                    })
                with lock:
                    obstacles.clear()
                    obstacles.extend(new)

        # ----- 10‑B) 내부 궤적 (옵션) -------------------------------------
        if traj_fn:
            p, v, Rd = traj_fn(time.perf_counter() - t0)
            with lock:
                tgt_p[:] = p
                tgt_R[:] = Rd
        else:
            v = np.zeros(3)

        # ----- 10‑C) unreachable 카운터 ---------------------------------
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pos_err = np.linalg.norm(tgt_p - T_ee[:3, 3])
        at_lim = ((q_cmd <= pin_robot.q_min + qlim_margin) |
                  (q_cmd >= pin_robot.q_max - qlim_margin)).any()
        unreach_cnt = unreach_cnt + 1 if (pos_err > 0.01 and at_lim) else 0

        # ----- 10‑D) IK --------------------------------------------------
        if unreach_cnt < UNREACH_THRES:
            with lock:
                obs_copy = list(obstacles)
            try:
                q_cmd = ik_solver.step(
                    q_cmd, tgt_p, tgt_R,
                    v_cart=v, obstacles=obs_copy
                )
                unreach_cnt = 0
            except IKError:
                unreach_cnt += 1

        # ----- 10‑E) Unity 송신 -----------------------------------------
        T_ee = pin_robot.fk(q_cmd).homogeneous
        pkt = np.concatenate([
            q_cmd,
            T_ee[:3, 3],
            mat2quat(T_ee[:3, :3])
        ]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        # ----- 10‑F) 디버그 출력 ----------------------------------------
        if PRINT_ERR and tick % 40 == 0:
            eo = np.rad2deg(np.linalg.norm(
                pin.log3(T_ee[:3, :3].T @ tgt_R)))
            print(f"[{TRAJ_MODE or 'ext'}] {pos_err*1000:5.1f} mm | "
                  f"{eo:5.2f}° | cnt {unreach_cnt}")
        tick += 1

        # ----- 10‑G) 실시간 슬립 ----------------------------------------
        time.sleep(max(0, DT - (time.perf_counter() - tic)))

# ---------------------------------------------------------------------------#
# 11) 스레드 시작                                                            #
# ---------------------------------------------------------------------------#
threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ---------------------------------------------------------------------------#
# 12) GUI (옵션)                                                             #
# ---------------------------------------------------------------------------#
if GUI:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect([1, 1, 1])
    ax.set(xlim=(-.5, .5), ylim=(-.5, .5), zlim=(0, .6))
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ln, = ax.plot([], [], [], 'b-o')
    tgt = ax.scatter([], [], [], s=60, c='r', marker='^')
    giz = []
    obs_poly = []

    def _vec(p, v, c):
        return ax.plot(
            [p[0], p[0] + v[0]*0.05],
            [p[1], p[1] + v[1]*0.05],
            [p[2], p[2] + v[2]*0.05],
            color=c, lw=2
        )[0]

    def draw(_):
        global giz, obs_poly
        with lock:
            q = q_cmd.copy()
            tp = tgt_p.copy()
            tR = tgt_R.copy()
            obs = list(obstacles)

        pin.framesForwardKinematics(pin_robot.model, pin_robot.data, q)
        pin.updateFramePlacements(pin_robot.model, pin_robot.data)
        pts = [
            pin_robot.data.oMi[i].translation
            for i in range(1, pin_robot.model.njoints)
        ]
        pts.append(pin_robot.fk(q).homogeneous[:3, 3])
        pts = np.asarray(pts)

        ln.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        tgt._offsets3d = ([tp[0]], [tp[1]], [tp[2]])

        # ── 기존 gizmo / obstacle 지우기
        for h in giz:
            h.remove()
        giz.clear()
        for p in obs_poly:
            p.remove()
        obs_poly.clear()

        # 장애물 박스
        for o in obs:
            h = o["half"]; R = o["R"]; c = o["pos"]
            corners = np.array([[ h[0],  h[1],  h[2]],
                                [ h[0],  h[1], -h[2]],
                                [ h[0], -h[1],  h[2]],
                                [ h[0], -h[1], -h[2]],
                                [-h[0],  h[1],  h[2]],
                                [-h[0],  h[1], -h[2]],
                                [-h[0], -h[1],  h[2]],
                                [-h[0], -h[1], -h[2]]])
            world = (R @ corners.T).T + c
            faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4],
                     [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
            poly = Poly3DCollection(
                [[world[i] for i in f] for f in faces],
                facecolors=(0, 1, 1, 0.3),
                edgecolors=(0, 0, 0, 0.2)
            )
            ax.add_collection3d(poly)
            obs_poly.append(poly)

        # EE gizmo + 목표 z‑축
        if SHOW_GIZMO:
            R_ee = pin_robot.fk(q).homogeneous[:3, :3]
            pe = pts[-1]
            for i, c in zip(range(3), ('r', 'b', 'g')):
                giz.append(_vec(pe, R_ee[:, i], c))
            giz.append(_vec(tp, tR[:, 2], 'y'))

    anim = FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
else:
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
