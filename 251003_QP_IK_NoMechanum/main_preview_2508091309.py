#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – QP-IK 실시간 시뮬
· UDP 60 Hz
· 채터링 ↓ + 반응 ↑: (1) Preview 보상, (2) QP Δdq-penalty, (3) 선택적 OneEuro
"""
import json, socket, threading, queue, time, argparse
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2508091309 import IterativeQPIK, IKError  # ← 새 QP(Δdq 페널티 포함)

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
DT=0.005
RX_PORT,TX_PORT=9000,9100
UNITY_IP="127.0.0.1"

# ====== 응답성 vs 채터링 튜닝 파라미터 ====================
USE_ONE_EURO = False     # True로 켜면 One Euro 사용(반응↑, 잡음 억제)
FMIN_POS = 1.5           # OneEuro: 최소 컷오프[Hz] (위치)
BETA_POS = 40.0          # OneEuro: 속도 민감도 (위치)
FMIN_ROT = 1.5           # OneEuro: 최소 컷오프[Hz] (회전)
BETA_ROT = 40.0          # OneEuro: 속도 민감도 (회전)
DCUT    = 1.0            # OneEuro: 미분용 컷오프[Hz]

PREDICT_HORIZON = 0.03   # [s] 미리보기(프리뷰) 시간(지연 상쇄)  # ← 체감 응답↑ (Smith/Preview) 
V_MAX_TGT = 0.6          # [m/s] 목표 위치 rate limit (과다하면 진동↑, 낮으면 느려짐)
W_MAX_TGT = np.deg2rad(180.0)  # [rad/s] 목표 회전 rate limit

BETA_Q    = 0.35         # q 명령 블렌딩(0~1). 작을수록 더 매끈(느림), 클수록 민첩(거칠)
# =========================================================

# ── 로봇 & IK --------------------------------------------
URDF      = xacro_to_urdf("haptic7dof_250809.urdf.xacro")
pin_robot = PinRobot(URDF)

user_limits={0:(0.0,0.17), 5:(-1.6,1.6)}
ik_solver = IterativeQPIK(
    pin_robot, dt=DT, max_vel=3.2,         # 약간 보수적
    kp_p=65.0, kp_o=3.2, lam=4e-4,         # 반응/안정 균형
    custom_limits=user_limits,
    w_smooth=20.0                           # ← Δdq 페널티(핵심): 응답 유지 + 채터링 억제
)

# ── 공유 변수 ---------------------------------------------
lock=threading.Lock()
tgt_p=np.array([0.30,0.00,0.25]); tgt_R=np.eye(3)
q_cmd=0.5*(pin_robot.q_min+pin_robot.q_max)
unreach_cnt=0; obstacles=[]
qlim_margin=np.full(pin_robot.nv,0.05); qlim_margin[0]=0.001
UNREACH_THRES=100

# Unity(Y‑up LH) → Python(Z‑up RH)
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# ---------- 보조: One Euro / rate limit / preview ----------
def alpha_fc(fc, dt):
    # One Euro: alpha = 1 / (1 + tau/dt), tau = 1/(2πfc)   (Casiez+ 2012)
    tau = 1.0/(2.0*np.pi*max(1e-6,fc))
    return 1.0 / (1.0 + tau/dt)

class OneEuro:
    def __init__(self, x0, fmin, beta, dcut):
        self.x = x0.copy()
        self.dx = np.zeros_like(x0)
        self.fmin, self.beta, self.dcut = fmin, beta, dcut
    def step(self, x_meas, dt):
        # 미분 추정 필터
        a_d = alpha_fc(self.dcut, dt)
        dx_meas = (x_meas - self.x)/dt
        self.dx = (1-a_d)*self.dx + a_d*dx_meas
        # 적응 컷오프
        fc = self.fmin + self.beta * np.linalg.norm(self.dx)
        a = alpha_fc(fc, dt)
        self.x = (1-a)*self.x + a*x_meas
        return self.x, self.dx

def rate_limit_vec(prev, target, vmax, dt):
    dp = target - prev
    n = np.linalg.norm(dp)
    if n > vmax*dt and n > 1e-12:
        return prev + dp*(vmax*dt/n)
    return target

def rate_limit_rot(R_prev, R_target, wmax, dt):
    dR  = R_prev.T @ R_target
    phi = pin.log3(dR)
    ang = np.linalg.norm(phi)
    if ang > wmax*dt and ang > 1e-12:
        return R_prev @ pin.exp3(phi*(wmax*dt/ang))
    return R_target

# ── (선택) 내부 궤적 --------------------------------------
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
traj_fn=make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ── UDP ---------------------------------------------------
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

# ── 제어 ---------------------------------------------------
stop=threading.Event()

# 필터 상태
des_p = tgt_p.copy(); prev_p = des_p.copy()
des_R = tgt_R.copy(); prev_R = des_R.copy()
if USE_ONE_EURO:
    euro_p = OneEuro(des_p.copy(), FMIN_POS, BETA_POS, DCUT)
    # 회전은 간단히: 측정 회전의 각속도(so3)를 추정해 적응형 필터 → 적분
    euro_w = OneEuro(np.zeros(3), FMIN_ROT, BETA_ROT, DCUT)

def ctrl():
    global q_cmd, unreach_cnt, obstacles
    global des_p, des_R, prev_p, prev_R
    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        tic=time.perf_counter()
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
                    new.append({"pos": u2r_pos(b["pos"]),
                                "R"  : quat2mat(u2r_quat(b["quat"])),
                                "half": np.array([b["size"]["x"], b["size"]["z"], b["size"]["y"]])*0.5})
                with lock:
                    obstacles.clear(); obstacles.extend(new)

        # 목표 생성 -------------------------------------------------
        if traj_fn:
            p_meas, v_traj, R_meas = traj_fn(time.perf_counter()-t0)
        else:
            with lock:
                p_meas = tgt_p.copy(); R_meas = tgt_R.copy()
            v_traj = np.zeros(3)

        if USE_ONE_EURO:
            # One Euro: 위치
            des_p, v_est = euro_p.step(p_meas, DT)
            # One Euro: 회전 각속도 추정 후 적분
            w_meas = pin.log3(des_R.T @ R_meas)/DT
            w_hat, _ = euro_w.step(w_meas, DT)
            des_R = des_R @ pin.exp3(w_hat*DT)
        else:
            # 가벼운 1차 필터 없이 바로 사용(응답 우선)
            des_p = p_meas; des_R = R_meas
            v_est = v_traj

        # rate limit (너무 급격한 타깃 변화 억제)
        des_p = rate_limit_vec(prev_p, des_p, V_MAX_TGT, DT)
        des_R = rate_limit_rot(prev_R, des_R, W_MAX_TGT, DT)

        # 목표 속도/각속도
        v_cart = (des_p - prev_p)/DT
        w_cart = pin.log3(prev_R.T @ des_R)/DT
        prev_p = des_p.copy(); prev_R = des_R.copy()

        # ==== Preview 보상: 한 템포 앞선 타깃(지연 상쇄) ====
        p_cmd = des_p + PREDICT_HORIZON * v_cart
        R_cmd = des_R @ pin.exp3(PREDICT_HORIZON * w_cart)
        # ===================================================

        # 도달불가 판정(그대로)
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pos_err=np.linalg.norm(p_cmd-T_ee[:3,3])
        at_lim=((q_cmd<=pin_robot.q_min+qlim_margin)|
                (q_cmd>=pin_robot.q_max-qlim_margin)).any()
        unreach_cnt = unreach_cnt+1 if (pos_err>0.01 and at_lim) else 0

        # IK -------------------------------------------------
        if unreach_cnt<UNREACH_THRES:
            try:
                with lock: obs_copy=list(obstacles)
                q_next = ik_solver.step(q_cmd, p_cmd, R_cmd,
                                        v_cart=v_cart, obstacles=obs_copy)
                # q 블렌딩(미세 잡음 억제, 큰 동작엔 따라감)
                q_cmd = (1.0 - BETA_Q)*q_cmd + BETA_Q*q_next
                unreach_cnt=0
            except IKError:
                unreach_cnt+=1

        # Unity 송신
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pkt=np.concatenate([q_cmd,T_ee[:3,3],mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(), TX_EP)

        if PRINT_ERR and tick%40==0:
            eo=np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@R_cmd)))
            print(f"[{TRAJ_MODE or 'ext'}] {pos_err*1000:5.1f} mm | {eo:5.2f}° | cnt {unreach_cnt}")
        tick+=1
        time.sleep(max(0, DT-(time.perf_counter()-tic)))

threading.Thread(target=rx,   daemon=True).start()
threading.Thread(target=ctrl, daemon=True).start()

# ── GUI ----------------------------------------------------
if GUI:
    fig=plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')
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
        with lock:
            q = q_cmd.copy(); tp = prev_p.copy(); tR = prev_R.copy()
            obs = list(obstacles)
        pin.forwardKinematics(pin_robot.model, pin_robot.data, q)
        pin.updateFramePlacements(pin_robot.model, pin_robot.data)
        pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts=np.asarray(pts)
        ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
        tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])
        for h in giz: h.remove()
        giz.clear()
        for p in obs_poly: p.remove()
        obs_poly.clear()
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
        if SHOW_GIZMO:
            R_ee=pin_robot.fk(q).homogeneous[:3,:3]; pe=pts[-1]
            for i,c in zip(range(3),('r','b','g')):
                giz.append(_vec(pe,R_ee[:,i],c))
            giz.append(_vec(tp,tR[:,2],'y'))

    anim=FuncAnimation(fig, draw, interval=33, cache_frame_data=False)
    try: plt.show()
    finally: stop.set()
else:
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
