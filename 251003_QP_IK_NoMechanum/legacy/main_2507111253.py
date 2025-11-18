#!/usr/bin/env python3
# main.py – Up‑vector QP‑IK + 안전정지 + 화살표 잔상 해결
# -----------------------------------------------------------------
import json, socket, threading, queue, time, argparse
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from xacro_utils import xacro_to_urdf
from robot_pin    import PinRobot
from utility      import quat2mat, mat2quat
from qp_ik_2507111150 import IterativeQPIK, IKError

# ── CLI ─────────────────────────────────────────────
cli = argparse.ArgumentParser()
cli.add_argument("--traj", choices=["plane","tilt","oval","line"])
cli.add_argument("--nogui", action="store_true")
cli.add_argument("--gizmo", action="store_true")
cli.add_argument("--err"  , action="store_true")
opt = cli.parse_args()

GUI        = not opt.nogui
TRAJ_MODE  = opt.traj
TRAJ_MODE = "tilt"
SHOW_GIZMO = (opt.gizmo or True) and GUI
PRINT_ERR  = opt.err

# ── 통신/상수 ────────────────────────────────────────
DT = 0.005;  MAX_VEL = 4.0
RX_PORT, TX_PORT = 9000, 9100
UNITY_IP = "127.0.0.1"

# ── Robot & IK ──────────────────────────────────────
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)
ik_solver = IterativeQPIK(pin_robot, dt=DT, max_vel=MAX_VEL)

# ── 공유 상태 ────────────────────────────────────────
lock = threading.Lock()
tgt_p = np.array([0.30,0.00,0.25])
tgt_R = np.eye(3)
q_cmd = 0.5*(pin_robot.q_min+pin_robot.q_max)
unreach_cnt = 0                    # 정지 타이머

# Y‑up LH → Z‑up RH
T = np.array([[1,0,0],[0,0,1],[0,1,0]])
def u2r_pos(v):  return np.array([v["x"],v["z"],v["y"]])
def u2r_quat(q): return mat2quat(T.T @ quat2mat([q["w"],q["x"],q["y"],q["z"]]) @ T)

# ── Trajectory ──────────────────────────────────────
def make_traj(mode):
    if mode in (None,"plane"):
        R,F,C = 0.1,0.5,np.array([0,0,0.2])
        return lambda t:( C+R*np.r_[np.cos(2*np.pi*F*t),
                                   np.sin(2*np.pi*F*t),0],
                          R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t),
                                             np.cos(2*np.pi*F*t),0],
                          np.eye(3))
    if mode=="tilt":
        R,F,C = 0.1,0.4,np.array([0.2,0,0.25])
        n = np.array([0,1,1],dtype=float); n/=np.linalg.norm(n)   # <‑ dtype 해결
        vz=np.array([0,0,1]); v=np.cross(vz,n)
        cs,vs = vz@n, np.linalg.norm(v)+1e-9
        K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        Rpl=np.eye(3)+K+K@K*((1-cs)/vs**2)
        return lambda t:( C+Rpl@(R*np.r_[np.cos(2*np.pi*F*t),
                                         np.sin(2*np.pi*F*t),0]),
                          Rpl@(R*2*np.pi*F*np.r_[-np.sin(2*np.pi*F*t),
                                                 np.cos(2*np.pi*F*t),0]),
                          Rpl )
    if mode=="oval":
        A,B,F,C = 0.15,0.05,0.3,np.array([0,0,0.25])
        return lambda t:( C+np.r_[A*np.cos(2*np.pi*F*t),
                                  B*np.sin(2*np.pi*F*t),0],
                          np.r_[-A*2*np.pi*F*np.sin(2*np.pi*F*t),
                                 B*2*np.pi*F*np.cos(2*np.pi*F*t),0],
                          np.eye(3))
    if mode=="line":
        L,Tp,C = 0.2,4.0,np.array([0,0,0.2])
        def f(t):
            s=(t%Tp)/Tp
            if s<0.5: pos,vel=-L/2+L*2*s, L*2/Tp
            else:     pos,vel= L/2-L*2*(s-0.5), -L*2/Tp
            return C+np.r_[pos,0,0], np.r_[vel,0,0], np.eye(3)
        return f
    raise ValueError(mode)
traj_fn = make_traj(TRAJ_MODE) if TRAJ_MODE else None

# ── UDP Threads ─────────────────────────────────────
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

# ── Control Loop ────────────────────────────────────
stop = threading.Event()
UNREACH_THRES = 100
qlim_margin=np.full(pin_robot.nv,0.05); qlim_margin[0]=0.001

def ctrl():
    global q_cmd, unreach_cnt
    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        tic=time.perf_counter()
        # ‑‑ 패킷 수신 ---------------------------------------
        new_tgt=False
        try: raw=pkt_q.get_nowait()
        except queue.Empty: raw=None
        if raw and traj_fn is None:
            msg=json.loads(raw.decode())
            if "target" in msg:
                with lock:
                    tgt_p[:]=u2r_pos(msg["target"]["pos"])
                    tgt_R[:]=quat2mat(u2r_quat(msg["target"]["quat"]))
                new_tgt=True
        if new_tgt: unreach_cnt=0            # 새 목표 → 재시작

        # ‑‑ Traj -------------------------------------------
        if traj_fn:
            p,v,Rd=traj_fn(time.perf_counter()-t0)
            with lock: tgt_p[:]=p; tgt_R[:]=Rd
        else: v=np.zeros(3)

        # ‑‑ Unreachable 판정 ------------------------------
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pos_err=np.linalg.norm(tgt_p-T_ee[:3,3])
        at_lim = np.any(q_cmd<=pin_robot.q_min+qlim_margin) or \
                 np.any(q_cmd>=pin_robot.q_max-qlim_margin)
        unreachable=pos_err>0.01 and at_lim
        if unreachable: unreach_cnt+=1
        else: unreach_cnt=0

        # ‑‑ IK ---------------------------------------------
        if unreach_cnt<UNREACH_THRES:
            try:
                q_cmd=ik_solver.step(q_cmd,tgt_p,tgt_R,v_cart=v)
                unreach_cnt=0               # 해 찾으면 즉시 리셋
            except IKError:
                unreach_cnt+=1

        # ‑‑ Unity 송신 -------------------------------------
        T_ee=pin_robot.fk(q_cmd).homogeneous
        pkt=np.concatenate([q_cmd,T_ee[:3,3],mat2quat(T_ee[:3,:3])]).astype(np.float32)
        _tx.sendto(pkt.tobytes(),TX_EP)

        if PRINT_ERR and tick%40==0:
            eo=np.rad2deg(np.linalg.norm(pin.log3(T_ee[:3,:3].T@tgt_R)))
            print(f"[{TRAJ_MODE or 'ext'}] {pos_err*1000:5.1f} mm | {eo:5.2f}° | cnt {unreach_cnt}")
        tick+=1
        time.sleep(max(0,DT-(time.perf_counter()-tic)))

threading.Thread(target=rx ,daemon=True).start()
threading.Thread(target=ctrl,daemon=True).start()

# ── GUI: 3‑D plot & 잔상 없는 벡터 표시 ────────────────────────────
if GUI:
    fig=plt.figure(figsize=(8,6)); ax=fig.add_subplot(111,projection='3d')
    ax.set_box_aspect([1,1,1]); ax.set(xlim=(-.5,.5),ylim=(-.5,.5),zlim=(0,.6))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ln,=ax.plot([],[],[],'b-o'); tgt=ax.scatter([],[],[],s=60,c='r',marker='^')
    giz=[]                                     # 각 프레임에 생성된 Line3D 핸들

    def _vec(p, v, color):                     # 선분 하나 그리기
        return ax.plot([p[0],p[0]+v[0]*0.05],
                       [p[1],p[1]+v[1]*0.05],
                       [p[2],p[2]+v[2]*0.05],
                       color=color,lw=2)[0]

    def draw(_):
        global giz
        with lock:
            q=q_cmd.copy(); tp=tgt_p.copy(); tR=tgt_R.copy()
        pin.framesForwardKinematics(pin_robot.model,pin_robot.data,q)
        pin.updateFramePlacements(pin_robot.model,pin_robot.data)
        pts=[pin_robot.data.oMi[i].translation for i in range(1,pin_robot.model.njoints)]
        pts.append(pin_robot.fk(q).homogeneous[:3,3]); pts=np.asarray(pts)
        ln.set_data_3d(pts[:,0],pts[:,1],pts[:,2])
        tgt._offsets3d=([tp[0]],[tp[1]],[tp[2]])
        for h in giz: h.remove()
        giz.clear()
        if SHOW_GIZMO:
            R_ee=pin_robot.fk(q).homogeneous[:3,:3]; pe=pts[-1]
            axes_col=('r','b','g')
            for i,c in enumerate(axes_col):
                giz.append(_vec(pe,R_ee[:,i],c))
            giz.append(_vec(tp,tR[:,2],'y'))   # Target up‑vector
    anim=FuncAnimation(fig,draw,interval=33,cache_frame_data=False)
    try: plt.show()
    finally: stop.set()
else:
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
