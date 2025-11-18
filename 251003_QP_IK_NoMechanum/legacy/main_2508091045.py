#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unity(AngleManager.cs / PythonBridge2.cs) 맞춤 브리지
- RX(JSON @ 9000): target/boxes (Unity → Python)
- TX(float32 LE @ 9100): [ q(nv) | ee_x | ee_z | ee_y ]  (*nv=7*)

개선점
- URDF 경로 robust (절대경로, 존재 확인, xacro→urdf 변환 fallback)
- 7‑DoF 대응
- QP‑IK: Soft‑limit 슬랙 + 축 반전(sigma)
"""
import os, json, socket, threading, queue, time, argparse
import numpy as np
import pinocchio as pin

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat

from qp_ik_2508091045 import IterativeQPIK_SoftSigma, IKError

# ---------------- CLI ----------------
cli = argparse.ArgumentParser()
cli.add_argument("--model", type=str, default="haptic7dof_250809.urdf",
                 help="URDF(.urdf) or Xacro(.xacro) path")
cli.add_argument("--noslack", action="store_true", help="disable soft-limit slack")
cli.add_argument("--noik", action="store_true", help="disable IK loop (just stream q)")
cli.add_argument("--sigma", type=str, default="", help="comma list of +1/-1 (e.g. +1,+1,+1,+1,+1,+1,+1)")
opt = cli.parse_args()

UNITY_IP          = os.getenv("UNITY_IP", "127.0.0.1")
PY_RX_PORT        = int(os.getenv("PY_RX_PORT", "9000"))
UNITY_LISTEN_PORT = int(os.getenv("UNITY_LISTEN_PORT", "9100"))
DT = 1.0/60.0
RUN_IK = not opt.noik

# ---------------- URDF path robust ----------------
def resolve_urdf(path_hint: str) -> str:
    p = os.path.abspath(path_hint)
    if os.path.isfile(p):
        return p
    # .urdf가 없으면 .xacro 시도
    stem, ext = os.path.splitext(p)
    # 1) 동일 이름 .xacro 존재 → 변환
    cand_xacro = stem + ".xacro"
    if os.path.isfile(cand_xacro):
        return xacro_to_urdf(cand_xacro)
    # 2) hint 자체가 .xacro면 변환
    if ext.lower() == ".xacro":
        return xacro_to_urdf(p)
    # 3) 현재 폴더/스크립트 폴더 재시도
    here = os.path.dirname(os.path.abspath(__file__))
    alt = os.path.join(here, path_hint)
    if os.path.isfile(alt):
        return os.path.abspath(alt)
    # 4) 마지막으로 동일 이름 .xacro를 스크립트 폴더에서 찾기
    alt_xacro = os.path.join(here, stem + ".xacro")
    if os.path.isfile(alt_xacro):
        return xacro_to_urdf(alt_xacro)
    raise FileNotFoundError(f"URDF/Xacro not found: {path_hint}")

# ---------------- Unity→Python 좌표변환 ----------------
T = np.array([[1,0,0],[0,0,1],[0,1,0]], float)
def u2r_pos(v):  return np.array([v["x"], v["z"], v["y"]], dtype=float)
def u2r_quat(q): 
    Ru = quat2mat([q["w"], q["x"], q["y"], q["z"]])
    Rr = T.T @ Ru @ T
    return mat2quat(Rr)

# ---------------- 통신 ----------------
_rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx_sock.bind(("", PY_RX_PORT)); _rx_sock.settimeout(0.001)
_tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); UNITY_EP=(UNITY_IP, UNITY_LISTEN_PORT)
_rx_q = queue.Queue(maxsize=4)
_stop = threading.Event()

def rx_thread():
    while not _stop.is_set():
        try:
            data,_=_rx_sock.recvfrom(65535)
            if _rx_q.full(): _rx_q.get_nowait()
            _rx_q.put_nowait(data)
        except socket.timeout: pass
        except Exception as e:
            print("[RX] error:", e); time.sleep(0.05)

# ---------------- 로봇/IK ----------------
URDF = resolve_urdf(opt.model)   # ★ 여기서 실제로 존재/변환 보장
pin_robot = PinRobot(URDF)       # buildModelFromUrdf(file) 사용 :contentReference[oaicite:7]{index=7}
nv = pin_robot.nv
print(f"[INFO] model: {URDF} | nv={nv}")

# sigma 설정
if opt.sigma:
    s = np.array([float(x) for x in opt.sigma.split(",")], float)
    assert s.shape==(nv,)
else:
    s = np.ones(nv, float)

ik = IterativeQPIK_SoftSigma(pin_robot, dt=DT, max_vel=2.0,
                             soft_limits=not opt.noslack,
                             slack_weight=1e5,
                             sigma=s)

q_cmd = 0.5*(pin_robot.q_min+pin_robot.q_max)
tgt_p = np.array([0.30,0.00,0.25], float)
tgt_R = np.eye(3)
lock  = threading.Lock()

def ctrl_loop():
    global q_cmd, tgt_p, tgt_R
    while not _stop.is_set():
        tic=time.perf_counter()

        # 1) JSON 수신
        try: raw=_rx_q.get_nowait()
        except queue.Empty: raw=None
        if raw:
            try:
                msg=json.loads(raw.decode('utf-8'))
                if "target" in msg:
                    with lock:
                        tgt_p[:] = u2r_pos(msg["target"]["pos"])
                        # 회전목표를 쓰려면 다음 줄 활성화:
                        # tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
            except Exception as e:
                print("[RX] JSON parse error:", e)

        # 2) IK
        if RUN_IK:
            try:
                with lock:
                    q_cmd = ik.step_ui(q_cmd, tgt_p, tgt_R, v_cart=np.zeros(3), obstacles=None)
            except IKError:
                pass

        # 3) EE pose & 송신
        T_ee = pin_robot.fk(s * q_cmd).homogeneous  # 내부는 물리부호, UI는 q_cmd이므로 s*q_cmd가 실제
        ee_p = T_ee[:3,3]
        payload = np.concatenate([
            (s*q_cmd).astype(np.float32),                  # Unity에는 물리부호값을 보냄(AngleManager가 rad→deg 변환)
            np.array([ee_p[0], ee_p[2], ee_p[1]], np.float32)  # x, z, y
        ]).astype('<f4').tobytes()
        try: _tx_sock.sendto(payload, UNITY_EP)
        except Exception as e: print("[TX] send error:", e)

        time.sleep(max(0, DT-(time.perf_counter()-tic)))

if __name__=="__main__":
    try:
        threading.Thread(target=rx_thread, daemon=True).start()
        ctrl_loop()
    except KeyboardInterrupt:
        pass
    finally:
        _stop.set()
        try: _rx_sock.close()
        except: pass
        try: _tx_sock.close()
        except: pass
