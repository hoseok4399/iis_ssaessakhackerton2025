#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_2508091048.py

- Unity(AngleManager.cs / PythonBridge2.cs)와 1:1 호환
- RX(JSON@9000): target/boxes (Unity→Python)
- TX(float32 LE@9100): [ q(nv) | ee_x | ee_z | ee_y ]
- URDF/Xacro 경로 탐색 강화 (절대/상대 + rglob)
- QP-IK: Soft-limit 슬랙 + Sigma(축 반전) 옵션
"""
import os, json, socket, threading, queue, time, argparse, sys
from pathlib import Path
import numpy as np
import pinocchio as pin

from xacro_utils import xacro_to_urdf       # xacro.process_file 기반 변환 :contentReference[oaicite:6]{index=6}
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat

from qp_ik_2508091045 import IterativeQPIK_SoftSigma, IKError

# ---------------- CLI ----------------
cli = argparse.ArgumentParser()
cli.add_argument("--model", type=str, default="haptic7dof_250809.urdf",
                 help="URDF(.urdf) or Xacro(.xacro) path (absolute or relative)")
cli.add_argument("--noslack", action="store_true", help="disable soft-limit slack")
cli.add_argument("--noik", action="store_true", help="disable IK loop")
cli.add_argument("--sigma", type=str, default="", help="comma list of +1/-1 (e.g. +1,+1,+1,+1,+1,+1,+1)")
opt = cli.parse_args()

UNITY_IP          = os.getenv("UNITY_IP", "127.0.0.1")
PY_RX_PORT        = int(os.getenv("PY_RX_PORT", "9000"))
UNITY_LISTEN_PORT = int(os.getenv("UNITY_LISTEN_PORT", "9100"))
DT = 1.0/60.0
RUN_IK = not opt.noik

# ---------------- 경로 Resolver (강화) ----------------
def resolve_urdf(path_hint: str) -> str:
    """
    1) 절대경로 존재하면 사용
    2) 스크립트폴더 기준 상대경로 검사
    3) CWD 기준 상대경로 검사
    4) 프로젝트 루트(Assets 포함 상위)에서 rglob로 .urdf / .xacro 탐색
    5) .xacro면 xacro_to_urdf() 변환
    """
    candidates = []
    hint = Path(path_hint)

    # 0) 확장자 후보 (.urdf <-> .xacro)
    exts = [hint.suffix.lower()] if hint.suffix else []
    if ".urdf" not in exts: exts.append(".urdf")
    if ".xacro" not in exts: exts.append(".xacro")

    # 1) 절대경로들
    for e in exts:
        p = (Path(path_hint).with_suffix(e)).expanduser().resolve()
        candidates.append(p)

    # 2) 스크립트 폴더 기준
    here = Path(__file__).resolve().parent
    for e in exts:
        candidates.append((here / Path(path_hint).with_suffix(e)).resolve())

    # 3) CWD 기준
    cwd = Path.cwd().resolve()
    for e in exts:
        candidates.append((cwd / Path(path_hint).with_suffix(e)).resolve())

    # 첫 번째 존재하는 것 반환
    for p in candidates:
        if p.is_file():
            return str( xacro_to_urdf(str(p)) if p.suffix.lower()==".xacro" else p )

    # 4) rglob 탐색 (프로젝트 루트 추정: 'Assets' 기준 상위)
    root = here
    for up in [here, here.parent, here.parent.parent]:
        if (up / "Assets").exists(): root = up; break

    names = [hint.stem] if hint.stem else []
    # 추가로 흔한 이름도 힌트로
    names += ["haptic", "haptic7dof", "haptic7dof_250809"]
    seen = set()
    for e in (".urdf", ".xacro"):
        for n in names:
            pattern = f"**/{n}*{e}"
            for p in root.rglob(pattern):
                if p.is_file():
                    if str(p) in seen: continue
                    seen.add(str(p))
                    return str( xacro_to_urdf(str(p)) if e==".xacro" else p )

    # 실패 로그
    print("[resolve_urdf] CWD:", cwd)
    print("[resolve_urdf] SCRIPT_DIR:", here)
    print("[resolve_urdf] Tried:", *map(str,candidates), sep="\n  - ")
    raise FileNotFoundError(f"URDF/Xacro not found: {path_hint}")

# ---------------- Unity→Python 좌표변환 ----------------
T = np.array([[1,0,0],[0,0,1],[0,1,0]], float)  # Unity(Y-up) ↔ Z-up 간 축 매핑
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
URDF = resolve_urdf(opt.model)     # ★ 존재/변환 보장
pin_robot = PinRobot(URDF)         # buildModelFromUrdf(file path) :contentReference[oaicite:7]{index=7}
nv = pin_robot.nv
print(f"[INFO] model: {URDF} | nv={nv} | CWD={Path.cwd().resolve()}")

# sigma
if opt.sigma:
    s = np.array([float(x) for x in opt.sigma.split(",")], float)
    assert s.shape==(nv,)
else:
    s = np.ones(nv, float)

ik = IterativeQPIK_SoftSigma(pin_robot, dt=DT, max_vel=2.0,
                             soft_limits=not opt.noslack,
                             slack_weight=1e5,
                             sigma=s)

q_cmd = 0.5*(pin_robot.q_min+pin_robot.q_max)   # UI 좌표계에서의 q
tgt_p = np.array([0.30,0.00,0.25], float)
tgt_R = np.eye(3)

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
                    tgt_p[:] = u2r_pos(msg["target"]["pos"])
                    # 회전목표 쓰려면:
                    # tgt_R[:] = quat2mat(u2r_quat(msg["target"]["quat"]))
            except Exception as e:
                print("[RX] JSON parse error:", e)

        # 2) IK
        if RUN_IK:
            try:
                q_cmd = ik.step_ui(q_cmd, tgt_p, tgt_R,
                                   v_cart=np.zeros(3), obstacles=None)
            except IKError:
                pass

        # 3) EE & 송신
        #  - FK는 물리부호(q_phys = s*q_cmd)로 계산
        q_phys = s * q_cmd
        T_ee = pin_robot.fk(q_phys).homogeneous
        ee_p = T_ee[:3,3]

        #  - Payload: [ q_phys(nv) | ee_x | ee_z | ee_y ]
        payload = np.concatenate([
            q_phys.astype(np.float32),
            np.array([ee_p[0], ee_p[2], ee_p[1]], np.float32)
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
