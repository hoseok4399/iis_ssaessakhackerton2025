#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
py_unity_bridge_match_250809.py

- Unity 현재 코드(AngleManager.cs, PythonBridge2.cs)에 맞춘 파이썬 브리지
- 수신(JSON @ 9000): target/boxes (Unity → Python)
- 송신(float32 binary @ 9100): [ q_cmd(N) | ee_pos.x | ee_pos.z | ee_pos.y ] (Python → Unity)
  ※ Unity의 ee_pos = Vector3(arr[6], arr[8], arr[7]) 과 호환 (N=6 가정)

- 로봇/IK: Pinocchio + QP-IK (qp_ik_2507112333.IterativeQPIK)
- 좌표 변환: (Unity→Python) 기존 사용 매핑과 동일
"""

import os, json, socket, threading, queue, time
import numpy as np
import pinocchio as pin

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat
from qp_ik_2507112333 import IterativeQPIK, IKError

# --------------------------- 설정 ---------------------------
UNITY_IP         = os.getenv("UNITY_IP", "127.0.0.1")
PY_RX_PORT       = int(os.getenv("PY_RX_PORT", "9000"))   # Python 수신 (Unity → Python)
UNITY_LISTEN_PORT= int(os.getenv("UNITY_LISTEN_PORT", "9100"))  # Unity 수신 (Python → Unity)

DT         = 1.0/60.0       # 송신 루프 주기 (60 Hz)
RUN_IK     = True           # True면 수신 타깃으로 IK 수행, False면 q 고정 송신
URDF_XACRO = "haptic7dof_250809.urdf"  # 필요시 CLI/환경변수로 바꿔 사용

# --------------------- Unity→Python 좌표 변환 ---------------------
# 기존 코드(main_...py)에서 쓰시던 변환을 그대로 사용합니다.
T = np.array([[1,0,0],[0,0,1],[0,1,0]], float)
def u2r_pos(v_dict):  # Unity(JSON) -> Python/ROS
    return np.array([v_dict["x"], v_dict["z"], v_dict["y"]], dtype=float)

def u2r_quat(q_dict):  # Unity(JSON) -> Python/ROS (wxyz)
    Ru = quat2mat([q_dict["w"], q_dict["x"], q_dict["y"], q_dict["z"]])
    Rr = T.T @ Ru @ T
    return mat2quat(Rr)

# (참고) Python→Unity 로 EE 위치만 보냅니다. Unity에서 ee_pos = [x,z,y] 순서를
# 다시 (x, y, z)로 재구성하기 때문에, Python은 [x, z, y] 순서로 전송합니다.

# -------------------------- 통신 ---------------------------
_rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_rx_sock.bind(("", PY_RX_PORT))
_rx_sock.settimeout(0.001)

_tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
UNITY_EP = (UNITY_IP, UNITY_LISTEN_PORT)

_rx_q   = queue.Queue(maxsize=4)
_stop   = threading.Event()

def rx_thread():
    """Unity→Python(JSON) 수신; 블로킹 recvfrom은 스레드에서."""
    while not _stop.is_set():
        try:
            data, _ = _rx_sock.recvfrom(65535)
            if _rx_q.full():
                _rx_q.get_nowait()
            _rx_q.put_nowait(data)
        except socket.timeout:
            pass
        except Exception as e:
            print("[RX] error:", e)
            time.sleep(0.05)

# -------------------------- 로봇/IK ---------------------------
urdf = xacro_to_urdf(URDF_XACRO)
pin_robot = PinRobot(urdf)
nv = pin_robot.nv                   # 보낼 q 길이 (Unity motorJoints 길이와 같아야 함)

# q 초기값 = 중간값
q_cmd = 0.5*(pin_robot.q_min + pin_robot.q_max)

# 타깃(초기값)
tgt_p = np.array([0.30, 0.00, 0.25], float)
tgt_R = np.eye(3)

# IK 솔버
ik = IterativeQPIK(pin_robot, dt=DT, max_vel=2.0)
lock = threading.Lock()

# -------------------------- 메인 루프 --------------------------
def ctrl_loop():
    global q_cmd, tgt_p, tgt_R
    t0 = time.perf_counter()
    while not _stop.is_set():
        tic = time.perf_counter()

        # 1) Unity JSON 수신 처리
        try:
            raw = _rx_q.get_nowait()
        except queue.Empty:
            raw = None
        if raw:
            try:
                msg = json.loads(raw.decode("utf-8"))
                if "target" in msg:
                    with lock:
                        tgt_p[:] = u2r_pos(msg["target"]["pos"])
                        _ = u2r_quat(msg["target"]["quat"])  # 필요시 회전 타깃 사용
                # boxes는 원하시면 여기서 파싱 → IK 충돌회피 항에 전달 가능
            except Exception as e:
                print("[RX] JSON parse error:", e)

        # 2) IK
        if RUN_IK:
            try:
                with lock:
                    q_cmd = ik.step(q_cmd, tgt_p, tgt_R, v_cart=np.zeros(3), obstacles=None)
            except IKError:
                pass

        # 3) EE 포즈
        T_ee = pin_robot.fk(q_cmd).homogeneous
        ee_p = T_ee[:3, 3]    # (x, y, z) in robot(base)-frame

        # 4) Python → Unity 송신 페이로드
        #    [ q_cmd(nv) | ee_pos.x | ee_pos.z | ee_pos.y ]   ← Unity의 (6,8,7) 인덱싱과 호환
        #    ※ nv가 6일 때 arr[6]=x, arr[7]=z, arr[8]=y → Unity에서 Vector3(arr[6], arr[8], arr[7]) = (x,y,z)
        payload = np.concatenate([
            q_cmd.astype(np.float32),
            np.array([ee_p[0], ee_p[2], ee_p[1]], dtype=np.float32)  # x, z, y
        ]).astype('<f4').tobytes()   # little-endian float32

        try:
            _tx_sock.sendto(payload, UNITY_EP)
        except Exception as e:
            print("[TX] send error:", e)

        # 5) 주기 유지
        time.sleep(max(0.0, DT - (time.perf_counter() - tic)))

# -------------------------- 시작/종료 --------------------------
if __name__ == "__main__":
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
