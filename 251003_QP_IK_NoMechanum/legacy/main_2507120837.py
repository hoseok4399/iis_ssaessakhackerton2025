#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
메인 – Hard Joint‑Limit + Collision‑Avoid QP‑IK (multi‑seed wraparound 버전)
· Unity ↔ Python UDP 60 Hz
· matplotlib 3‑D GUI
────────────────────────────────────────────────────────────
변경 포인트
  1) IterativeQPIK → MultiSeedQPIK 로 교체
  2) wrap_indices 설정 (예: joint1, joint4)
  3) ctrl() 내 IK 호출부 한 줄 수정
기타 구조·GUI·UDP 는 원본과 동일
"""
# ---------- 기존 import 그대로 --------------------------
import json, socket, threading, queue, time, argparse, itertools
import numpy as np, pinocchio as pin
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from utility     import quat2mat, mat2quat

# NEW: 래퍼 IK
from qp_ik_wrapseed import MultiSeedQPIK, IKError

# ---------- CLI / 옵션 ----------------------------------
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

# ---------- 상수 ----------------------------------------
DT=0.005; MAX_VEL=4.0
RX_PORT,TX_PORT=9000,9100
UNITY_IP="127.0.0.1"

# ---------- 로봇 & IK ------------------------------------
URDF      = xacro_to_urdf("haptic.urdf.xacro")
pin_robot = PinRobot(URDF)

# (선택) 사용자 지정 관절 한계
user_limits={0:(0.0,0.17), 5:(-1.6,1.6)}

# ★ 변경 1 — MultiSeedQPIK 사용, wrap_indices 지정
ik_solver = MultiSeedQPIK(
    pin_robot,
    dt=DT, max_vel=MAX_VEL,
    custom_limits=user_limits,
    wrap_indices=[1,4],   # joint1, joint4 만 2π 래핑
    n_wrap=1              # ±1 rev
)

# ---------- 이하 코드(UDP/GU﻿I/제어 스레드 등)는 원본과 동일 -------------
# [중략]  ⋯  중복 부분은 main_2507112333.py 와 동일
#   ── ctrl() 스레드 내부 IK 호출부만 수정됨 ──

def ctrl():
    global q_cmd, unreach_cnt, obstacles
    t0=time.perf_counter(); tick=0
    while not stop.is_set():
        # ① 기존 패킷·궤적 처리 → 동일
        # ② unreachable 판정      → 동일

        # ③ IK 호출 (★ 변경 2)
        if unreach_cnt < UNREACH_THRES:
            with lock: obs_copy = list(obstacles)
            try:
                q_cmd = ik_solver.step(
                    q_cmd, tgt_p, tgt_R,
                    v_cart=v, obstacles=obs_copy
                )
                unreach_cnt = 0
            except IKError:
                unreach_cnt += 1