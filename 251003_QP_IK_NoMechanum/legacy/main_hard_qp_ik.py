#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main loop – Hard‑constraint QP‑IK + UDP  + matplotlib 시각화
"""
import socket, json, time, threading, sys, numpy as np, matplotlib.pyplot as plt
from qp_ik_hard import QPIKHard, IKError

# ---------- 사용자 설정 ------------------------------
URDF_FILE   = "haptic.urdf.xacro"
PORT_IN     = 9000           # Unity → Python
PORT_OUT    = 9100           # Python → Unity
DT          = 0.005
SAFE_MARGIN = 0.01           # 1 cm
# -----------------------------------------------------

# Unity 좌→우 좌표 변환
def u2w(p): return np.array([p[0], -p[2], p[1]])
def w2u(p): return np.array([p[0], p[2], -p[1]])

# UDP 소켓
rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
rx.bind(("", PORT_IN)); rx.settimeout(0.001)
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
UNITY_EP = ("127.0.0.1", PORT_OUT)

pkt_latest = None
def rx_loop():
    global pkt_latest
    while True:
        try:
            d, _ = rx.recvfrom(8192)
            pkt_latest = d
        except socket.timeout:
            pass
threading.Thread(target=rx_loop, daemon=True).start()

# IK 객체
ik = QPIKHard(URDF_FILE, safe_distance=SAFE_MARGIN)

# matplotlib
plt.ion()
fig = plt.figure(figsize=(7, 6))
ax  = fig.add_subplot(111, projection='3d')
ax.set_box_aspect([1,1,1])

target_p = np.array([0.3, 0.0, 0.25])
target_up = np.array([0, 0, 1])
obstacles = []

while plt.fignum_exists(fig.number):
    tic = time.perf_counter()

    # ---- Unity 패킷 해석 -----------------------------------
    if pkt_latest is not None:
        try:
            msg = json.loads(pkt_latest.decode())
            tp = msg['target']['pos']
            target_p = u2w([tp['x'], tp['y'], tp['z']])
            target_up = np.array([0, 0, 1])          # y‑up 사용
            obs = []
            for b in msg['boxes']:
                c = u2w([b['pos']['x'], b['pos']['y'], b['pos']['z']])
                size = np.array([b['size']['x'], b['size']['z'], b['size']['y']])
                obs.append((c, size/2))
            obstacles = obs
        except Exception as e:
            print("JSON error:", e, file=sys.stderr)

    # ---- IK 한 스텝 ---------------------------------------
    try:
        ik.step(target_p, target_up, obstacles)
    except IKError:
        pass                                   # infeasible → 자세 유지

    ee_pos, _ = ik.fk()

    # ---- Unity 로 송신 ------------------------------------
    payload = np.concatenate([ik.q, w2u(ee_pos)]).astype(np.float32).tobytes()
    tx.sendto(payload, UNITY_EP)

    # ---- 시각화 -------------------------------------------
    ax.cla()
    ax.set_xlim(-0.3, 0.3); ax.set_ylim(-0.3, 0.3); ax.set_zlim(0, 0.5)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

    # 로봇 링크
    for i in range(ik.nj):
        pA, pB = ik.link_pos[i], ik.link_pos[i+1]
        ax.plot([pA[0], pB[0]], [pA[1], pB[1]], [pA[2], pB[2]], 'b', lw=3)
    ax.scatter(ik.link_pos[:,0], ik.link_pos[:,1], ik.link_pos[:,2], c='b', s=20)

    # EE · Target
    ax.scatter([ee_pos[0]],[ee_pos[1]],[ee_pos[2]], c='m', marker='o', s=40)
    ax.scatter([target_p[0]],[target_p[1]],[target_p[2]], c='r', marker='*', s=70)

    # 장애물 박스
    for (c, half) in obstacles:
        ax.bar3d(c[0]-half[0], c[1]-half[1], c[2]-half[2],
                 2*half[0], 2*half[1], 2*half[2],
                 color=(0,1,1,0.3), shade=True)

    plt.pause(max(0, DT - (time.perf_counter() - tic)))
