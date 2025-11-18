#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gui_app_unity_toggle_250809.py
- URDF(.xacro) 로봇 슬라이더 + (옵션) QP-IK
- Unity와 UDP 연동:
    Unity ➜ Python : Target + Obstacles (JSON, port 9000)
    Python ➜ Unity : [ q(n) | ee_x | ee_z | ee_y ] float32 (port 9100)
- ★ Target Source 토글(단일 소스 보장): GUI / Unity
- PySide6 GUI + Matplotlib 3D, Pinocchio FK/Jacobian
"""
import sys, os, math, json, socket, threading
import numpy as np
from dataclasses import dataclass

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, QTimer

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import pinocchio as pin

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot           # robot_pin.py는 nq/nv를 model에서 노출 or 래퍼에 passthrough 권장
from qp_ik_2508091210 import IterativeQPIK, IKError
from utility import mat2quat, quat2mat

# ------------- UDP 설정 -------------
UNITY_IP   = os.environ.get("UNITY_IP", "127.0.0.1")
RX_PORT    = 9000   # Unity -> Python (JSON)
TX_PORT    = 9100   # Python -> Unity (float32 array)

# Unity(Y-up/LH) ↔ Robot(Z-up/RH) 축 변환행렬 (x,y,z)_U → (x,z,y)_R
T = np.array([[1,0,0],[0,0,1],[0,1,0]], float)
def u2r_pos(v):   return np.array([v["x"], v["z"], v["y"]], float)
def u2r_quat(q):
    R_u = quat2mat([q["w"], q["x"], q["y"], q["z"]])  # Unity Json (x,y,z,w) → [w,x,y,z]
    R_r = T.T @ R_u @ T
    return mat2quat(R_r)

# ---------------------------- 유틸 ----------------------------
def rad2deg(x): return x * 180.0 / math.pi
def deg2rad(x): return x * math.pi / 180.0
def m2mm(x):    return x * 1000.0
def mm2m(x):    return x / 1000.0

@dataclass
class JointInfo:
    name: str
    jtype: str        # 'revolute' or 'prismatic'
    idx_q: int        # index in q-vector
    lo: float
    hi: float

def _shortname_of_joint(j):
    try:    return j.shortname()
    except: return pin.shortname(j)

def extract_scalar_joints(pin_robot: PinRobot) -> list[JointInfo]:
    m = pin_robot.model
    infos=[]
    for jid in range(1, m.njoints):
        j  = m.joints[jid]
        nq = getattr(j, "nq", 1)
        if nq != 1:  # free-flyer 등 제외
            continue
        idx_q = m.idx_qs[jid]
        name  = m.names[jid]
        sn    = _shortname_of_joint(j)
        jtype = "prismatic" if (sn.startswith("JointModelP") or ("Prismatic" in sn)) else "revolute"
        infos.append(JointInfo(name, jtype, idx_q,
                               float(pin_robot.q_min[idx_q]),
                               float(pin_robot.q_max[idx_q])))
    return sorted(infos, key=lambda x: x.idx_q)

# ------------------------- Matplotlib 위젯 -------------------------
class Mpl3D(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(6,5))
        self.ax  = self.fig.add_subplot(111, projection='3d')
        self.canvas = FigureCanvas(self.fig)
        lay = QtWidgets.QVBoxLayout(self); lay.setContentsMargins(0,0,0,0)
        lay.addWidget(self.canvas)
        self._init_axes()
        self.line=None; self.tgt=None
        self.ee_axes=[]; self.tgt_axes=[]
        self.obs_polys=[]

    def _init_axes(self):
        ax = self.ax
        ax.set_box_aspect([1,1,1])
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_xlim(-0.5,0.5); ax.set_ylim(-0.5,0.5); ax.set_zlim(0.0,0.6)
        ax.grid(True)

    def _draw_box(self, pos, R, half, face=(0,1,1,0.25)):
        ax=self.ax
        hx,hy,hz = half
        corners=np.array([[ hx, hy, hz],
                          [ hx, hy,-hz],
                          [ hx,-hy, hz],
                          [ hx,-hy,-hz],
                          [-hx, hy, hz],
                          [-hx, hy,-hz],
                          [-hx,-hy, hz],
                          [-hx,-hy,-hz]])
        world=(R@corners.T).T + pos
        faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],
               [2,3,7,6],[0,2,6,4],[1,3,7,5]]
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        poly=Poly3DCollection([[world[i] for i in f] for f in faces],
                              facecolors=face, edgecolors=(0,0,0,0.2))
        ax.add_collection3d(poly)
        return poly

    def draw(self, pts, ee_pos, ee_R, tgt_p, tgt_R, obstacles):
        ax=self.ax
        if self.line is None:
            self.line, = ax.plot(pts[:,0], pts[:,1], pts[:,2], 'C0-o', lw=2)
        else:
            self.line.set_data_3d(pts[:,0], pts[:,1], pts[:,2])

        # EE frame
        for h in self.ee_axes: h.remove()
        self.ee_axes.clear()
        scale=0.06; cols=('r','g','b')
        for i in range(3):
            v = ee_R[:,i]*scale
            h = ax.plot([ee_pos[0], ee_pos[0]+v[0]],
                        [ee_pos[1], ee_pos[1]+v[1]],
                        [ee_pos[2], ee_pos[2]+v[2]], cols[i], lw=2)[0]
            self.ee_axes.append(h)

        # target (활성 소스만 시각화)
        if tgt_p is not None:
            if self.tgt is None:
                self.tgt = ax.scatter([tgt_p[0]],[tgt_p[1]],[tgt_p[2]], s=60, c='r', marker='^')
            else:
                self.tgt._offsets3d = ([tgt_p[0]],[tgt_p[1]],[tgt_p[2]])
            for h in self.tgt_axes: h.remove()
            self.tgt_axes.clear()
            if tgt_R is not None:
                for i in range(3):
                    v = tgt_R[:,i]*scale
                    h = ax.plot([tgt_p[0], tgt_p[0]+v[0]],
                                [tgt_p[1], tgt_p[1]+v[1]],
                                [tgt_p[2], tgt_p[2]+v[2]], 'y', lw=2)[0]
                    self.tgt_axes.append(h)

        # obstacles
        for p in self.obs_polys: p.remove()
        self.obs_polys.clear()
        for o in obstacles:
            self.obs_polys.append(self._draw_box(o["pos"], o["R"], o["half"]))

        self.canvas.draw_idle()

# ------------------------- 메인 윈도우 -------------------------
class Main(QtWidgets.QMainWindow):
    def __init__(self, urdf_xacro="haptic7dof_250809.urdf.xacro"):
        super().__init__()
        self.setWindowTitle("URDF Slider GUI (Pinocchio + QP-IK + Unity) — Target Source Toggle")
        self.resize(1280, 760)

        # 상태
        self.urdf_path = xacro_to_urdf(urdf_xacro)
        self.pin_robot = PinRobot(self.urdf_path)
        self.joints    = extract_scalar_joints(self.pin_robot)

        # UI-공간 변수 (q_ui: nq 길이)
        self.q_ui = 0.5*(self.pin_robot.q_min + self.pin_robot.q_max)
        self.q_ui = self.q_ui.astype(float)

        # sigma (축 반전)
        # PinRobot에 nq passthrough 없으면 self.pin_robot.model.nq 사용
        nq = getattr(self.pin_robot, "nq", self.pin_robot.model.nq)
        self.sigma = np.ones(nq, float)

        # IK
        self.ik = IterativeQPIK(self.pin_robot, dt=0.01, max_vel=2.0)
        if hasattr(self.ik, "set_sigma"):
            self.ik.set_sigma(self.sigma)

        # 목표(분리 보관): GUI vs Unity
        self.tgt_gui_p = np.array([0.30, 0.00, 0.25], float)
        self.tgt_gui_R = np.eye(3)
        self.tgt_unity_p = self.tgt_gui_p.copy()
        self.tgt_unity_R = self.tgt_gui_R.copy()

        # 현재 사용 소스 (True: Unity, False: GUI)
        self.use_unity_target = True

        # 장애물
        self._obstacles = []    # list of {"pos","R","half"}

        # UDP (Unity→Python JSON)
        self._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx_sock.bind(("", RX_PORT))
        self._rx_sock.settimeout(0.02)
        self._tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._tx_ep   = (UNITY_IP, TX_PORT)
        self._stop    = threading.Event()
        threading.Thread(target=self._rx_loop, daemon=True).start()

        # 타이머
        self.timer = QTimer(self); self.timer.setInterval(20)   # 50Hz
        self.timer.timeout.connect(self._on_tick)

        # 위젯
        self.view = Mpl3D(self)
        self.ctrl = self._build_controls()

        cw = QtWidgets.QWidget(self)
        lay = QtWidgets.QHBoxLayout(cw); lay.setContentsMargins(6,6,6,6)
        lay.addWidget(self.view, 2); lay.addWidget(self.ctrl, 1)
        self.setCentralWidget(cw)

        self.timer.start()
        self._refresh_plot()

    # --------------- UDP 수신 스레드 (Unity→Python JSON) ---------------
    def _rx_loop(self):
        while not self._stop.is_set():
            try:
                data,_ = self._rx_sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                msg = json.loads(data.decode("utf-8"))
                # target (항상 보관, 적용은 토글에 따름)
                if "target" in msg:
                    tp = u2r_pos(msg["target"]["pos"])
                    tq = u2r_quat(msg["target"]["quat"])
                    self.tgt_unity_p[:] = tp
                    self.tgt_unity_R[:] = quat2mat(tq)
                # boxes (항상 반영)
                obs=[]
                for b in msg.get("boxes", []):
                    obs.append({
                        "pos":  u2r_pos(b["pos"]),
                        "R":    quat2mat(u2r_quat(b["quat"])),
                        "half": np.array([b["size"]["x"], b["size"]["z"], b["size"]["y"]])*0.5
                    })
                if obs:
                    self._obstacles = obs
            except Exception:
                # 파싱 실패는 무시
                pass

    # -------------------- 컨트롤 패널 --------------------
    def _build_controls(self):
        w = QtWidgets.QWidget(self); v = QtWidgets.QVBoxLayout(w)

        # 파일/로봇 정보
        box_info = QtWidgets.QGroupBox("Robot"); f = QtWidgets.QFormLayout(box_info)
        le_path = QtWidgets.QLineEdit(self.urdf_path); le_path.setReadOnly(True)
        nq = getattr(self.pin_robot, "nq", self.pin_robot.model.nq)
        nv = getattr(self.pin_robot, "nv", self.pin_robot.model.nv)
        f.addRow("URDF", le_path)
        f.addRow("Info", QtWidgets.QLabel(f"{len(self.joints)} DoF (scalar only)  |  nq={nq}, nv={nv}"))
        v.addWidget(box_info)

        # Target Source 토글 (라디오 버튼 그룹: 단일 소스 원칙)
        box_src = QtWidgets.QGroupBox("Target Source (Single Source of Truth)")
        gsrc = QtWidgets.QGridLayout(box_src)
        self.rb_src_gui   = QtWidgets.QRadioButton("GUI")
        self.rb_src_unity = QtWidgets.QRadioButton("Unity")
        self.rb_src_unity.setChecked(True)   # 초기: Unity
        # exclusive group
        from PySide6.QtWidgets import QButtonGroup
        bg = QButtonGroup(self); bg.setExclusive(True)
        bg.addButton(self.rb_src_gui); bg.addButton(self.rb_src_unity)
        self.rb_src_gui.toggled.connect(self._on_source_changed)
        gsrc.addWidget(self.rb_src_gui,   0, 0)
        gsrc.addWidget(self.rb_src_unity, 0, 1)
        v.addWidget(box_src)

        # 목표 입력 (GUI 모드에서만 활성)
        box_tgt = QtWidgets.QGroupBox("Target (GUI mode)")
        g = QtWidgets.QGridLayout(box_tgt)
        self.sp_px = QtWidgets.QDoubleSpinBox(); self.sp_py=QtWidgets.QDoubleSpinBox(); self.sp_pz=QtWidgets.QDoubleSpinBox()
        for sp in (self.sp_px,self.sp_py,self.sp_pz):
            sp.setDecimals(4); sp.setRange(-2, 2); sp.setSingleStep(0.01)
        self.sp_px.setValue(self.tgt_gui_p[0]); self.sp_py.setValue(self.tgt_gui_p[1]); self.sp_pz.setValue(self.tgt_gui_p[2])
        g.addWidget(QtWidgets.QLabel("pos x y z [m]"),0,0,1,3)
        g.addWidget(self.sp_px,1,0); g.addWidget(self.sp_py,1,1); g.addWidget(self.sp_pz,1,2)
        self.sp_r = QtWidgets.QDoubleSpinBox(); self.sp_p=QtWidgets.QDoubleSpinBox(); self.sp_y=QtWidgets.QDoubleSpinBox()
        for sp in (self.sp_r,self.sp_p,self.sp_y):
            sp.setDecimals(3); sp.setRange(-180,180); sp.setSingleStep(1.0); sp.setSuffix(" °")
        g.addWidget(QtWidgets.QLabel("rpy [deg]"),2,0,1,3)
        g.addWidget(self.sp_r,3,0); g.addWidget(self.sp_p,3,1); g.addWidget(self.sp_y,3,2)
        v.addWidget(box_tgt)

        # 옵션
        box_opt = QtWidgets.QGroupBox("Options"); h = QtWidgets.QGridLayout(box_opt)
        self.cb_runik    = QtWidgets.QCheckBox("Run IK continuously")
        self.cb_unity_tx = QtWidgets.QCheckBox("Send to Unity (UDP)")
        h.addWidget(self.cb_runik,0,0,1,2)
        h.addWidget(self.cb_unity_tx,1,0)
        v.addWidget(box_opt)

        # 관절 슬라이더들
        box_j = QtWidgets.QGroupBox("Joints"); gl = QtWidgets.QGridLayout(box_j)
        self.sliders=[]; self.spins=[]; self.chkflip=[]
        for row, info in enumerate(self.joints):
            gl.addWidget(QtWidgets.QLabel(f"{info.idx_q:02d} {info.name} ({'R' if info.jtype=='revolute' else 'P'})"), row, 0)
            if info.jtype == "revolute":
                lo_ui, hi_ui = rad2deg(info.lo), rad2deg(info.hi); step = 1.0
            else:
                lo_ui, hi_ui = m2mm(info.lo), m2mm(info.hi); step = 0.1
            s = QtWidgets.QSlider(Qt.Horizontal); s.setRange(0, 10000)
            sp= QtWidgets.QDoubleSpinBox()
            sp.setDecimals(3); sp.setRange(min(lo_ui,hi_ui), max(lo_ui,hi_ui)); sp.setSingleStep(step)
            q0 = float(self.q_ui[info.idx_q])
            sp.setValue(rad2deg(q0) if info.jtype=="revolute" else m2mm(q0))
            def _make_sync(iinfo, slider, spin):
                def _sp_changed(val):
                    if iinfo.jtype=="revolute": self.q_ui[iinfo.idx_q] = deg2rad(float(val))
                    else:                        self.q_ui[iinfo.idx_q] = mm2m(float(val))
                    t = (float(val)-spin.minimum())/(spin.maximum()-spin.minimum()+1e-12)
                    slider.blockSignals(True); slider.setValue(int(t*10000)); slider.blockSignals(False)
                    self._refresh_plot()
                def _sl_changed(v):
                    t = v/10000.0
                    val = spin.minimum()*(1-t)+spin.maximum()*t
                    spin.blockSignals(True); spin.setValue(val); spin.blockSignals(False)
                    _sp_changed(val)
                return _sp_changed, _sl_changed
            sp_slot, sl_slot = _make_sync(info, s, sp)
            sp.valueChanged.connect(sp_slot); s.valueChanged.connect(sl_slot)
            gl.addWidget(sp, row, 1); gl.addWidget(s, row, 2)

            chk = QtWidgets.QCheckBox("flip"); chk.setChecked(False)
            def _make_flip(iinfo, chkbox):
                def _toggled(_):
                    self.sigma[iinfo.idx_q] = -1.0 if chkbox.isChecked() else 1.0
                    if hasattr(self.ik, "set_sigma"): self.ik.set_sigma(self.sigma)
                    self._refresh_plot()
                return _toggled
            chk.toggled.connect(_make_flip(info, chk))
            gl.addWidget(chk, row, 3)
            self.sliders.append(s); self.spins.append(sp); self.chkflip.append(chk)
        v.addWidget(box_j)
        v.addStretch(1)

        # 버튼
        btns = QtWidgets.QHBoxLayout()
        bt_step = QtWidgets.QPushButton("IK Step")
        bt_home = QtWidgets.QPushButton("Reset Mid-range")
        bt_step.clicked.connect(self._ik_step_once)
        bt_home.clicked.connect(self._reset_mid)
        btns.addWidget(bt_step); btns.addWidget(bt_home)
        v.addLayout(btns)

        # 초기 상태 반영(라디오 선택에 따라 GUI 입력 활성/비활성)
        self._update_gui_enablement()
        return w

    # ---- 라디오버튼: 소스 전환 ----
    def _on_source_changed(self, checked: bool):
        # rb_src_gui.toggled 시그널이 온다. True면 GUI가 선택된 것.
        self.use_unity_target = not self.rb_src_gui.isChecked()
        self._update_gui_enablement()
        # 전환 시 즉시 화면/IK에 적용
        self._refresh_plot()

    def _update_gui_enablement(self):
        gui_enabled = (not self.use_unity_target)
        for w in (self.sp_px, self.sp_py, self.sp_pz, self.sp_r, self.sp_p, self.sp_y):
            w.setEnabled(gui_enabled)

    # -------------------- IK/그리기/송신 --------------------
    def _active_target(self):
        if self.use_unity_target:
            return self.tgt_unity_p, self.tgt_unity_R
        else:
            return self.tgt_gui_p, self.tgt_gui_R

    def _ik_step_once(self):
        # GUI 모드일 때만 GUI 스핀박스→타겟 반영
        if not self.use_unity_target:
            self._update_target_from_ui()
        try:
            p,R = self._active_target()
            self.q_ui = self.ik.step_ui(self.q_ui, p.copy(), R.copy(),
                                        obstacles=list(self._obstacles))
            self._refresh_plot()
        except IKError:
            pass

    def _reset_mid(self):
        self.q_ui = 0.5*(self.pin_robot.q_min + self.pin_robot.q_max)
        self._refresh_plot()

    def _update_target_from_ui(self):
        self.tgt_gui_p[:] = [self.sp_px.value(), self.sp_py.value(), self.sp_pz.value()]
        r,p,y = map(deg2rad, [self.sp_r.value(), self.sp_p.value(), self.sp_y.value()])
        Rx = np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
        Ry = np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
        Rz = np.array([[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]])
        self.tgt_gui_R[:] = Rx @ Ry @ Rz

    def _on_tick(self):
        if self.cb_runik.isChecked():
            if not self.use_unity_target:
                self._update_target_from_ui()
            try:
                p,R = self._active_target()
                self.q_ui = self.ik.step_ui(self.q_ui, p.copy(), R.copy(),
                                            obstacles=list(self._obstacles))
            except IKError:
                pass
        self._refresh_plot()

    def _refresh_plot(self):
        q_eff = self.sigma * self.q_ui
        pin.forwardKinematics(self.pin_robot.model, self.pin_robot.data, q_eff)
        pin.updateFramePlacements(self.pin_robot.model, self.pin_robot.data)
        pts=[self.pin_robot.data.oMi[j].translation for j in range(1,self.pin_robot.model.njoints)]
        T_ee = self.pin_robot.fk(q_eff).homogeneous
        pts.append(T_ee[:3,3]); pts=np.asarray(pts)

        # 현재 활성 타겟만 그리기
        p,R = self._active_target()
        self.view.draw(pts, T_ee[:3,3], T_ee[:3,:3], p, R, self._obstacles)

        # Unity 송신 (선택): [ q(n) | ee_x | ee_z | ee_y ]
        if self.cb_unity_tx.isChecked():
            ee = T_ee[:3,3]
            payload = np.concatenate([q_eff, [ee[0], ee[2], ee[1]]]).astype(np.float32)
            self._tx_sock.sendto(payload.tobytes(), (UNITY_IP, TX_PORT))

    def closeEvent(self, e):
        self._stop.set()
        try: self._rx_sock.close()
        except: pass
        try: self._tx_sock.close()
        except: pass
        return super().closeEvent(e)

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    f = "haptic7dof_250809.urdf.xacro" if len(sys.argv)==1 else sys.argv[1]
    win = Main(f); win.show()
    sys.exit(app.exec())
