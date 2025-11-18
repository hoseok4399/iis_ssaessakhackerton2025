#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gui_app_2508090934_fixed.py
- URDF(.xacro) 로봇을 슬라이더로 조작 + (옵션) QP‑IK 추종 + (옵션) Unity UDP 송신
- PySide6 GUI + Matplotlib 3D
- Pinocchio로 FK/Jacobian, OSQP로 QP‑IK
- ★ fix: JointModel.nq/nv는 property (j.nq)이지 method (j.nq())가 아님
"""
import sys, os, math, numpy as np
from dataclasses import dataclass

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt, QTimer

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import pinocchio as pin

from xacro_utils import xacro_to_urdf
from robot_pin   import PinRobot
from qp_ik_2507112333_fixed import IterativeQPIK, IKError  # ← 아래 2) 코드 사용
from utility import mat2quat

try:
    from udp_tx import send_cmd4 as unity_send
    HAS_UNITY = True
except Exception:
    HAS_UNITY = False


# ---------------------------- 유틸 ----------------------------
def rad2deg(x): return x * 180.0 / math.pi
def deg2rad(x): return x * math.pi / 180.0
def m2mm(x):    return x * 1000.0
def mm2m(x):    return x / 1000.0


@dataclass
class JointInfo:
    name: str
    jtype: str       # 'revolute' or 'prismatic'
    idx: int         # index in q-vector
    lo: float        # lower (rad or m)
    hi: float        # upper (rad or m)


def _shortname_of_joint(j):
    """버전 호환: JointModel.shortname() 없으면 pin.shortname(j) 사용."""
    try:
        return j.shortname()
    except AttributeError:
        return pin.shortname(j)  # 자유함수 폴백


# Pinocchio 모델에서 1-DoF 관절만 추출 (순서 = q 인덱스 순서)
def extract_joints(pin_robot: PinRobot) -> list[JointInfo]:
    m = pin_robot.model
    infos = []
    for jid in range(1, m.njoints):
        j = m.joints[jid]
        # ★ fix: nq는 property입니다(호출 X). j.nq() → j.nq
        nq = getattr(j, "nq", None)
        if nq is None:
            # 이 경우는 사실상 없음. 안전망 차원에서만 유지.
            try:
                nq = j.nq()
            except TypeError:
                raise
        if nq != 1:
            continue
        idx  = m.idx_qs[jid]     # property (시작 인덱스)  docs: Model.idx_qs
        name = m.names[jid]
        sn   = _shortname_of_joint(j)
        if sn.startswith("JointModelP") or ("Prismatic" in sn):
            jtype = "prismatic"
        elif sn.startswith("JointModelR") or ("Revolute" in sn):
            jtype = "revolute"
        else:
            # 1-DoF인데 분류 실패시, 일단 revolute로 두고 필요시 조정
            jtype = "revolute"
        infos.append(JointInfo(name=name, jtype=jtype, idx=idx,
                               lo=float(pin_robot.q_min[idx]),
                               hi=float(pin_robot.q_max[idx])))
    # idx 오름차순 정렬
    return sorted(infos, key=lambda x: x.idx)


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

        self.line = None
        self.tgt  = None
        self.ee_axes = []
        self.tgt_axes = []

    def _init_axes(self):
        ax = self.ax
        ax.set_box_aspect([1,1,1])
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_xlim(-0.5,0.5); ax.set_ylim(-0.5,0.5); ax.set_zlim(0.0,0.6)
        ax.grid(True)

    def draw_robot(self, pts: np.ndarray, ee_pos: np.ndarray,
                   ee_R: np.ndarray, tgt_p: np.ndarray|None,
                   tgt_R: np.ndarray|None):
        ax = self.ax
        if self.line is None:
            self.line, = ax.plot(pts[:,0], pts[:,1], pts[:,2], 'C0-o', lw=2)
        else:
            self.line.set_data_3d(pts[:,0], pts[:,1], pts[:,2])

        # EE frame
        for h in self.ee_axes: h.remove()
        self.ee_axes.clear()
        scale = 0.06
        cols=('r','g','b')
        for i in range(3):
            v = ee_R[:,i]*scale
            h = ax.plot([ee_pos[0], ee_pos[0]+v[0]],
                        [ee_pos[1], ee_pos[1]+v[1]],
                        [ee_pos[2], ee_pos[2]+v[2]], cols[i], lw=2)[0]
            self.ee_axes.append(h)

        # target
        if tgt_p is not None:
            if self.tgt is None:
                self.tgt = ax.scatter([tgt_p[0]],[tgt_p[1]],[tgt_p[2]],
                                      s=60, c='r', marker='^')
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

        self.canvas.draw_idle()


# ------------------------- 메인 윈도우 -------------------------
class Main(QtWidgets.QMainWindow):
    def __init__(self, urdf_xacro="haptic.urdf.xacro"):
        super().__init__()
        self.setWindowTitle("URDF Slider GUI (Pinocchio + QP‑IK)")
        self.resize(1200, 720)

        # 상태
        self.urdf_path = xacro_to_urdf(urdf_xacro)  # xacro → urdf
        self.pin_robot = PinRobot(self.urdf_path)
        self.joints    = extract_joints(self.pin_robot)   # 1‑DoF만
        self.nv        = self.pin_robot.nv

        # UI‑공간 변수 q_ui (축반전 반영 전)
        self.q_ui = 0.5*(self.pin_robot.q_min + self.pin_robot.q_max)
        self.q_ui = self.q_ui.astype(float)

        # sigma: 축반전(±1). GUI에서 per‑joint로 조정
        self.sigma = np.ones(self.nv, float)

        # IK
        self.ik = IterativeQPIK(self.pin_robot, dt=0.01, max_vel=2.0,
                                soft_limits=False, slack_weight=1e5)
        self.ik.set_sigma(self.sigma)  # 초기값 등록

        # 목표
        self.tgt_p = np.array([0.30, 0.00, 0.25], float)
        self.tgt_R = np.eye(3)

        # 타이머
        self.timer = QTimer(self); self.timer.setInterval(20)
        self.timer.timeout.connect(self._on_tick)

        # 위젯 레이아웃
        self.view = Mpl3D(self)
        self.ctrl = self._build_controls()

        cw = QtWidgets.QWidget(self)
        lay = QtWidgets.QHBoxLayout(cw); lay.setContentsMargins(6,6,6,6)
        lay.addWidget(self.view, 2)
        lay.addWidget(self.ctrl, 1)
        self.setCentralWidget(cw)

        self.timer.start()
        self._refresh_plot()

    # -------------------- 컨트롤 패널 --------------------
    def _build_controls(self):
        w = QtWidgets.QWidget(self)
        v = QtWidgets.QVBoxLayout(w)

        # 파일/로봇 정보
        box_info = QtWidgets.QGroupBox("Robot")
        f = QtWidgets.QFormLayout(box_info)
        self.le_path = QtWidgets.QLineEdit(self.urdf_path)
        self.le_path.setReadOnly(True)
        f.addRow("URDF", self.le_path)
        self.lb_info = QtWidgets.QLabel(
            f"{len(self.joints)} DoF (1‑DoF only), nv={self.nv}")
        f.addRow("Info", self.lb_info)
        v.addWidget(box_info)

        # 목표 입력
        box_tgt = QtWidgets.QGroupBox("Target (for IK)")
        g = QtWidgets.QGridLayout(box_tgt)
        self.sp_px = QtWidgets.QDoubleSpinBox(); self.sp_py=QtWidgets.QDoubleSpinBox(); self.sp_pz=QtWidgets.QDoubleSpinBox()
        for sp in (self.sp_px,self.sp_py,self.sp_pz):
            sp.setDecimals(4); sp.setRange(-2, 2); sp.setSingleStep(0.01)
        self.sp_px.setValue(self.tgt_p[0]); self.sp_py.setValue(self.tgt_p[1]); self.sp_pz.setValue(self.tgt_p[2])
        g.addWidget(QtWidgets.QLabel("pos x y z [m]"),0,0,1,3)
        g.addWidget(self.sp_px,1,0); g.addWidget(self.sp_py,1,1); g.addWidget(self.sp_pz,1,2)

        self.sp_r = QtWidgets.QDoubleSpinBox(); self.sp_p=QtWidgets.QDoubleSpinBox(); self.sp_y=QtWidgets.QDoubleSpinBox()
        for sp in (self.sp_r,self.sp_p,self.sp_y):
            sp.setDecimals(3); sp.setRange(-180,180); sp.setSingleStep(1.0); sp.setSuffix(" °")
        g.addWidget(QtWidgets.QLabel("rpy [deg]"),2,0,1,3)
        g.addWidget(self.sp_r,3,0); g.addWidget(self.sp_p,3,1); g.addWidget(self.sp_y,3,2)

        v.addWidget(box_tgt)

        # IK/Unity 옵션
        box_opt = QtWidgets.QGroupBox("Options")
        h = QtWidgets.QGridLayout(box_opt)
        self.cb_runik = QtWidgets.QCheckBox("Run IK continuously")
        self.cb_soft  = QtWidgets.QCheckBox("Soft‑limit (QP slack)")
        self.cb_unity = QtWidgets.QCheckBox("Send to Unity (UDP)")
        self.cb_unity.setEnabled(HAS_UNITY)
        h.addWidget(self.cb_runik,0,0,1,2)
        h.addWidget(self.cb_soft,1,0)
        h.addWidget(self.cb_unity,1,1)
        v.addWidget(box_opt)

        # 관절 슬라이더들
        box_j = QtWidgets.QGroupBox("Joints")
        gl = QtWidgets.QGridLayout(box_j)
        self.sliders = []
        self.spins   = []
        self.chkflip = []

        for row, info in enumerate(self.joints):
            lbl = QtWidgets.QLabel(f"{info.idx:02d} {info.name} ({'R' if info.jtype=='revolute' else 'P'})")
            gl.addWidget(lbl, row, 0)

            # 단위/범위: R=deg, P=mm
            if info.jtype == "revolute":
                lo_ui, hi_ui = rad2deg(info.lo), rad2deg(info.hi)
                step = 1.0
            else:
                lo_ui, hi_ui = m2mm(info.lo), m2mm(info.hi)
                step = 0.1

            s = QtWidgets.QSlider(Qt.Horizontal); s.setRange(0, 10000)
            sp= QtWidgets.QDoubleSpinBox()
            sp.setDecimals(3); sp.setRange(min(lo_ui,hi_ui), max(lo_ui,hi_ui)); sp.setSingleStep(step)
            # 초기값 = q_ui (sigma 적용 전)
            q0 = float(self.q_ui[info.idx])
            sp.setValue(rad2deg(q0) if info.jtype=="revolute" else m2mm(q0))

            # 슬라이더-스핀 연동
            def _make_sync(iinfo, slider, spin):
                def _sp_changed(val):
                    if iinfo.jtype=="revolute":
                        self.q_ui[iinfo.idx] = deg2rad(float(val))
                    else:
                        self.q_ui[iinfo.idx] = mm2m(float(val))
                    # slider 위치 스케일링
                    t = (float(val)-spin.minimum())/(spin.maximum()-spin.minimum()+1e-12)
                    slider.blockSignals(True)
                    slider.setValue(int(t*10000))
                    slider.blockSignals(False)
                    self._refresh_plot()
                def _sl_changed(v):
                    t = v/10000.0
                    val = spin.minimum()*(1-t)+spin.maximum()*t
                    spin.blockSignals(True)
                    spin.setValue(val)
                    spin.blockSignals(False)
                    _sp_changed(val)
                return _sp_changed, _sl_changed

            sp_slot, sl_slot = _make_sync(info, s, sp)
            sp.valueChanged.connect(sp_slot)
            s.valueChanged.connect(sl_slot)

            gl.addWidget(sp, row, 1)
            gl.addWidget(s,  row, 2)

            # flip 체크
            chk = QtWidgets.QCheckBox("flip")
            chk.setChecked(False)
            def _make_flip(iinfo, chkbox):
                def _toggled(state):
                    self.sigma[iinfo.idx] = -1.0 if chkbox.isChecked() else 1.0
                    self.ik.set_sigma(self.sigma)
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
        bt_home = QtWidgets.QPushButton("Reset Mid‑range")
        bt_step.clicked.connect(self._ik_step_once)
        bt_home.clicked.connect(self._reset_mid)
        btns.addWidget(bt_step); btns.addWidget(bt_home)
        v.addLayout(btns)

        return w

    # -------------------- IK/그리기/송신 --------------------
    def _ik_step_once(self):
        self._update_target_from_ui()
        try:
            self.q_ui = self.ik.step_ui(self.q_ui, self.tgt_p, self.tgt_R)
            self._refresh_plot()
        except IKError:
            pass

    def _reset_mid(self):
        self.q_ui = 0.5*(self.pin_robot.q_min + self.pin_robot.q_max)
        self._refresh_plot()

    def _update_target_from_ui(self):
        self.tgt_p[:] = [self.sp_px.value(), self.sp_py.value(), self.sp_pz.value()]
        r,p,y = map(deg2rad, [self.sp_r.value(), self.sp_p.value(), self.sp_y.value()])
        Rx = np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
        Ry = np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
        Rz = np.array([[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]])
        self.tgt_R[:] = Rx @ Ry @ Rz

    def _on_tick(self):
        if self.cb_runik.isChecked():
            self._update_target_from_ui()
            self.ik.soft_limits = self.cb_soft.isChecked()
            try:
                self.q_ui = self.ik.step_ui(self.q_ui, self.tgt_p, self.tgt_R)
            except IKError:
                pass
        self._refresh_plot()

    def _refresh_plot(self):
        # q_ui(슬라이더 공간) → q_eff(실 로봇, sigma 적용)
        q_eff = self.sigma * self.q_ui

        pin.forwardKinematics(self.pin_robot.model, self.pin_robot.data, q_eff)
        pin.updateFramePlacements(self.pin_robot.model, self.pin_robot.data)

        pts=[]
        for jid in range(1, self.pin_robot.model.njoints):
            pts.append(self.pin_robot.data.oMi[jid].translation)
        T_ee = self.pin_robot.fk(q_eff).homogeneous
        pts.append(T_ee[:3,3])
        pts = np.asarray(pts)

        self.view.draw_robot(pts, T_ee[:3,3], T_ee[:3,:3], self.tgt_p, self.tgt_R)

        if HAS_UNITY and self.cb_unity.isChecked():
            ee_pos = T_ee[:3,3].astype(np.float32)
            ee_qua = mat2quat(T_ee[:3,:3]).astype(np.float32)  # [w,x,y,z]
            tgt_qua = mat2quat(self.tgt_R).astype(np.float32)
            unity_send(q_eff.astype(np.float32), self.tgt_p.astype(np.float32),
                       ee_pos, tgt_qua, ee_qua)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    f = "haptic7dof_250809.urdf.xacro" if len(sys.argv)==1 else sys.argv[1]
    win = Main(f); win.show()
    sys.exit(app.exec())
