#!/usr/bin/env python3
# 반복 QP‑IK ― Up‑vector(EE‑z)만 정렬
# -----------------------------------
from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): pass

class IterativeQPIK:
    def __init__(self, robot: pin.robot_wrapper.RobotWrapper,
                 *, dt=0.005, max_vel=4.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5):
        self.m, self.d = robot.model, robot.data
        self.ee  = self.m.getFrameId("end_effector")
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        # OSQP 캐시
        self.prob = None;  self.nnzP = self.nnzA = None

    # ────────────────────────────────────────────────
    def _orient_error_up(self, R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
        """EE‑Up(z) 벡터만 정렬하는 3D 축‑각 오차벡터 반환."""
        z_cur = R_cur[:,2]
        z_des = R_des[:,2]
        cross = np.cross(z_cur, z_des)
        norm_c = np.linalg.norm(cross)
        dot    = np.clip(np.dot(z_cur, z_des), -1.0, 1.0)
        if norm_c < 1e-9:                     # 거의 평행(같거나 반대)
            if dot > 0:                       # 동일
                return np.zeros(3)
            # 정반대 → 임의 수직축
            axis = np.cross(z_cur, [1,0,0])
            if np.linalg.norm(axis) < 1e-3:
                axis = np.cross(z_cur, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        axis  = cross / norm_c
        angle = np.arctan2(norm_c, dot)
        return axis * angle

    # ────────────────────────────────────────────────
    def _qp_mats(self, q, p_des, R_des, v_cart):
        # FK & Jacobian
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        # 오차
        e_p = p_des - p_cur
        e_R = self._orient_error_up(R_cur, R_des)

        # 참조 twist (선속 + 각속)
        v_ref = np.hstack((v_cart + self.kp_p*e_p,
                           self.kp_o*e_R))

        # QP (min ||J dq - v_ref||^2 + λ||dq||^2)
        P = sp.triu(2*(J6.T@J6 + self.lam*np.eye(self.m.nv))).tocsc()
        qv = -2*J6.T@v_ref
        A  = sp.eye(self.m.nv, format='csc')
        l  = -np.full(self.m.nv, self.max_vel)
        u  =  np.full(self.m.nv, self.max_vel)
        return P, qv, A, l, u, e_p, e_R

    # ────────────────────────────────────────────────
    def _solve_once(self, q, mats):
        P,qv,A,l,u,*_ = mats
        if self.prob is None or P.nnz!=self.nnzP or A.nnz!=self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P,q=qv,A=A,l=l,u=u,
                            warm_start=True, verbose=False)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=qv)
        res = self.prob.solve()
        if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                   osqp.constant('OSQP_DUAL_INFEASIBLE')):
            raise IKError("QP infeasible")
        dq = np.asarray(res.x).flatten()
        return q + dq*self.dt

    # ────────────────────────────────────────────────
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3)) -> np.ndarray:
        for _ in range(self.max_iter):
            mats = self._qp_mats(q, p_des, R_des, v_cart)
            P,qv,A,l,u, e_p,e_R = mats
            if np.linalg.norm(e_p) < self.eps_p and np.linalg.norm(e_R) < self.eps_o:
                break
            q = self._solve_once(q, mats)
        return q
