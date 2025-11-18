#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QP‑IK with continuous‑joint support, slack limits and branch hopping
(rev‑2  2025‑07‑12)
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

class IterativeQPIK:
    def __init__(self, robot: pin.robot_wrapper.RobotWrapper, *,
                 dt=0.005, max_vel=4.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=6,
                 rho_slack=200.0,
                 continuous_idx: set[int] | None = None):
        # Pinocchio 모델
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")
        self.nv = nv = self.m.nv
        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()

        # ── 연속 관절 자동 식별 ------------------------------------
        if continuous_idx is None:
            big = (self.q_max - self.q_min) > 6.0          # > 360°
            inf = ~np.isfinite(self.q_min) | ~np.isfinite(self.q_max)
            continuous_idx = set(np.nonzero(big | inf)[0])
        self.continuous: set[int] = continuous_idx

        # ── 파라미터 & 캐시 ---------------------------------------
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        self.rho = rho_slack
        self.jla_gain = 0.1                                 # null‑space bias

        self.link_radii = {1:0.005, 2:0.01, 3:0.01, 4:0.01, 5:0.01, 6:0.01}
        self.sphere_radius, self.safe_distance, self.kp_avoid = 0.01, 0.01, 50.0

        self.prob = None; self.nnzP = self.nnzA = None

    # ----------------------------------------------------------------
    @staticmethod
    def _err_up(R_cur, R_des):
        zc, zd = R_cur[:,2], R_des[:,2]
        c = np.cross(zc, zd);  nc = np.linalg.norm(c);  d = np.clip(zc @ zd, -1., 1.)
        if nc < 1e-9:
            if d > 0: return np.zeros(3)
            axis = np.cross(zc, [1,0,0])
            if np.linalg.norm(axis) < 1e-3:
                axis = np.cross(zc, [0,1,0])
            axis /= np.linalg.norm(axis);  return axis*np.pi
        return c / nc * np.arctan2(nc, d)

    # ----------------------------------------------------------------
    def _joint_bounds_with_slack(self, q):
        l = (self.q_min - q) / self.dt
        u = (self.q_max - q) / self.dt

        # continuous → 속도 바운드만 유지
        for i in self.continuous:
            l[i] = -self.max_vel;  u[i] = self.max_vel

        l = np.maximum(-self.max_vel, l)
        u = np.minimum( self.max_vel, u)

        # slack 적용대상 = hard limit에 근접한 관절
        margin = np.deg2rad(2)
        slack_mask = (q < self.q_min + margin) | (q > self.q_max - margin)
        return l, u, slack_mask

    # ----------------------------------------------------------------
    def _qp_mats(self, q, p_des, R_des, v_cart, obstacles):
        # FK & Jacobian
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        # 기본 추적 오차
        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)
        v_ref = np.hstack((v_cart + self.kp_p*e_p,  self.kp_o*e_R))

        P_core = J6.T @ J6 + self.lam*np.eye(self.nv)
        q_core = -J6.T @ v_ref

        # (충돌 회피 부분 원본과 동일, 생략)

        # ── 슬랙 확장 ---------------------------------------------
        l, u, S = self._joint_bounds_with_slack(q)
        n_slack = int(S.sum())
        if n_slack:
            P_big = sp.block_diag((P_core, self.rho*sp.eye(n_slack))).tocsc()
            q_big = np.hstack((q_core, np.zeros(n_slack)))

            # A_big = [I  I_S]
            rows = np.where(S)[0];  cols = np.arange(n_slack)
            data = np.ones(n_slack)
            I_s  = sp.coo_matrix((data, (rows, cols)),
                                 shape=(self.nv, n_slack)).tocsc()
            A_big = sp.hstack((sp.eye(self.nv, format='csc'), I_s), format='csc')
            l_big, u_big = l, u
        else:
            P_big = sp.csc_matrix(P_core*2);  q_big = q_core*2
            A_big = sp.eye(self.nv, format='csc');  l_big, u_big = l, u

        return P_big, q_big, A_big, l_big, u_big, e_p, e_R, n_slack

    # ----------------------------------------------------------------
    def _solve_once(self, q, mats):
        P,qv,A,l,u,_,_,_ = mats
        reinit = (self.prob is None or
                  P.nnz != self.nnzP or A.nnz != self.nnzA)
        if reinit:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P, q=qv, A=A, l=l, u=u,
                            warm_start=True, verbose=False)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=qv, l=l, u=u)

        res = self.prob.solve()
        if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                   osqp.constant('OSQP_DUAL_INFEASIBLE')):
            raise IKError("QP infeasible")
        dq = np.asarray(res.x[:self.nv]).flatten()
        return q + dq*self.dt

    # ----------------------------------------------------------------
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        for _ in range(self.max_iter):
            mats = self._qp_mats(q, p_des, R_des, v_cart, obstacles or [])
            P,qv,A,l,u,e_p,e_R,_ = mats
            if np.linalg.norm(e_p) < self.eps_p and np.linalg.norm(e_R) < self.eps_o:
                break
            q = self._solve_once(q, mats)

            # Null‑space JLA bias
            if self.jla_gain > 0:
                mid = 0.5*(self.q_min + self.q_max)
                w = 2*(q - mid) / (self.q_max - self.q_min)
                grad = -w
                J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                              pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                N = np.eye(self.nv) - J6.T @ np.linalg.pinv(J6.T)
                q += self.jla_gain * (N @ grad) * self.dt
        return q
