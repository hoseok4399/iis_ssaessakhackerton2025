#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qp_ik_2507112333_smooth.py
- 기본 QP-IK에 '해 변화율(Δdq)' 페널티 추가: 0.5*w_smooth*||dq - dq_prev||^2
  => 빠른 응답은 유지하면서 해의 프레임-간 진동(채터링)을 억제
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

class IterativeQPIK:
    def __init__(self, robot,
                 *, dt=0.005, max_vel=3.0,
                 kp_p=60.0, kp_o=3.0, lam=5e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 custom_limits: dict[int, tuple[float,float]] | None = None,
                 soft_limits: bool = False, slack_weight: float = 1e5,
                 w_smooth: float = 0.0):
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")

        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter

        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()
        if custom_limits:
            for idx, (lo, hi) in custom_limits.items():
                self.q_min[idx] = lo; self.q_max[idx] = hi

        self.sigma = np.ones(self.m.nv, float)

        # (옵션) 충돌 파라미터 자리(미사용)
        self.link_radii = {1:0.005, 2:0.01, 3:0.01, 4:0.01, 5:0.01, 6:0.01}
        self.sphere_radius = 0.01
        self.safe_distance = 0.01
        self.kp_avoid = 50.0

        self.soft_limits = soft_limits
        self.slack_weight = slack_weight

        # ---- 새로 추가: 해 변화율(Δdq) 페널티 ----
        self.w_smooth = float(w_smooth)
        self.dq_prev = np.zeros(self.m.nv)

        self.prob=None; self.nnzP=self.nnzA=None

    def set_sigma(self, sigma: np.ndarray):
        assert sigma.shape[0] == self.m.nv
        self.sigma = sigma.astype(float).copy()

    @staticmethod
    def _err_up(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
        zc, zd = R_cur[:,2], R_des[:,2]
        c = np.cross(zc, zd); nc = np.linalg.norm(c); d = np.clip(zc @ zd, -1., 1.)
        if nc < 1e-9:
            if d > 0: return np.zeros(3)
            axis = np.cross(zc, [1,0,0])
            if np.linalg.norm(axis) < 1e-3: axis = np.cross(zc, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        return c / nc * np.arctan2(nc, d)

    def _qp_mats(self, q_eff, p_des, R_des, v_cart, obstacles):
        pin.forwardKinematics(self.m, self.d, q_eff)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q_eff, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)
        v_ref = np.hstack((v_cart + self.kp_p*e_p, self.kp_o*e_R))

        nv = self.m.nv
        # ---- 목적함수: (J dq - v_ref)^2 + lam||dq||^2 + w_smooth||dq - dq_prev||^2
        P_mat = J6.T @ J6 + (self.lam + self.w_smooth) * np.eye(nv)
        q_vec = - J6.T @ v_ref - self.w_smooth * self.dq_prev

        # 관절속도 제한(하드)
        l_joint = (self.q_min - q_eff) / self.dt
        u_joint = (self.q_max - q_eff) / self.dt
        l = np.maximum(-self.max_vel, l_joint)
        u = np.minimum( self.max_vel, u_joint)

        if not self.soft_limits:
            P = sp.triu(2 * P_mat).tocsc()
            q_osqp = 2 * q_vec
            A = sp.eye(nv, format='csc')
            return dict(P=P, q=q_osqp, A=A, l=l, u=u, nv=nv, soft=False,
                        e_p=e_p, e_R=e_R)
        else:
            rho = self.slack_weight
            N = nv + 2*nv
            P_top = sp.triu(2 * P_mat).tocsc()
            P_slk = sp.eye(2*nv, format='csc') * (2*rho)
            P = sp.block_diag([P_top, P_slk], format='csc')
            q_osqp = np.concatenate([2*q_vec, np.zeros(2*nv)])

            I = sp.eye(nv, format='csc')
            Z = sp.csc_matrix((nv, nv))
            A1 = sp.hstack([I, -I, Z], format='csc')  # dq - s_lo >= l
            A2 = sp.hstack([I,  Z,  I], format='csc')  # dq + s_hi <= u
            A3 = sp.hstack([Z,  I,  Z], format='csc')  # s_lo >= 0
            A4 = sp.hstack([Z,  Z,  I], format='csc')  # s_hi >= 0
            A  = sp.vstack([A1, A2, A3, A4], format='csc')

            l_vec = np.concatenate([ l, -np.inf*np.ones(nv), np.zeros(nv), np.zeros(nv)])
            u_vec = np.concatenate([ np.inf*np.ones(nv),  u, np.inf*np.ones(nv), np.inf*np.ones(nv)])

            return dict(P=P, q=q_osqp, A=A, l=l_vec, u=u_vec, nv=N, soft=True,
                        e_p=e_p, e_R=e_R)

    def _solve_once(self, mats):
        P,qv,A,l,u = mats['P'], mats['q'], mats['A'], mats['l'], mats['u']
        if self.prob is None or P.nnz != self.nnzP or A.nnz != self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P, q=qv, A=A, l=l, u=u, warm_start=True, verbose=False)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=qv, l=l, u=u)
        res = self.prob.solve()
        if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                   osqp.constant('OSQP_DUAL_INFEASIBLE')):
            raise IKError("QP infeasible")
        x = np.asarray(res.x).flatten()
        dq = x[:self.m.nv]
        return dq

    def step_ui(self, q_ui, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        q_ui = q_ui.copy()
        q_eff = self.sigma * q_ui
        last_dq = np.zeros(self.m.nv)
        for _ in range(self.max_iter):
            mats = self._qp_mats(q_eff, p_des, R_des, v_cart, obstacles or [])
            if np.linalg.norm(mats['e_p']) < self.eps_p and np.linalg.norm(mats['e_R']) < self.eps_o:
                break
            dq = self._solve_once(mats)
            q_eff = q_eff + dq*self.dt
            last_dq = dq
        # 다음 호출을 위한 dq_prev 갱신(프레임 간 매끄럽게)
        if self.w_smooth > 0.0:
            self.dq_prev = last_dq
        q_ui = self.sigma * q_eff
        return q_ui

    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        return self.step_ui(q, p_des, R_des, v_cart=v_cart, obstacles=obstacles)
