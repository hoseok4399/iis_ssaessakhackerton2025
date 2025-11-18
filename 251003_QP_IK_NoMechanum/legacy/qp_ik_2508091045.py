#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QP‑IK (Soft‑limit + Sigma axis‑flip)
- End‑effector pos + 'up' orientation tracking
- Optional collision term hook 자리(주석 표시)
- Joint hard/soft limits, joint velocity limit
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

class IterativeQPIK_SoftSigma:
    def __init__(self, robot, *, dt=0.01, max_vel=2.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 soft_limits=True, slack_weight=1e5,
                 sigma=None):
        self.rbt = robot
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")

        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter

        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()

        # sigma: +1/-1 per joint (axis flip)
        self.sigma = np.ones(self.m.nv) if sigma is None else np.asarray(sigma, float)
        assert self.sigma.shape == (self.m.nv,)

        # soft-limit
        self.soft_limits   = bool(soft_limits)
        self.slack_weight  = float(slack_weight)

        # OSQP cache
        self.prob=None; self.nnzP=self.nnzA=None

    # ------------------------------
    def set_sigma(self, sigma):
        self.sigma = np.asarray(sigma, float)
        assert self.sigma.shape == (self.m.nv,)

    @staticmethod
    def _err_up(R_cur, R_des):
        zc, zd = R_cur[:,2], R_des[:,2]
        c = np.cross(zc, zd); nc = np.linalg.norm(c); d = np.clip(zc @ zd, -1., 1.)
        if nc < 1e-9:
            if d > 0: return np.zeros(3)
            # 180deg: 아무 축이나 선택
            axis = np.cross(zc, [1,0,0]); 
            if np.linalg.norm(axis) < 1e-3: axis = np.cross(zc, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        return c / nc * np.arctan2(nc, d)

    # ------------------------------
    def _qp_mats(self, q_ui, p_des, R_des, v_cart, obstacles):
        # UI → 물리 좌표(URDF) 부호 반영
        q = self.sigma * q_ui

        # FK & Jacobian at end-effector (LOCAL_WORLD_ALIGNED)
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)
        v_ref = np.hstack((v_cart + self.kp_p*e_p, self.kp_o*e_R))

        nv = self.m.nv

        # 기본 비용
        Pxx = J6.T @ J6 + self.lam*np.eye(nv)
        qx  = - J6.T @ v_ref

        # (옵션) 장애물 회피 항 추가하려면 여기에서 Pxx,qx 갱신
        # ...

        if not self.soft_limits:
            # 변수: x = dq
            P = sp.triu(2*Pxx).tocsc()
            qv= 2*qx
            # l ≤ dq ≤ u  (joint position & vel)
            l_joint = (self.q_min - q)/self.dt
            u_joint = (self.q_max - q)/self.dt
            l = np.maximum(-self.max_vel, l_joint)
            u = np.minimum( self.max_vel, u_joint)
            A = sp.eye(nv, format='csc')
            return P,qv,A,l,u,e_p,e_R

        # soft-limit: 변수 x = [dq, sL, sU]
        # 비용: ½ dqᵀPxx dq + qxᵀdq + ½ w‖sL‖² + ½ w‖sU‖²
        Z   = sp.csc_matrix((nv, nv))
        Ps  = self.slack_weight * sp.eye(nv, format='csc')
        P   = sp.block_diag((2*Pxx, 2*Ps, 2*Ps)).tocsc()
        qv  = np.hstack((2*qx, np.zeros(nv), np.zeros(nv)))

        # 제약식
        # 1) (joint pos + vel)  l_j - sL ≤ dq ≤ u_j + sU
        l_joint = (self.q_min - q)/self.dt
        u_joint = (self.q_max - q)/self.dt
        l_vel   = -self.max_vel*np.ones(nv)
        u_vel   =  self.max_vel*np.ones(nv)
        l_j = np.maximum(l_joint, l_vel)
        u_j = np.minimum(u_joint, u_vel)

        # 행렬 구성
        # [ I  I  0 ] dq,sL,sU   >= l_j
        # [ I  0 -I ]            <= u_j
        A1 = sp.hstack([sp.eye(nv),  sp.eye(nv),         sp.csc_matrix((nv,nv))])
        A2 = sp.hstack([sp.eye(nv),  sp.csc_matrix((nv,nv)), -sp.eye(nv)])
        A_bounds = sp.vstack([A1, A2]).tocsc()
        l_bounds = np.hstack([l_j, -np.inf*np.ones(nv)])
        u_bounds = np.hstack([ np.inf*np.ones(nv), u_j ])

        # 2) sL ≥ 0, sU ≥ 0
        A_slack = sp.vstack([
            sp.hstack([sp.csc_matrix((nv,nv)),  sp.eye(nv), sp.csc_matrix((nv,nv))]),
            sp.hstack([sp.csc_matrix((nv,nv)),  sp.csc_matrix((nv,nv)), sp.eye(nv)])
        ]).tocsc()
        l_slack = np.zeros(2*nv)
        u_slack =  np.inf*np.ones(2*nv)

        A = sp.vstack([A_bounds, A_slack]).tocsc()
        l = np.hstack([l_bounds, l_slack])
        u = np.hstack([u_bounds, u_slack])

        return P,qv,A,l,u,e_p,e_R

    # ------------------------------
    def _solve_once(self, mats):
        P,qv,A,l,u,*_ = mats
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
        return np.asarray(res.x).flatten()

    # ------------------------------
    def step_ui(self, q_ui, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        """UI 좌표계 관절값(q_ui)을 받아 한 주기 뒤 q_ui 반환 (sigma/soft‑limit 반영)"""
        q_next = q_ui.copy()
        for _ in range(self.max_iter):
            mats = self._qp_mats(q_next, p_des, R_des, v_cart, obstacles or [])
            P,qv,A,l,u,e_p,e_R = mats
            if np.linalg.norm(e_p) < self.eps_p and np.linalg.norm(e_R) < self.eps_o:
                break
            x = self._solve_once(mats)
            nv = self.m.nv
            if self.soft_limits:
                dq = x[:nv]               # dq는 '물리 좌표' 부호
            else:
                dq = x
            # q_phys_next = q_phys + dq*dt,  q_ui_next = sigma ⊙ q_phys_next
            q_next = q_next + self.sigma * dq * self.dt
        return q_next
