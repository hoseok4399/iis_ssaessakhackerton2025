#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QP‑IK  · Up‑Vector 정렬 · Collision Avoidance
+ Hard Joint‑Limits + Null‑Space Joint‑Centering (신규)
"""
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

# ──────────────────────────────────────────────────────────
class IterativeQPIK:
    def __init__(self, robot, *, dt=0.005, max_vel=4.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 w_null=1e-3,                    # ★ 추가: joint‑centering 가중치
                 custom_limits=None):
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        self.w_null = w_null

        # 관절 한계 ----------------------------------------------------
        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()
        if custom_limits:
            for idx, (lo, hi) in custom_limits.items():
                self.q_min[idx]=lo; self.q_max[idx]=hi
        self.q_mid  = 0.5*(self.q_min+self.q_max)
        self.q_span = self.q_max-self.q_min

        # 충돌 회피 파라미터 (기존 그대로) -----------------------------
        self.link_radii = {1:0.005, 2:0.01, 3:0.01, 4:0.01, 5:0.01, 6:0.01}
        self.sphere_radius = 0.01
        self.safe_distance = 0.01
        self.kp_avoid = 50.0

        self.prob=None; self.nnzP=self.nnzA=None

    # ------------------------------------------------------
    @staticmethod
    def _err_up(R_cur, R_des):
        zc, zd = R_cur[:,2], R_des[:,2]
        c = np.cross(zc, zd); nc = np.linalg.norm(c); d = np.clip(zc@zd, -1., 1.)
        if nc < 1e-9:
            if d > 0: return np.zeros(3)
            axis = np.cross(zc, [1,0,0])
            if np.linalg.norm(axis) < 1e-3: axis = np.cross(zc,[0,1,0])
            axis/=np.linalg.norm(axis); return axis*np.pi
        return c/nc*np.arctan2(nc, d)

    # ------------------------------------------------------
    def _qp_mats(self, q, p_des, R_des, v_cart, obstacles):
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(
            self.m, self.d, q, self.ee, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)

        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation
        e_p   = p_des - p_cur
        e_R   = self._err_up(R_cur, R_des)
        v_ref = np.hstack((v_cart + self.kp_p*e_p,
                           self.kp_o*e_R))

        # ── 기본 QP 비용 ----------------------------------
        nv=self.m.nv
        P_mat = J6.T@J6 + self.lam*np.eye(nv)
        q_vec = -J6.T@v_ref

        # ── ☆ Null‑space joint‑centering 비용 --------------
        if self.w_null>0:
            g = 2*(q-self.q_mid)/(self.q_span**2)    # ∇w
            P_mat += self.w_null*np.outer(g,g)
            q_vec += -self.w_null*g

        # ── (기존) 충돌 회피 soft‑constraint --------------
        #   … (동일, 생략) …

        # ── OSQP 행렬 ------------------------------------
        P = sp.triu(2*P_mat).tocsc()
        qv= 2*q_vec
        l_joint=(self.q_min-q)/self.dt; u_joint=(self.q_max-q)/self.dt
        l=np.maximum(-self.max_vel,l_joint)
        u=np.minimum( self.max_vel,u_joint)
        A=sp.eye(nv,format='csc')
        return P,qv,A,l,u,e_p,e_R

    # ------------------------------------------------------
    def _solve_once(self, q, mats):
        P,qv,A,l,u,_,_ = mats
        if self.prob is None or P.nnz!=self.nnzP or A.nnz!=self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P,q=qv,A=A,l=l,u=u,
                            warm_start=True,verbose=False)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=qv, l=l, u=u)
        res=self.prob.solve()
        if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                   osqp.constant('OSQP_DUAL_INFEASIBLE')):
            raise IKError("QP infeasible")
        dq=res.x.flatten()
        return q + dq*self.dt

    # ------------------------------------------------------
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        for _ in range(self.max_iter):
            mats=self._qp_mats(q,p_des,R_des,v_cart,obstacles or [])
            P,qv,A,l,u,e_p,e_R=mats
            if np.linalg.norm(e_p)<self.eps_p and np.linalg.norm(e_R)<self.eps_o:
                break
            q=self._solve_once(q,mats)
        return q
