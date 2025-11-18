#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qp_ik_2507112333_fixed.py
- Up‑vector(Z) 정렬 + 위치 추종
- 충돌회피(soft) + 하드 속도제한 + (간단) 한계 회피 바이어
- GUI 슬라이더용 sigma(축반전) + step_ui(q_ui, ...) 제공
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, osqp, pinocchio as pin

class IKError(RuntimeError): ...
Arr = np.ndarray

class IterativeQPIK:
    def __init__(self, robot, *, dt=0.01, max_vel=2.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5):
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        self.nq, self.nv = self.m.nq, self.m.nv
        self.idx_qs, self.idx_vs = self.m.idx_qs, self.m.idx_vs
        self.nqs, self.nvs = self.m.nqs, self.m.nvs

        # q-공간 한계 (연속관절 제외)
        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()
        try:
            self.has_lim_q = np.array(self.m.hasConfigurationLimit(), dtype=bool)
        except:
            self.has_lim_q = np.zeros(self.nq, dtype=bool)

        # 기본 파라미터
        self.k_avoid  = 50.0
        self.safe_dist= 0.01
        self.ee_radius= 0.01
        self.link_r   = {1:0.005, 2:0.01, 3:0.01, 4:0.01, 5:0.01, 6:0.01}
        self.k_limit  = 0.6      # joint-limit barrier gain
        self._eps_bar = 1e-6

        self.sigma = np.ones(self.nq, float)  # GUI flip
        self.prob=None; self.nnzP=self.nnzA=None

    def set_sigma(self, sigma: Arr):
        sigma = np.asarray(sigma, float)
        if sigma.shape[0] != self.nq:
            # 허용: nv 길이가 오면 앞쪽 nq만 사용
            sigma = sigma[:self.nq]
        self.sigma = sigma.copy()

    @staticmethod
    def _err_up(Rc: Arr, Rd: Arr) -> Arr:
        zc, zd = Rc[:,2], Rd[:,2]
        c = np.cross(zc, zd); nc = np.linalg.norm(c); d = np.clip(zc @ zd, -1., 1.)
        if nc < 1e-9:
            if d > 0: return np.zeros(3)
            axis = np.cross(zc, [1,0,0]); 
            if np.linalg.norm(axis) < 1e-3: axis = np.cross(zc, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        return c / nc * np.arctan2(nc, d)

    def _lu_dq(self, q: Arr):
        l = np.full(self.nv, -self.max_vel, float)
        u = np.full(self.nv,  self.max_vel, float)
        for jid in range(1, self.m.njoints):
            iv, nv_j = self.idx_vs[jid], self.nvs[jid]
            if nv_j == 0: continue
            iq, nq_j = self.idx_qs[jid], self.nqs[jid]
            if nq_j==1 and iq<self.nq and self.has_lim_q[iq]:
                qi = q[iq]
                l[iv] = max(l[iv], (self.q_min[iq]-qi)/self.dt)
                u[iv] = min(u[iv], (self.q_max[iq]-qi)/self.dt)
        return l,u

    def _add_collision_costs(self, q: Arr, P: Arr, qv: Arr, J6: Arr, p_cur: Arr, obstacles):
        if not obstacles: return P, qv

        def seg_box_dist(p1,p2,c,Rb,half):
            Rinv=Rb.T; p1l=Rinv@(p1-c); p2l=Rinv@(p2-c); v=p2l-p1l
            best_d, best_t, best_clamp=1e9,0.0,p1l
            for t in (0.,0.5,1.):
                pt=p1l+v*t; clamp=np.minimum(np.maximum(pt,-half),half)
                d=np.linalg.norm(pt-clamp)
                if d<best_d: best_d,best_t,best_clamp=d,t,clamp
            Pl=p1l+v*best_t; Pw=c+Rb@Pl; Bw=c+Rb@best_clamp
            return best_d, Pw, Bw

        # 링크 세그먼트
        for jid in range(1, self.m.njoints):
            pA=self.d.oMi[jid].translation
            pB=(self.d.oMi[jid+1].translation if jid+1<self.m.njoints else p_cur)
            r=self.link_r.get(jid,0.0)
            for obs in obstacles:
                d,Pw,Bw=seg_box_dist(pA,pB,obs["pos"],obs["R"],obs["half"])
                margin=r+self.safe_dist
                if d>=margin: continue
                n=(Pw-Bw)/(d+1e-9); d_err=margin-d; v_rep=self.k_avoid*d_err
                JA=pin.computeJointJacobian(self.m,self.d,q,jid)   # LOCAL
                RA=self.d.oMi[jid].rotation
                wa,va = RA@JA[:3,:], RA@JA[3:,:]
                u=Pw-pA
                J_pw=np.zeros((3,self.nv))
                for k in range(self.nv): J_pw[:,k]=va[:,k]+np.cross(wa[:,k],u)
                a=n@J_pw; P+=np.outer(a,a); qv+=-v_rep*a

        # EE 구체
        J_lin=J6[:3,:]
        for obs in obstacles:
            Rinv=obs["R"].T
            p_l=Rinv@(p_cur-obs["pos"])
            clamp=np.minimum(np.maximum(p_l,-obs["half"]),obs["half"])
            diff=p_l-clamp; d=np.linalg.norm(diff)
            margin=self.ee_radius+self.safe_dist
            if d>=margin: continue
            nW=(obs["R"]@diff)/(d+1e-9) if d>1e-9 else np.array([1,0,0])
            d_err=margin-d; v_rep=self.k_avoid*d_err
            a=nW@J_lin; P+=np.outer(a,a); qv+=-v_rep*a
        return P,qv

    def _qp_once(self, q: Arr, p_des: Arr, R_des: Arr, obstacles):
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)
        v_ref = np.hstack((self.kp_p*e_p, self.kp_o*e_R))

        P = J6.T@J6 + self.lam*np.eye(self.nv)
        qv= -J6.T@v_ref

        # 장애물 soft-push
        P,qv = self._add_collision_costs(q, P, qv, J6, p_cur, obstacles)

        # (간단) 한계회피 barrier (nq==1 & 한계 있는 축만)
        for jid in range(1, self.m.njoints):
            iq,nq_j = self.idx_qs[jid], self.nqs[jid]
            iv,nv_j = self.idx_vs[jid], self.nvs[jid]
            if not (nq_j==1 and nv_j>=1 and iq<self.nq and self.has_lim_q[iq]): continue
            rng = self.q_max[iq]-self.q_min[iq]
            if rng<1e-12: continue
            mid = 0.5*(self.q_min[iq]+self.q_max[iq])
            z   = 2.0*(q[iq]-mid)/rng
            grad_q = (4.0*z)/(rng*(1.0-z*z+self._eps_bar))
            qv[iv] += self.k_limit * grad_q * self.dt

        P = sp.triu(2*P).tocsc()
        q_osqp = 2*qv
        A = sp.eye(self.nv, format='csc')
        l,u = self._lu_dq(q)
        return P,q_osqp,A,l,u

    def step_ui(self, q_ui: Arr, p_des: Arr, R_des: Arr, *, obstacles=None) -> Arr:
        """
        q_ui  : GUI 슬라이더 공간 (sigma 적용 전)
        반환값: 다음 q_ui
        """
        # sigma 적용
        q = self.sigma * q_ui
        for _ in range(self.max_iter):
            mats = self._qp_once(q, p_des, R_des, obstacles or [])
            P,qv,A,l,u = mats
            if self.prob is None or P.nnz!=getattr(self,'_nnzP',-1):
                self.prob=osqp.OSQP(); self.prob.setup(P=P,q=qv,A=A,l=l,u=u,warm_start=True,verbose=False)
                self._nnzP=P.nnz; self._nnzA=A.nnz
            else:
                self.prob.update(Px=P.data,q=qv,l=l,u=u)
            res = self.prob.solve()
            if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                       osqp.constant('OSQP_DUAL_INFEASIBLE')):
                raise IKError("QP infeasible")
            dq = np.asarray(res.x).flatten()
            # Pinocchio integrate (nq!=nv 안전)
            q = pin.integrate(self.m, q, dq*self.dt)

        # sigma 되돌려서 q_ui로 반환
        return self.sigma * q
