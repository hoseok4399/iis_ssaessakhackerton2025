#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QP‑IK  ·  Up‑Vector(Z) 정렬  ·  Collision Avoidance
+ Hard Joint‑Limits   (q_min ≤ q ≤ q_max  &  |dq| ≤ max_vel)

- Pinocchio FK/Jacobian 사용
- 충돌 회피는 기존 soft‑constraint(정점‑상자 최소거리) 그대로 유지
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

# ──────────────────────────────────────────────────────────
class IterativeQPIK:
    def __init__(self, robot: pin.robot_wrapper.RobotWrapper,
                 *, dt=0.005, max_vel=4.0,
                 kp_p=80.0, kp_o=4.0, lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 custom_limits: dict[int, tuple[float,float]] | None = None):
        # Pinocchio 모델/데이터
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")

        # 기본 파라미터
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter

        # ── 관절 위치 한계 (URDF → PinRobot 에서 이미 읽어둠)
        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()
        if custom_limits:                         # 사용자가 덮어쓰기
            for idx, (lo, hi) in custom_limits.items():
                self.q_min[idx] = lo
                self.q_max[idx] = hi

        # ── 링크 캡슐 반지름 · EE 구체 반지름
        self.link_radii = {1:0.005, 2:0.01, 3:0.01, 4:0.01, 5:0.01, 6:0.01}
        self.sphere_radius = 0.01
        self.safe_distance = 0.01     # 링크/EE 가 장애물과 최소 1 cm 확보
        self.kp_avoid      = 50.0     # soft‑constraint 게인

        # OSQP 캐시
        self.prob=None; self.nnzP=self.nnzA=None

    # ------------------------------------------------------
    @staticmethod
    def _err_up(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
        """EE Z‑축(Up) 정렬을 위한 3‑D 축‑각 오차."""
        zc, zd = R_cur[:,2], R_des[:,2]
        c = np.cross(zc, zd); nc = np.linalg.norm(c); d = np.clip(zc @ zd, -1., 1.)
        if nc < 1e-9:                        # 거의 평행
            if d > 0: return np.zeros(3)     # 동일
            axis = np.cross(zc, [1,0,0])
            if np.linalg.norm(axis) < 1e-3:
                axis = np.cross(zc, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi              # 180°
        return c / nc * np.arctan2(nc, d)

    # ------------------------------------------------------
    def _qp_mats(self, q, p_des, R_des, v_cart, obstacles):
        # FK & Jacobian
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        # 추적 오차
        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)

        # 참조 twist
        v_ref = np.hstack((v_cart + self.kp_p*e_p,
                           self.kp_o*e_R))

        # ── QP 비용
        nv = self.m.nv
        P_mat = J6.T @ J6 + self.lam * np.eye(nv)
        q_vec = - J6.T @ v_ref

        # ── (기존) 충돌 회피 soft‑constraint -------------------
        if obstacles:
            def seg_box_dist(p1, p2, c, Rb, half):
                # 박스‑로컬로 변환
                Rinv = Rb.T
                p1l = Rinv @ (p1 - c)
                p2l = Rinv @ (p2 - c)
                v = p2l - p1l
                best_d = 1e9; best_t = 0.0; best_clamp = p1l
                for t in (0.,0.5,1.):
                    pt = p1l + v*t
                    clamp = np.minimum(np.maximum(pt, -half), half)
                    d = np.linalg.norm(pt - clamp)
                    if d < best_d:
                        best_d, best_t, best_clamp = d, t, clamp
                Pl = p1l + v*best_t
                Pw = c + Rb @ Pl
                Bw = c + Rb @ best_clamp
                return best_d, Pw, Bw, best_t

            # 링크‑세그먼트
            for i in range(1, self.m.njoints):
                pA = self.d.oMi[i].translation
                pB = self.d.oMi[i+1].translation if i+1 < self.m.njoints else p_cur
                r  = self.link_radii.get(i, 0.0)
                for obs in obstacles:
                    d, Pw, Bw, t = seg_box_dist(pA, pB,
                                                obs["pos"], obs["R"], obs["half"])
                    margin = r + self.safe_distance
                    if d >= margin: continue
                    n = (Pw - Bw) / (d + 1e-9)
                    d_err = margin - d
                    v_rep = self.kp_avoid * d_err
                    # Jacobian at Pw
                    JA = pin.computeJointJacobian(self.m, self.d, q, i)   # 6xN (body)
                    RA = self.d.oMi[i].rotation
                    wa, va = RA @ JA[:3,:], RA @ JA[3:,:]
                    u = Pw - pA
                    J_pw = np.zeros((3,nv))
                    for j in range(nv):
                        J_pw[:,j] = va[:,j] + np.cross(wa[:,j], u)
                    a = n @ J_pw
                    P_mat += np.outer(a, a)
                    q_vec += -v_rep * a

            # EE 구체
            J_lin = J6[:3,:]
            for obs in obstacles:
                Rinv = obs["R"].T
                p_l = Rinv @ (p_cur - obs["pos"])
                clamp = np.minimum(np.maximum(p_l, -obs["half"]), obs["half"])
                diff = p_l - clamp
                d = np.linalg.norm(diff)
                margin = self.sphere_radius + self.safe_distance
                if d >= margin: continue
                n_world = (obs["R"] @ diff) / (d + 1e-9) if d > 1e-9 else np.array([1,0,0])
                d_err = margin - d
                v_rep = self.kp_avoid * d_err
                a = n_world @ J_lin
                P_mat += np.outer(a, a)
                q_vec += -v_rep * a

        # ── OSQP 형식
        P = sp.triu(2 * P_mat).tocsc()
        q_osqp = 2 * q_vec

        # ── Joint‑limit + 속도 제한  l ≤ dq ≤ u --------------
        l_joint = (self.q_min - q) / self.dt
        u_joint = (self.q_max - q) / self.dt
        l = np.maximum(-self.max_vel, l_joint)
        u = np.minimum( self.max_vel, u_joint)
        A = sp.eye(nv, format='csc')

        return P, q_osqp, A, l, u, e_p, e_R

    # ------------------------------------------------------
    def _solve_once(self, q, mats):
        P,qv,A,l,u,*_ = mats
        # OSQP 설정/업데이트
        if self.prob is None or P.nnz != self.nnzP or A.nnz != self.nnzA:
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
        dq = np.asarray(res.x).flatten()
        return q + dq*self.dt

    # ------------------------------------------------------
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        """외부에서 현재 q를 넣으면, 한 주기 뒤 q 반환"""
        for _ in range(self.max_iter):
            mats = self._qp_mats(q, p_des, R_des, v_cart, obstacles or [])
            P,qv,A,l,u,e_p,e_R = mats
            if np.linalg.norm(e_p) < self.eps_p and np.linalg.norm(e_R) < self.eps_o:
                break
            q = self._solve_once(q, mats)
        return q
