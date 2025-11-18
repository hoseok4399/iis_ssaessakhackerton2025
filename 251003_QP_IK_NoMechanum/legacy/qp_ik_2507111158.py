#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QP‑IK  +  Up‑Vector(Z)  +  Collision‑Avoid
+ Hard Joint‑Limit with periodic wrap‑around & slack

(1) periodic_joints : 주기 관절(2π) 번호 지정 → 한계 상자를 ±2π 평행이동하여
    가장 가까운 상자로 사용
(2) slack 변수 s ≥ 0  :   l − s ≤ dq ≤ u + s  ,  비용에 ½ w_s‖s‖² 추가
"""

from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

# --------------------------------------------------------------
class IterativeQPIK:
    def __init__(self, robot: pin.robot_wrapper.RobotWrapper,
                 *, dt=0.005, max_vel=4.0,
                 kp_p=80., kp_o=4., lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 custom_limits: dict[int, tuple[float, float]] | None = None,
                 periodic_joints: tuple[int, ...] = (1, 2, 3, 4, 5),
                 w_slack: float = 1000.0):

        # pinocchio
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")

        # gains / timing
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        self.w_slack = w_slack

        # joint limits
        self.q_min = robot.q_min.copy()
        self.q_max = robot.q_max.copy()
        if custom_limits:
            for idx, (lo, hi) in custom_limits.items():
                self.q_min[idx] = lo
                self.q_max[idx] = hi
        self.periodic = set(periodic_joints)

        # collision parameters (기존 값)
        self.link_radii = {1: 0.005, 2: 0.01, 3: 0.01, 4: 0.01, 5: 0.01, 6: 0.01}
        self.sphere_radius = 0.01
        self.safe_distance = 0.01
        self.kp_avoid = 50.0

        # OSQP cache
        self.prob = None
        self.nnzP = self.nnzA = None

    # ----------------------------------------------------------
    @staticmethod
    def _err_up(Rc: np.ndarray, Rd: np.ndarray) -> np.ndarray:
        zc, zd = Rc[:, 2], Rd[:, 2]
        cross = np.cross(zc, zd)
        nc = np.linalg.norm(cross)
        dot = np.clip(zc @ zd, -1.0, 1.0)
        if nc < 1e-9:
            if dot > 0:
                return np.zeros(3)
            # 정반대
            axis = np.cross(zc, [1, 0, 0])
            if np.linalg.norm(axis) < 1e-3:
                axis = np.cross(zc, [0, 1, 0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        return cross / nc * np.arctan2(nc, dot)

    # ----------------------------------------------------------
    def _segment_box_distance(self, p1, p2, c, Rb, half):
        """세그먼트(p1‑p2)와 회전된 AABB 최소 거리·최근접점"""
        Rinv = Rb.T
        p1l = Rinv @ (p1 - c)
        p2l = Rinv @ (p2 - c)
        v = p2l - p1l
        best_d = 1e9; best_t = 0.0; best_clamp = p1l
        for t in (0.0, 0.5, 1.0):
            pt = p1l + v * t
            clamp = np.minimum(np.maximum(pt, -half), half)
            d = np.linalg.norm(pt - clamp)
            if d < best_d:
                best_d, best_t, best_clamp = d, t, clamp
        Pl = p1l + v * best_t
        Pw = c + Rb @ Pl
        Bw = c + Rb @ best_clamp
        return best_d, Pw, Bw, best_t

    # ----------------------------------------------------------
    def _build_qp(self, q, p_des, R_des, v_cart, obstacles):
        # FK & Jacobian
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation
        e_p = p_des - p_cur
        e_R = self._err_up(R_cur, R_des)
        v_ref = np.hstack((v_cart + self.kp_p * e_p,
                           self.kp_o * e_R))

        nv = self.m.nv
        P_core = J6.T @ J6 + self.lam * np.eye(nv)
        q_core = - J6.T @ v_ref

        # ---------- collision soft‑cost ----------
        if obstacles:
            for i in range(1, self.m.njoints):
                pA = self.d.oMi[i].translation
                pB = (self.d.oMi[i + 1].translation
                      if i + 1 < self.m.njoints else p_cur)
                r = self.link_radii.get(i, 0.0)
                for obs in obstacles:
                    d, Pw, Bw, t = self._segment_box_distance(
                        pA, pB, obs["pos"], obs["R"], obs["half"])
                    margin = r + self.safe_distance
                    if d >= margin:
                        continue
                    n = (Pw - Bw) / (d + 1e-9)
                    d_err = margin - d
                    v_rep = self.kp_avoid * d_err
                    JA = pin.computeJointJacobian(self.m, self.d, q, i)
                    RA = self.d.oMi[i].rotation
                    wa, va = RA @ JA[:3, :], RA @ JA[3:, :]
                    u = Pw - pA
                    J_pw = np.empty((3, nv))
                    for j in range(nv):
                        J_pw[:, j] = va[:, j] + np.cross(wa[:, j], u)
                    a = n @ J_pw
                    P_core += np.outer(a, a)
                    q_core += -v_rep * a

            # EE sphere
            J_lin = J6[:3, :]
            for obs in obstacles:
                Rinv = obs["R"].T
                p_l = Rinv @ (p_cur - obs["pos"])
                clamp = np.minimum(np.maximum(p_l, -obs["half"]), obs["half"])
                diff = p_l - clamp
                d = np.linalg.norm(diff)
                margin = self.sphere_radius + self.safe_distance
                if d >= margin:
                    continue
                n_world = (obs["R"] @ diff) / (d + 1e-9) if d > 1e-9 else np.array([1, 0, 0])
                d_err = margin - d
                v_rep = self.kp_avoid * d_err
                a = n_world @ J_lin
                P_core += np.outer(a, a)
                q_core += -v_rep * a

        # ---------- joint limit with wrap ----------
        l = np.empty(nv); u = np.empty(nv)
        TWO_PI = 2.0 * np.pi
        for i in range(nv):
            lo, hi = self.q_min[i], self.q_max[i]
            if i in self.periodic:
                offs = np.round((q[i] - lo) / TWO_PI)
                lo += offs * TWO_PI
                hi += offs * TWO_PI
            l[i] = max(-self.max_vel, (lo - q[i]) / self.dt)
            u[i] = min( self.max_vel, (hi - q[i]) / self.dt)

        # ---------- slack 변수 추가 ----------
        # decision var  x = [dq; s]   (|s| = nv,  s ≥ 0)
        P = sp.block_diag((sp.csc_matrix(2 * P_core),
                           self.w_slack * sp.eye(nv))).tocsc()
        q_vec = np.hstack((2 * q_core, np.zeros(nv)))

        A = sp.hstack((sp.eye(nv),  sp.eye(nv))).tocsc()
        l_box = l
        u_box = u

        return P, q_vec, A, l_box, u_box

    # ----------------------------------------------------------
    def _solve_osqp(self, P, q, A, l, u):
        if self.prob is None or P.nnz != self.nnzP or A.nnz != self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P, q=q, A=A, l=l, u=u,
                            verbose=False, warm_start=True)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=q, l=l, u=u)
        res = self.prob.solve()
        if res.info.status_val not in (1, 2) or res.x is None:
            raise IKError("QP infeasible")
        return res.x[:self.m.nv]          # dq part

    # ----------------------------------------------------------
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None):
        for _ in range(self.max_iter):
            P, qv, A, l_box, u_box = self._build_qp(
                q, p_des, R_des, v_cart, obstacles or [])
            dq = self._solve_osqp(P, qv, A, l_box, u_box)
            q  = q + dq * self.dt

        # wrap 결과를 기본 구간으로 정리
        for i in self.periodic:
            rng = 2.0 * np.pi
            q[i] = (q[i] - self.q_min[i]) % rng + self.q_min[i]
            if q[i] > self.q_max[i]:
                q[i] -= rng
        return q
