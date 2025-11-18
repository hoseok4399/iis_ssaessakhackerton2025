#!/usr/bin/env python3
# 반복 QP‑IK ― Up‑vector(EE‑z) 정렬 + Collision Avoidance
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
        # 링크별 캡슐 반지름 (URDF 기반으로 설정)
        self.link_radii = {
            1: 0.005,  # link1 radius (m)
            2: 0.01,   # link2 radius
            3: 0.01,   # link3 radius
            4: 0.01,   # link4 radius
            5: 0.01,   # link5 radius
            6: 0.01    # link6 radius
        }
        # End-effector (sphere) 반지름
        self.sphere_radius = 0.01
        # 충돌 회피 안전거리 (m)
        self.safe_distance = 0.01
        # 충돌 회피 soft constraint 게인
        self.kp_avoid = 50.0

    # ────────────────────────────────────────────────
    def _orient_error_up(self, R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
        """EE‑Up(z) 벡터만 정렬하는 3D 축‑각 오차벡터 반환."""
        z_cur = R_cur[:,2]
        z_des = R_des[:,2]
        cross = np.cross(z_cur, z_des)
        norm_c = np.linalg.norm(cross)
        dot    = np.clip(np.dot(z_cur, z_des), -1.0, 1.0)
        if norm_c < 1e-9:  # 거의 평행
            if dot > 0:
                return np.zeros(3)       # 동일 방향
            # 정반대 → 임의의 수직축 선택
            axis = np.cross(z_cur, [1,0,0])
            if np.linalg.norm(axis) < 1e-3:
                axis = np.cross(z_cur, [0,1,0])
            axis /= np.linalg.norm(axis)
            return axis * np.pi
        axis  = cross / norm_c
        angle = np.arctan2(norm_c, dot)
        return axis * angle

    # ────────────────────────────────────────────────
    def _qp_mats(self, q, p_des, R_des, v_cart, obstacles):
        # Forward kinematics & End-effector Jacobian
        pin.forwardKinematics(self.m, self.d, q)
        pin.updateFramePlacements(self.m, self.d)
        J6 = pin.computeFrameJacobian(self.m, self.d, q, self.ee,
                                      pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p_cur = self.d.oMf[self.ee].translation
        R_cur = self.d.oMf[self.ee].rotation

        # Position/orientation error
        e_p = p_des - p_cur
        e_R = self._orient_error_up(R_cur, R_des)

        # Reference end-effector twist (desired linear and angular velocity)
        v_ref = np.hstack((v_cart + self.kp_p * e_p,
                           self.kp_o * e_R))

        # Build QP objective: minimize ||J dq - v_ref||^2 + λ||dq||^2
        nv = self.m.nv
        # Hessian (half form for OSQP, will multiply by 2 later)
        P_mat = J6.T.dot(J6) + self.lam * np.eye(nv)
        q_vec = - J6.T.dot(v_ref)

        # If obstacles present, add collision avoidance soft constraints
        if obstacles:
            # Helper: compute minimum distance between a line segment and an OBB
            def segment_box_distance(p1, p2, box_pos, box_R, half_extents):
                # Transform segment endpoints into box-local coordinates
                R_inv = box_R.T
                p1_local = R_inv.dot(p1 - box_pos)
                p2_local = R_inv.dot(p2 - box_pos)
                seg_vec = p2_local - p1_local
                seg_len = np.linalg.norm(seg_vec)
                seg_dir = seg_vec / (seg_len + 1e-9)
                min_dist = float('inf'); closest_t = 0.0; closest_clamped = None
                # Always consider segment endpoints
                t_candidates = [0.0, 1.0]
                # Add candidates where segment intersects (or extends to) each box face plane
                for axis in range(3):
                    for sign in (-1, 1):
                        if abs(seg_vec[axis]) > 1e-9:
                            t_plane = (sign * half_extents[axis] - p1_local[axis]) / seg_vec[axis]
                            if 0.0 <= t_plane <= 1.0:
                                t_candidates.append(t_plane)
                # Evaluate distance at each candidate t
                for t in t_candidates:
                    point = p1_local + t * seg_vec
                    clamped = np.minimum(np.maximum(point, -half_extents), half_extents)
                    diff = point - clamped
                    dist = np.linalg.norm(diff)
                    if dist < min_dist:
                        min_dist = dist
                        closest_t = t
                        closest_clamped = clamped
                        if dist < 1e-9:
                            # Segment intersects or passes through the box
                            min_dist = 0.0
                            break
                # Compute closest points in world frame
                P_link_local = p1_local + closest_t * seg_vec
                P_box_local = closest_clamped if closest_clamped is not None else P_link_local
                P_link_world = box_pos + box_R.dot(P_link_local)
                P_box_world = box_pos + box_R.dot(P_box_local)
                return min_dist, P_link_world, P_box_world

            # For each link segment between joint i and i+1, compute avoidance cost if too close
            for i in range(1, self.m.njoints - 1):
                p_i = self.d.oMi[i].translation
                # Next joint or end-effector position
                if i+1 < self.m.njoints:
                    p_next = self.d.oMi[i+1].translation
                else:
                    p_next = p_cur
                # Capsule radius for this link
                r = self.link_radii.get(i, 0.0)
                for obs in obstacles:
                    dist, P_link, P_box = segment_box_distance(p_i, p_next, obs["pos"], obs["R"], obs["half"])
                    # Effective distance from link surface to obstacle
                    dist_surface = max(dist - r, 0.0)
                    safe_margin = r + self.safe_distance
                    if dist < safe_margin:
                        # Compute outward normal (from obstacle surface to link)
                        vec = P_link - P_box
                        norm = np.linalg.norm(vec)
                        if norm < 1e-9:
                            # If inside or exactly on surface, pick direction from obstacle center
                            vec = P_link - obs["pos"]
                            norm = np.linalg.norm(vec)
                            if norm < 1e-9:
                                vec = np.array([1.0, 0.0, 0.0]); norm = 1.0
                        n = vec / norm
                        # Desired repulsive velocity (push link outwards)
                        d_err = safe_margin - dist  # penetration amount over safety
                        v_rep = self.kp_avoid * d_err
                        # Compute Jacobian for point P_link on link i
                        J_temp = pin.computeJointJacobian(self.m, self.d, q, i)
                        R_i = self.d.oMi[i].rotation
                        # Split spatial Jacobian into angular (ω) and linear (v) in world frame
                        w_local = J_temp[:3,:]; v_local = J_temp[3:,:]
                        w_world = R_i.dot(w_local); v_world = R_i.dot(v_local)
                        u = P_link - self.d.oMi[i].translation  # vector from joint i to point
                        # Build Jacobian row (a) for velocity of P_link projected on n
                        a = np.zeros(nv)
                        for j in range(nv):
                            vel_point_col = v_world[:,j] + np.cross(w_world[:,j], u)
                            a[j] = n.dot(vel_point_col)
                        # Add quadratic cost (a * dq ≈ v_rep along n)
                        P_mat += np.outer(a, a)
                        q_vec += -v_rep * a

        # End-effector sphere avoidance (distance from EE to obstacles)
        J6_lin = J6[:3, :]  # linear part of end-effector Jacobian
        for obs in (obstacles or []):
            # End-effector position in box local frame
            R_inv = obs["R"].T
            p_local = R_inv.dot(p_cur - obs["pos"])
            clamped = np.minimum(np.maximum(p_local, -obs["half"]), obs["half"])
            diff_local = p_local - clamped
            dist = np.linalg.norm(diff_local)
            if dist < 1e-9:
                diff_world = p_cur - obs["pos"]
                dn = np.linalg.norm(diff_world)
                if dn < 1e-9:
                    diff_world = np.array([1.0, 0.0, 0.0]); dn = 1.0
                n_world = diff_world / dn
            else:
                diff_world = obs["R"].dot(diff_local)
                n_world = diff_world / np.linalg.norm(diff_world)
            safe_margin = self.sphere_radius + self.safe_distance
            if dist < safe_margin:
                d_err = safe_margin - dist
                v_rep = self.kp_avoid * d_err
                # Jacobian row for sphere center in direction n_world
                a = n_world.dot(J6_lin)  # 1xN array
                a = np.array(a).reshape((nv,))
                P_mat += np.outer(a, a)
                q_vec += -v_rep * a

        # Convert to OSQP format (P is symmetric positive semidef.)
        P = sp.triu(2 * P_mat).tocsc()
        qv = 2 * q_vec
        A  = sp.eye(nv, format='csc')
        l  = -np.full(nv, self.max_vel)
        u  =  np.full(nv, self.max_vel)
        return P, qv, A, l, u, e_p, e_R

    # ────────────────────────────────────────────────
    def _solve_once(self, q, mats):
        P, qv, A, l, u, *_ = mats
        if self.prob is None or P.nnz != self.nnzP or A.nnz != self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P, q=qv, A=A, l=l, u=u,
                            warm_start=True, verbose=False)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=qv)
        res = self.prob.solve()
        if res.info.status_val in (osqp.constant('OSQP_PRIMAL_INFEASIBLE'),
                                   osqp.constant('OSQP_DUAL_INFEASIBLE')):
            raise IKError("QP infeasible")
        dq = np.asarray(res.x).flatten()
        return q + dq * self.dt

    # ────────────────────────────────────────────────
    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3), obstacles=None) -> np.ndarray:
        for _ in range(self.max_iter):
            mats = self._qp_mats(q, p_des, R_des, v_cart, obstacles or [])
            P, qv, A, l, u, e_p, e_R = mats
            # Convergence check (position and orientation errors within tolerance)
            if np.linalg.norm(e_p) < self.eps_p and np.linalg.norm(e_R) < self.eps_o:
                break
            q = self._solve_once(q, mats)
        return q
