#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hard‑constraint QP‑IK  (capsule link, sphere EE, AABB obstacle)
 - 모든 링크는 선분+고정반지름 캡슐
 - EE 는 반지름 0.01 m 구
 - 최소 간격 safe_distance  내에서 절대 침투 불가 (하드 제약)
"""
from __future__ import annotations
import math, osqp, numpy as np, scipy.sparse as sp
import xml.etree.ElementTree as ET

# ─────────────────────────────────────────────
class IKError(RuntimeError): pass

# ─────────────────────────────────────────────
class QPIKHard:
    # --------------------------------------------------
    def __init__(self,
                 urdf_path      : str,
                 *,
                 ee_radius      : float = 0.01,
                 link_r_map     : dict[str, float] | None = None,
                 safe_distance  : float = 0.01,
                 kp_p           : float = 80.0,
                 kp_up          : float = 4.0,
                 reg            : float = 1e-4,
                 dt             : float = 0.005,
                 max_vel        : float = 4.0):

        # 기본 파라미터
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_up, self.reg = kp_p, kp_up, reg
        self.safe_dist = safe_distance
        self.ee_r = ee_radius

        # ① URDF 파싱 → joints, link_segments 확보
        self._load_urdf(urdf_path)

        # ② 링크별 반지름
        self.link_r = {seg['link_name']: 0.01 for seg in self.link_segments}
        if link_r_map:
            self.link_r.update(link_r_map)

        # ③ 상태 변수
        self.q         = np.zeros(self.nj)
        self.link_pos  = np.zeros((self.nj + 1, 3))
        self.link_R    = [np.eye(3) for _ in range(self.nj + 1)]
        self.axis_w    = [np.zeros(3) for _ in range(self.nj + 1)]

        # ④ OSQP 캐시
        self.prob = None; self.nnzP = self.nnzA = None

    # --------------------------------------------------
    def _load_urdf(self, path: str):
        root = ET.parse(path).getroot()

        # ― joint 노드 순회
        joints = []
        for j in root.findall('joint'):
            jtype = j.get('type')
            if jtype not in ('revolute', 'continuous', 'prismatic', 'fixed'):
                continue

            # origin xyz / rpy
            org = j.find('origin')
            xyz = [0, 0, 0]; rpy = [0, 0, 0]
            if org is not None:
                xyz = [float(v) for v in org.get('xyz', '0 0 0').split()]
                rpy = [float(v) for v in org.get('rpy', '0 0 0').split()]

            # axis (※ 텍스트가 아니라 속성! → 수정)
            axis_tag = j.find('axis')
            axis_txt = axis_tag.get('xyz', '0 0 1') if axis_tag is not None else '0 0 1'
            axis = [float(v) for v in axis_txt.split()]

            # limits
            limit_tag = j.find('limit')
            lo, hi = -np.inf, np.inf
            if limit_tag is not None:
                lo = float(limit_tag.get('lower', lo))
                hi = float(limit_tag.get('upper', hi))

            joints.append(dict(
                name   = j.get('name'),
                type   = jtype,
                parent = j.find('parent').get('link'),
                child  = j.find('child' ).get('link'),
                xyz=xyz, rpy=rpy, axis=axis, limit=(lo,hi)
            ))

        # ― 부모→자식 체인 순서 정렬
        base = {j['parent'] for j in joints} - {j['child'] for j in joints}
        base_link = base.pop() if base else joints[0]['parent']
        chain = []
        cur = base_link
        while True:
            nxt = [j for j in joints if j['parent'] == cur]
            if not nxt:
                break
            j = nxt[0]; chain.append(j); cur = j['child']
        self.joints = chain
        self.nj = len(chain)

        # ― 링크 세그먼트(조인트 i → i+1) 저장
        self.link_segments = []
        cur = base_link
        for j in self.joints:
            self.link_segments.append(dict(parent=j['parent'],
                                           child=j['child'],
                                           link_name=j['child']))
            cur = j['child']

    # --------------------------------------------------
    @staticmethod
    def _rpy2R(rpy):
        r, p, y = rpy
        c, s = math.cos, math.sin
        return np.array([
            [c(y)*c(p),  c(y)*s(p)*s(r) - s(y)*c(r),  c(y)*s(p)*c(r) + s(y)*s(r)],
            [s(y)*c(p),  s(y)*s(p)*s(r) + c(y)*c(r),  s(y)*s(p)*c(r) - c(y)*s(r)],
            [   -s(p),               c(p)*s(r),               c(p)*c(r)]
        ])

    @staticmethod
    def _axang_R(axis, th):
        a = np.asarray(axis, float)
        a = a / (np.linalg.norm(a) + 1e-9)
        x, y, z = a; c, s = math.cos(th), math.sin(th); C = 1 - c
        return np.array([
            [c + x*x*C,   x*y*C - z*s,  x*z*C + y*s],
            [y*x*C + z*s, c + y*y*C,    y*z*C - x*s],
            [z*x*C - y*s, z*y*C + x*s,  c + z*z*C]
        ])

    # --------------------------------------------------
    def fk(self):
        """모든 링크 위치·회전 계산"""
        self.link_pos[0] = np.zeros(3)
        self.link_R [0] = np.eye(3)
        self.axis_w [0] = np.zeros(3)

        for i, j in enumerate(self.joints, 1):
            Rp = self.link_R[i-1]; pp = self.link_pos[i-1]
            Rorg = self._rpy2R(j['rpy']); porg = np.array(j['xyz'])
            axis_local = np.array(j['axis'], float)
            qv = self.q[i-1]

            # 회전/이동 조합
            if j['type'] in ('revolute', 'continuous'):
                Rjoint = self._axang_R(axis_local, qv)
                Rt = Rp @ Rorg @ Rjoint
            else:                # prismatic / fixed
                Rt = Rp @ Rorg

            pt = pp + Rp @ porg          # origin 이동
            if j['type'] == 'prismatic':
                pt = pt + Rp @ Rorg @ axis_local * qv

            self.link_R[i] = Rt
            self.link_pos[i] = pt
            self.axis_w[i] = Rt @ axis_local / (np.linalg.norm(axis_local) + 1e-9)

        return self.link_pos[-1], self.link_R[-1]

    # --------------------------------------------------
    def _J_pos(self, point: np.ndarray):
        """월드 좌표계 위치 Jacobian (3×N)"""
        N = self.nj
        J = np.zeros((3, N))
        for k in range(1, N+1):
            info = self.joints[k-1]
            a = self.axis_w[k]
            pj = self.link_pos[k]
            if info['type'] in ('revolute', 'continuous'):
                J[:, k-1] = np.cross(a, point - pj)
            elif info['type'] == 'prismatic':
                J[:, k-1] = a
        return J

    # --------------------------------------------------
    def _qp(self, tgt_p, tgt_up, obstacles):
        ee_p, ee_R = self.fk()
        ee_up = ee_R[:, 1]
        e_p  = tgt_p  - ee_p
        e_up = tgt_up - ee_up

        Jp  = self._J_pos(ee_p)
        Jup = self._J_pos(ee_p)          # 근사

        nv = self.nj
        P  = self.reg*np.eye(nv) + self.kp_p*(Jp.T@Jp) + self.kp_up*(Jup.T@Jup)
        q  = - self.kp_p*Jp.T@e_p - self.kp_up*Jup.T@e_up

        # ── 하드(선형) 충돌 제약 A dq ≤ b ───────────────
        Arows = []; bnds = []
        clear = self.safe_dist

        # ① 링크 캡슐(선분)
        for i, seg in enumerate(self.link_segments):
            P0, P1 = self.link_pos[i], self.link_pos[i+1]
            v = P1 - P0; vL2 = np.dot(v, v)
            if vL2 < 1e-12:
                continue
            r = self.link_r[seg['link_name']]

            for (c, half) in obstacles:
                # 최근접점(단순 근사) : 링크 양끝을 박스로 클램프
                def clamp(pt):
                    return np.array([np.clip(pt[0], c[0]-half[0], c[0]+half[0]),
                                     np.clip(pt[1], c[1]-half[1], c[1]+half[1]),
                                     np.clip(pt[2], c[2]-half[2], c[2]+half[2])])
                d_best = 1e9
                for t in (0.0, 1.0, 0.5):
                    Pseg = P0 + v * t
                    Pbox = clamp(Pseg)
                    d = np.linalg.norm(Pseg - Pbox)
                    if d < d_best:
                        d_best = d
                        P_star = Pseg
                        t_best = t
                        n = (Pbox - Pseg) / (d + 1e-9)

                surf_d = d_best - r
                if surf_d >= clear:
                    continue
                # Jacobian at P_star
                JP0 = self._J_pos(P0)
                JP1 = self._J_pos(P1)
                Jps = JP0 * (1 - t_best) + JP1 * t_best
                a = - n @ Jps
                b = surf_d - clear
                Arows.append(a); bnds.append(b)

        # ② EE 구체
        Jp_ee = Jp
        for (c, half) in obstacles:
            pclamp = np.array([np.clip(ee_p[0], c[0]-half[0], c[0]+half[0]),
                               np.clip(ee_p[1], c[1]-half[1], c[1]+half[1]),
                               np.clip(ee_p[2], c[2]-half[2], c[2]+half[2])])
            d = np.linalg.norm(ee_p - pclamp)
            surf_d = d - self.ee_r
            if surf_d >= clear:
                continue
            n = (pclamp - ee_p) / (d + 1e-9)
            a = - n @ Jp_ee
            b = surf_d - clear
            Arows.append(a); bnds.append(b)

        # 스파스 변환
        P = sp.csc_matrix(0.5*(P + P.T))
        q = q.astype(float)
        if Arows:
            A = sp.csc_matrix(np.vstack(Arows))
            l = -np.inf * np.ones(len(bnds))
            u = np.array(bnds)
        else:
            A = sp.csc_matrix((0, nv))
            l = np.array([]); u = np.array([])

        return P, q, A, l, u, e_p, e_up

    # --------------------------------------------------
    def step(self, tgt_p, tgt_up, obstacles):
        P, q, A, l, u, e_p, e_up = self._qp(tgt_p, tgt_up, obstacles)
        # OSQP
        if self.prob is None or P.nnz != self.nnzP or A.nnz != self.nnzA:
            self.prob = osqp.OSQP()
            self.prob.setup(P=P, q=q, A=A, l=l, u=u,
                            verbose=False, warm_start=True)
            self.nnzP, self.nnzA = P.nnz, A.nnz
        else:
            self.prob.update(Px=P.data, q=q, l=l, u=u)

        res = self.prob.solve()
        # infeasible or solver error → 실패 반환
        if res.info.status_val not in (1, 2) or res.x is None:
            raise IKError("QP infeasible")

        dq = res.x
        dq = np.clip(dq, -self.max_vel*self.dt, self.max_vel*self.dt)
        self.q += dq

        # 조인트 한계
        for i, lim in enumerate(j['limit'] for j in self.joints):
            lo, hi = lim
            self.q[i] = np.clip(self.q[i], lo, hi)
        return True
