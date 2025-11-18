#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qp_ik_wrapseed.py – multi‑seed wrap‑around helper
(추가) **ik_kwargs** 로 IterativeQPIK 매개변수 전달
"""
import itertools, numpy as np
from qp_ik_2507112333 import IterativeQPIK, IKError

class MultiSeedQPIK:
    def __init__(self, robot, *, wrap_indices=None, n_wrap=1, ik_kwargs=None, **base_kw):
        # ↱ 새 매개변수 ↩
        self.core = IterativeQPIK(robot, **(ik_kwargs or {}), **base_kw)
        self.wrap_indices = list(wrap_indices or []); self.n_wrap = int(n_wrap)
        if self.wrap_indices:
            self.core.q_min[self.wrap_indices] = -np.inf
            self.core.q_max[self.wrap_indices] =  np.inf

    def _enumerate_seeds(self, q):
        if not self.wrap_indices: yield q; return
        for combo in itertools.product(range(-self.n_wrap, self.n_wrap+1),
                                       repeat=len(self.wrap_indices)):
            q_seed = q.copy()
            for idx,k in zip(self.wrap_indices, combo):
                q_seed[idx] += k*2*np.pi
            yield q_seed

    def _within_limits(self, q):
        f_lo = np.isfinite(self.core.q_min); f_hi = np.isfinite(self.core.q_max)
        return (q[f_lo] >= self.core.q_min[f_lo]).all() and \
               (q[f_hi] <= self.core.q_max[f_hi]).all()

    def step(self, q, p_des, R_des, *, v_cart=np.zeros(3),
             obstacles=None, eps_p=1e-3, eps_R=5e-2):   # ← eps_R 완화
        last_err = None
        for q_try in self._enumerate_seeds(q):
            try:
                q_sol = self.core.step(q_try, p_des, R_des,
                                       v_cart=v_cart, obstacles=obstacles)
            except IKError as e:
                last_err = e; continue
            pos_err = np.linalg.norm(p_des - self.core.d.oMf[self.core.ee].translation)
            rot_err = np.linalg.norm(IterativeQPIK._err_up(
                        self.core.d.oMf[self.core.ee].rotation, R_des))
            if pos_err < eps_p and rot_err < eps_R and self._within_limits(q_sol):
                return q_sol
        raise last_err if last_err else IKError("all seeds failed")
