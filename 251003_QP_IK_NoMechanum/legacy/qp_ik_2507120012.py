from __future__ import annotations
import numpy as np, scipy.sparse as sp, pinocchio as pin, osqp

class IKError(RuntimeError): ...

class IterativeQPIK:
    def __init__(self, robot: pin.robot_wrapper.RobotWrapper,
                 *, dt=0.005, max_vel=4.0,
                 kp_p=80., kp_o=4., lam=1e-4,
                 eps_p=1e-3, eps_o=2e-2, max_iter=5,
                 custom_limits:dict[int,tuple[float,float]]|None=None,
                 periodic_joints:tuple[int,...]=(1,2,3,4,5),
                 w_slack:float=1000.):

        # Pinocchio
        self.m, self.d = robot.model, robot.data
        self.ee = self.m.getFrameId("end_effector")

        # gains & timing
        self.dt, self.max_vel = dt, max_vel
        self.kp_p, self.kp_o, self.lam = kp_p, kp_o, lam
        self.eps_p, self.eps_o, self.max_iter = eps_p, eps_o, max_iter
        self.w_slack = w_slack

        # joint limits
        self.q_min = robot.q_min.copy(); self.q_max = robot.q_max.copy()
        if custom_limits:
            for i,(lo,hi) in custom_limits.items():
                self.q_min[i]=lo; self.q_max[i]=hi
        self.periodic=set(periodic_joints)

        # collision model
        self.link_r={1:0.005,2:0.01,3:0.01,4:0.01,5:0.01,6:0.01}
        self.ee_r=0.01; self.safe=0.01; self.kp_avoid=50.

        # OSQP persistent object (pattern fixed → A only)
        self.prob=None; self.A=None; self.nnzP=None

    # ---------------- util -------------------------------
    @staticmethod
    def _err_up(Rc,Rd):
        zc,Rd = Rc[:,2], Rd[:,2]
        c=np.cross(zc,Rd); nc=np.linalg.norm(c); d=np.clip(zc@Rd,-1.,1.)
        if nc<1e-9:
            if d>0: return np.zeros(3)
            axis=np.cross(zc,[1,0,0])
            if np.linalg.norm(axis)<1e-3: axis=np.cross(zc,[0,1,0])
            return axis/np.linalg.norm(axis)*np.pi
        return c/nc*np.arctan2(nc,d)

    def _seg_box(self,p1,p2,c,Rb,half):
        Rinv=Rb.T; p1l=Rinv@(p1-c); p2l=Rinv@(p2-c); v=p2l-p1l
        best_d=1e9; best_t=0.; best_clamp=p1l
        for t in (0.,0.5,1.):
            pt=p1l+v*t
            clamp=np.minimum(np.maximum(pt,-half),half)
            d=np.linalg.norm(pt-clamp)
            if d<best_d: best_d,best_t,best_clamp=d,t,clamp
        Pl=p1l+v*best_t
        return best_d, (c+Rb@Pl), (c+Rb@best_clamp)

    # ---------------- QP build ---------------------------
    def _build_matrices(self,q,pd,Rd,v_cart,obs):
        pin.forwardKinematics(self.m,self.d,q); pin.updateFramePlacements(self.m,self.d)
        J=pin.computeFrameJacobian(self.m,self.d,q,self.ee,
                                   pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        p=self.d.oMf[self.ee].translation; R=self.d.oMf[self.ee].rotation
        e_p=pd-p; e_R=self._err_up(R,Rd)
        v_ref=np.hstack((v_cart+self.kp_p*e_p, self.kp_o*e_R))

        nv=self.m.nv
        P=J.T@J + self.lam*np.eye(nv); qv=-J.T@v_ref

        # collision soft cost
        if obs:
            for i in range(1,self.m.njoints):
                pA=self.d.oMi[i].translation
                pB=self.d.oMi[i+1].translation if i+1<self.m.njoints else p
                rad=self.link_r.get(i,0.)
                for o in obs:
                    d,Pw,Bw=self._seg_box(pA,pB,o["pos"],o["R"],o["half"])
                    margin=rad+self.safe
                    if d>=margin: continue
                    n=(Pw-Bw)/(d+1e-9); v_rep=self.kp_avoid*(margin-d)
                    JA=pin.computeJointJacobian(self.m,self.d,q,i)
                    RA=self.d.oMi[i].rotation
                    wa,va=RA@JA[:3,:], RA@JA[3:,:]
                    u=Pw-pA; Jp=np.empty((3,nv))
                    for j in range(nv): Jp[:,j]=va[:,j]+np.cross(wa[:,j],u)
                    a=n@Jp; P+=np.outer(a,a); qv+=-v_rep*a
            # EE‑sphere
            Jlin=J[:3,:]
            for o in obs:
                Rinv=o["R"].T
                pl=Rinv@(p-o["pos"])
                clamp=np.minimum(np.maximum(pl,-o["half"]),o["half"])
                diff=pl-clamp; d=np.linalg.norm(diff)
                margin=self.ee_r+self.safe
                if d>=margin: continue
                n_world=(o["R"]@diff)/(d+1e-9) if d>1e-9 else np.array([1,0,0])
                v_rep=self.kp_avoid*(margin-d); a=n_world@Jlin
                P+=np.outer(a,a); qv+=-v_rep*a

        # ---------- bounds (robust) ----------
        raw_lo=(self.q_min-q)/self.dt
        raw_hi=(self.q_max-q)/self.dt
        TWO_PI=2*np.pi
        for i in self.periodic:
            lo=self.q_min[i]; delta=q[i]-lo
            k=np.floor((delta+np.pi)/TWO_PI)   # 가장 가까운 상자
            raw_lo[i]=(lo+k*TWO_PI-q[i])/self.dt
            raw_hi[i]=(lo+k*TWO_PI+TWO_PI-q[i])/self.dt

        l=np.maximum(-self.max_vel, np.minimum(raw_lo,0))
        u=np.minimum( self.max_vel, np.maximum(raw_hi,0))

        # ---------- 2‑sided slack ----------
        # x = [dq ; s_pos ; s_neg]
        P_big=sp.block_diag((sp.csc_matrix(2*P),
                             self.w_slack*sp.eye(nv),
                             self.w_slack*sp.eye(nv))).tocsc()
        q_big=np.hstack((2*qv, np.zeros(2*nv)))

        # A * x
        I=sp.eye(nv,format='csc'); Z=sp.csc_matrix((nv,nv))
        A=sp.vstack(( sp.hstack(( I,  I, -I)),   # l <= dq + s+ - s- <= u
                      sp.hstack(( Z,  I,  Z)),   # s+ >= 0
                      sp.hstack(( Z,  Z,  I)))).tocsc() # s- >= 0
        l_vec=np.hstack((l, np.zeros(2*nv)))
        u_vec=np.hstack((u, np.full(2*nv, np.inf)))
        return P_big,q_big,A,l_vec,u_vec

    # ---------------- solve ------------------------------
    def _solve(self,P,q,A,l,u):
        if self.prob is None or P.nnz!=self.nnzP:
            # 새 문제 → 재 setup
            self.prob=osqp.OSQP()
            self.prob.setup(P=P,q=q,A=A,l=l,u=u,
                            verbose=False,warm_start=False)
            self.nnzP=P.nnz
        else:
            self.prob.update(Px=P.data, q=q, Ax=A.data, l=l, u=u)
        res=self.prob.solve()
        if res.info.status_val not in (1,2): raise IKError
        return res.x[:self.m.nv]

    # ---------------- public API -------------------------
    def step(self,q,pd,Rd,*,v_cart=np.zeros(3),obstacles=None):
        for _ in range(self.max_iter):
            P,qv,A,l,u=self._build_matrices(q,pd,Rd,v_cart,obstacles or [])
            dq=self._solve(P,qv,A,l,u)
            q=q+dq*self.dt
        # wrap back
        for i in self.periodic:
            rng=2*np.pi
            q[i]=(q[i]-self.q_min[i])%rng + self.q_min[i]
            if q[i]>self.q_max[i]: q[i]-=rng
        return q