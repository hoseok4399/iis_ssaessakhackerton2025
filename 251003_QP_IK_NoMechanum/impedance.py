import numpy as np

# 선형 임피던스 계수
Kp = np.diag([1200,1200,1200]);   Kd = 2*np.sqrt(np.diag(Kp))

def cart_impedance(robot, q, qd, p_d):
    T = robot.fk(q);     p = T.translation
    Jp = robot.J(q)[:3,:]
    v  = Jp @ qd

    F  = Kp@(p_d - p) - Kd@v
    tau= Jp.T@F + robot.gravity(q)
    return tau