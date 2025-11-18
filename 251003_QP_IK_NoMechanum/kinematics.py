import numpy as np
from utility import rotation

def fk(robot, q):
    """
    Forward kinematics for a URDFPy-loaded robot.

    Parameters
    ----------
    robot : urdf_loader.Robot
        Robot instance returned by load_robot(), containing:
        - robot.urdf: the URDF model
        - robot.joint_chain: list of joint names (revolute/prismatic)
    q : ndarray, shape (dof,)
        Joint values (radians for revolute, meters for prismatic)

    Returns
    -------
    T_ee : ndarray, shape (4,4)
        Homogeneous transform of the end-effector.
    positions : list of ndarray, each shape (3,)
        Cartesian positions of each joint origin (including the base at [0,0,0]).
    """
    T = np.eye(4)
    positions = [T[:3, 3].copy()]

    for qi, joint_name in zip(q, robot.joint_chain):
        j = robot.urdf.joint_map[joint_name]

        # 1) Apply the fixed "origin" transform provided by URDFPy (4×4 matrix)
        To = j.origin.copy()

        # 2) Apply the joint motion:
        Tv = np.eye(4)
        if j.joint_type == 'revolute':
            # single-axis rotation around the principal axis of j.axis
            axis_index = np.argmax(np.abs(j.axis))
            Tv[:3, :3] = rotation(qi, axis_index)
        elif j.joint_type == 'prismatic':
            # translation along j.axis
            Tv[:3, 3] = j.axis * qi
        # fixed joints just use To

        # 3) Accumulate
        T = T @ To @ Tv

        # 4) Record the joint origin in world coordinates
        positions.append(T[:3, 3].copy())

    return T, positions