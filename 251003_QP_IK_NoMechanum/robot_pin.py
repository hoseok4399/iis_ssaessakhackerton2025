#!/usr/bin/env python3
# robot_pin.py – 단순 Pinocchio 래퍼 + to_quat() 헬퍼
# --------------------------------------------------
import os
import numpy as np
import pinocchio as pin
from pinocchio.robot_wrapper import RobotWrapper
from utility import mat2quat

class PinRobot:
    """Pinocchio RobotWrapper + 자주 쓰는 편의 함수"""

    def __init__(self, urdf_file: str, ee: str = "end_effector"):
        pkg_dir = os.path.dirname(urdf_file)
        self.robot = RobotWrapper.BuildFromURDF(
            urdf_file, package_dirs=[pkg_dir], root_joint=None
        )
        self.model = self.robot.model
        self.data  = self.robot.data
        self.ee_id = self.model.getFrameId(ee)

        # ✅ Pinocchio Model의 nq/nv를 래퍼에 그대로 노출
        self.nq = int(self.model.nq)
        self.nv = int(self.model.nv)

        # ✅ 조인트 한계는 길이가 nq
        self.q_min = self.model.lowerPositionLimit.copy().astype(float)
        self.q_max = self.model.upperPositionLimit.copy().astype(float)

    # ------------------------------------------------------------------
    # 기본 기능
    # ------------------------------------------------------------------
    def fk(self, q: np.ndarray) -> pin.SE3:
        """End-effector forward-kinematics (pin.SE3)"""
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.ee_id]

    def J(self, q: np.ndarray) -> np.ndarray:
        """End-effector 6×nv Jacobian (LOCAL_WORLD_ALIGNED)"""
        return pin.computeFrameJacobian(
            self.model, self.data, q,
            self.ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """Joint-space gravity torque"""
        return pin.computeGeneralizedGravity(self.model, self.data, q)

    # ------------------------------------------------------------------
    # 헬퍼: 회전행렬 → [w,x,y,z] 쿼터니언
    # ------------------------------------------------------------------
    def to_quat(self, R: np.ndarray) -> np.ndarray:
        return mat2quat(R).astype(float)
    

# #!/usr/bin/env python3
# # robot_pin.py – 단순 Pinocchio 래퍼 + to_quat() 헬퍼
# # --------------------------------------------------
# import os
# import numpy as np
# import pinocchio as pin
# from pinocchio.robot_wrapper import RobotWrapper
# from utility import mat2quat        # ★ 회전행렬→쿼터니언 변환기

# class PinRobot:
#     """Pinocchio RobotWrapper + 자주 쓰는 편의 함수"""

#     def __init__(self, urdf_file: str, ee: str = "end_effector"):
#         pkg_dir = os.path.dirname(urdf_file)
#         self.robot = RobotWrapper.BuildFromURDF(
#             urdf_file, package_dirs=[pkg_dir], root_joint=None
#         )
#         self.model = self.robot.model
#         self.data  = self.robot.data
#         self.ee_id = self.model.getFrameId(ee)

#         self.nv    = self.model.nv
#         self.q_min = self.model.lowerPositionLimit.copy()
#         self.q_max = self.model.upperPositionLimit.copy()

#     # ------------------------------------------------------------------
#     # 기본 기능
#     # ------------------------------------------------------------------
#     def fk(self, q: np.ndarray) -> pin.SE3:
#         """End‑effector forward‑kinematics (pin.SE3)"""
#         pin.forwardKinematics(self.model, self.data, q)
#         pin.updateFramePlacements(self.model, self.data)
#         return self.data.oMf[self.ee_id]

#     def J(self, q: np.ndarray) -> np.ndarray:
#         """End‑effector 6×nv Jacobian (LOCAL_WORLD_ALIGNED)"""
#         return pin.computeFrameJacobian(
#             self.model, self.data, q,
#             self.ee_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
#         )

#     def gravity(self, q: np.ndarray) -> np.ndarray:
#         """Joint‑space gravity torque"""
#         return pin.computeGeneralizedGravity(self.model, self.data, q)

#     # ------------------------------------------------------------------
#     # 헬퍼: 회전행렬 → [w,x,y,z] 쿼터니언
#     # ------------------------------------------------------------------
#     def to_quat(self, R: np.ndarray) -> np.ndarray:
#         """
#         3×3 rotation matrix → quaternion (w,x,y,z)

#         Notes
#         -----
#         - 반환 dtype은 float64.
#         - Pinocchio Quaternion 대신 numpy array를 사용해 직관적.
#         """
#         return mat2quat(R).astype(float)
