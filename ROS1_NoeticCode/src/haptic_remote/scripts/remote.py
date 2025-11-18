#!/usr/bin/env python3
import rospy
from moveit_commander import RobotCommander, MoveGroupCommander, PlanningSceneInterface
from moveit_commander.robot_trajectory import RobotTrajectory
from moveit_commander.constraints import Constraints, OrientationConstraint
from geometry_msgs.msg import Pose

def main():
    # ROS 노드 초기화
    rospy.init_node("moveit_ik_example")

    # MoveIt 초기화
    robot = RobotCommander()
    scene = PlanningSceneInterface()
    group_name = "arm"  # 로봇 그룹 이름
    move_group = MoveGroupCommander(group_name)

    # 엔드 이펙터의 기본 이름 확인
    eef_link = move_group.get_end_effector_link()
    rospy.loginfo(f"End Effector Link: {eef_link}")

    # 목표 Pose 설정 (위치와 쿼터니언)
    target_pose = Pose()
    target_pose.position.x = 0.3  # 목표 위치
    target_pose.position.y = 0.2
    target_pose.position.z = 0.5
    target_pose.orientation.x = 0.0  # 목표 쿼터니언
    target_pose.orientation.y = 0.0
    target_pose.orientation.z = 0.0
    target_pose.orientation.w = 1.0

    # 방향 제약 설정
    constraints = Constraints()
    orientation_constraint = OrientationConstraint()
    orientation_constraint.link_name = eef_link  # 제약을 적용할 링크
    orientation_constraint.header.frame_id = "base_link"
    orientation_constraint.orientation.x = 0.0
    orientation_constraint.orientation.y = 0.0
    orientation_constraint.orientation.z = 0.0
    orientation_constraint.orientation.w = 1.0
    orientation_constraint.absolute_x_axis_tolerance = 2.0  # X축 회전 허용 오차 (라디안)
    orientation_constraint.absolute_y_axis_tolerance = 2.0  # Y축 회전 허용 오차
    orientation_constraint.absolute_z_axis_tolerance = 0.1  # Z축 회전 고정 (위쪽 방향)
    orientation_constraint.weight = 1.0
    constraints.orientation_constraints.append(orientation_constraint)

    # 제약 적용
    move_group.set_path_constraints(constraints)

    # 목표 Pose로 이동
    move_group.set_pose_target(target_pose)

    # IK 계획 생성
    plan = move_group.go(wait=True)

    # 성공 여부 확인
    if plan:
        rospy.loginfo("Motion plan successful!")
    else:
        rospy.logerr("Motion plan failed!")

    # 종료 및 정리
    move_group.stop()
    move_group.clear_pose_targets()
    move_group.clear_path_constraints()

if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass