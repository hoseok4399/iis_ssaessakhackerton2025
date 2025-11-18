#!/usr/bin/env python3

import rospy
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult
import actionlib

class HandController:
    def __init__(self):
        rospy.init_node('hand_controller')

        # 조인트 이름 정의
        self.joint_names = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4']

        # 현재 조인트 상태 초기화
        self.current_positions = {joint: 0.0 for joint in self.joint_names}

        # JointState 퍼블리셔
        self.joint_state_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)

        # 액션 서버 초기화
        self.server = actionlib.SimpleActionServer(
            'hand_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            self.execute_trajectory,
            False
        )
        self.server.start()
        rospy.loginfo("HandController action server started.")

        # JointState 퍼블리시 쓰레드 시작
        self.publish_thread = rospy.Timer(rospy.Duration(0.02), self.publish_joint_states)

    def execute_trajectory(self, goal):
        """
        Trajectory 실행 (hand_controller/follow_joint_trajectory 액션 처리)
        """
        rospy.loginfo("Received trajectory with %d points.", len(goal.trajectory.points))

        # 수신한 Trajectory 처리
        start_time = rospy.Time.now()
        for point in goal.trajectory.points:
            target_time = start_time + point.time_from_start

            # 목표 시각까지 대기
            while rospy.Time.now() < target_time:
                rospy.sleep(0.001)

            # 현재 조인트 상태 업데이트
            for i, joint_name in enumerate(goal.trajectory.joint_names):
                if joint_name in self.joint_names:
                    self.current_positions[joint_name] = point.positions[i]

        # Trajectory 완료 후 결과 전송
        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        self.server.set_succeeded(result)
        rospy.loginfo("Trajectory execution completed.")

    def publish_joint_states(self, event):
        """
        /joint_states 메시지를 주기적으로 퍼블리시
        """
        joint_state_msg = JointState()
        joint_state_msg.header.stamp = rospy.Time.now()
        joint_state_msg.name = list(self.current_positions.keys())
        joint_state_msg.position = list(self.current_positions.values())
        self.joint_state_pub.publish(joint_state_msg)

if __name__ == '__main__':
    try:
        HandController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass