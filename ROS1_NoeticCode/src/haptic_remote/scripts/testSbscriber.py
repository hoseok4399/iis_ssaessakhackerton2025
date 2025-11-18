#!/usr/bin/env python3
import rospy
from std_msgs.msg import String

class JointStateManager:
    def __init__(self):
        # ROS 노드 초기화
        rospy.init_node('goal_joint_state_manager')
        rospy.loginfo("Hello World")
        # Subscriber 생성
        self.goal_joint_state_subscriber = rospy.Subscriber(
            '/goal_joint_states',  # 토픽 이름
            String,                # 메시지 타입
            self.callback          # 콜백 함수
        )

    def callback(self, data):
        """
        Subscriber 콜백 함수
        """
        msg = data.data  # 수신된 메시지의 데이터 필드
        rospy.loginfo(f"Received message: {msg}")

if __name__ == '__main__':
    try:
        # 클래스 인스턴스 생성 및 ROS 스핀 실행
        jointManager = JointStateManager()
        rospy.spin()  # ROS 노드를 실행 상태로 유지
    except rospy.ROSInterruptException:
        rospy.logwarn("ROS Interrupt Exception occurred. Shutting down.")