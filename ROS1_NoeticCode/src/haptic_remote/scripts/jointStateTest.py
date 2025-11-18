#!/usr/bin/env python3
from cmath import pi
import rospy
import geometry_msgs
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult
from control_msgs.msg import GripperCommandAction, GripperCommandActionResult
from trajectory_msgs.msg import JointTrajectoryPoint
import actionlib

from moveit_msgs.msg import *
import moveit_commander
from moveit_commander.conversions import pose_to_list

import geometry_msgs.msg
from visualization_msgs.msg import Marker  # 수정: 메시지 타입 임포트
import time
import copy
import math
import socket
import threading
import signal
import sys

class JointStateManager():
    MY_IP = "172.28.115.171"
    MY_PORT = 9996

    TARGET_IP = "172.28.112.1"
    TARGET_PORT = 9996

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((MY_IP,MY_PORT))

    def __init__(self):
        rospy.init_node('haptic_joint_state_publisher')
        self.arm_joint_names = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5']

        # 현재 조인트 상태 초기화
        self.current_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.goal_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.cmd_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.arm_server = actionlib.SimpleActionServer(
            'hand_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            self.execute_arm_trajectory,
            False
        )
        self.arm_server.start()
        rospy.loginfo("Arm action server started.")

        self.shutdown_flag = threading.Event()

        self.joint_states_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)
        self.goal_command_pub = rospy.Publisher('/goal_joint_states',String, queue_size=100)
        
        #self.updateJointStateThread = threading.Thread(target=self.UpdateJointState)
        #self.updateJointStateThread.daemon = True
        #self.updateJointStateThread.start()

        self.publisher_thread = threading.Thread(target=self.test_publish_joint_states)
        self.publisher_thread.daemon = True
        self.publisher_thread.start()

        #self.publisher_thread2 = threading.Thread(target=self.PublishGoalJointState)
        #self.publisher_thread2.daemon = True
        #self.publisher_thread2.start()



        rospy.on_shutdown(self.shutdown)
        rospy.spin()

    def execute_arm_trajectory(self, goal):
        rospy.loginfo("Received arm trajectory.")
        self.execute_trajectory(goal, self.arm_joint_names)

    def execute_trajectory(self, goal, joint_names):
        start_time = rospy.Time.now()
        for point in goal.trajectory.points:
            target_time = start_time + point.time_from_start
            for i, joint_name in enumerate(goal.trajectory.joint_names):
                if joint_name in joint_names:
                    self.cmd_positions[joint_name] = point.positions[i]
                    #rospy.loginfo(f"Moving {joint_name} to position {point.positions[i]}")
                cmd_positions_list = list(self.cmd_positions.values())
                msg = f"{cmd_positions_list[1]},{cmd_positions_list[2]},{cmd_positions_list[3]},{cmd_positions_list[4]},{cmd_positions_list[5]},{cmd_positions_list[0]}"
                self.sock.sendto(bytes(msg,'utf-8'), (self.TARGET_IP, self.TARGET_PORT))
                #self.goal_command_pub.publish(msg)
                #rospy.loginfo(msg)
        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        self.arm_server.set_succeeded(result)
        rospy.loginfo("Arm trajectory execution complete.")

    def UpdateJointState(self):
        rospy.loginfo("HI222")
        while not self.shutdown_flag.is_set():
            
            try:
                data, addr = self.sock.recvfrom(1024)
                write_data = data.decode()
                #rospy.loginfo(write_data)
                write_datas = write_data.split(",")
                for i in range(0,len(write_datas)):
                    joint_name = f"joint{i}"
                    self.current_positions[joint_name] = float(write_datas[i])
                #self.current_positions['joint2'] = -self.current_positions['joint2']
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass
    
    def test_publish_joint_states(self):
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            self.current_positions = self.cmd_positions
            joint_state_msg = JointState()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = list(self.current_positions.keys())
            joint_state_msg.position = list(self.current_positions.values())
            self.joint_states_pub.publish(joint_state_msg)
            rate.sleep()            

    def PublishGoalJointState(self):
        rate = rospy.Rate(1000)
        while (True):
            #self.goal_positions = self.current_positions
            self.current_positions = self.cmd_positions
            goal_position_list = list(self.goal_positions.values())
            msg = f"{goal_position_list[1]},{goal_position_list[2]},{goal_position_list[3]},{goal_position_list[4]},{goal_position_list[5]},{goal_position_list[0]}"
            self.sock.sendto(bytes(msg,'utf-8'), (self.TARGET_IP, self.TARGET_PORT))
            rate.sleep()

    def shutdown(self):
        rospy.loginfo("Shutting down... Closing socket and threads.")
        self.shutdown_flag.set()  # 플래그 설정

        if self.updateJointStateThread.is_alive():
            self.updateJointStateThread.join()  # 스레드가 종료될 때까지 대기

        if self.publisher_thread2.is_alive():
            self.publisher_thread2.join()

        if self.markerthread.is_alive():
            self.markerthread.join()

        try:
            self.sock.close()  # 소켓 닫기
        except OSError as e:
            rospy.logwarn(f"Error while closing socket: {e}")

        rospy.loginfo("Shutdown complete.")
        sys.exit(0)  # 프로그램 종료
        
if __name__ == '__main__':
    try:
        jointManager = JointStateManager()
    except Exception as e:
        rospy.logwarn(e)
