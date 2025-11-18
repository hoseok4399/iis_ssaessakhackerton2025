#!/usr/bin/env python3
from cmath import pi
import rospy
import geometry_msgs
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from trajectory_msgs.msg import *
from moveit_msgs.msg import *
from visualization_msgs.msg import Marker  # 수정: 메시지 타입 임포트
import time
import math
import socket
import threading
import signal
import sys
import copy
import numpy

import actionlib
import moveit_commander
from math import pi, sin, cos
from moveit_commander.conversions import pose_to_list


class JointStateManager():
    x = 0
    y = 0
    z = 0

    q1 = 0
    q2 = 0 
    q3 = 0
    q4 = 1

    MY_IP = "172.28.115.171"
    MY_PORT = 9996
    MY_PORT2 = 9995
    
    TARGET_IP = "172.28.112.1"
    TARGET_PORT = 9996

    def __init__(self):
        rospy.init_node('joint_state_manager')
        self.arm_joint_names = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5']

        # 현재 조인트 상태 초기화
        self.current_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.goal_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.joint_states_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)
        self.goal_joint_state_subcriber = rospy.Subscriber('/goal_joint_states', String, self.callback)
        
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.MY_IP,self.MY_PORT))

        self.sock2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock2.bind((self.MY_IP,self.MY_PORT2))

        # Initialize shutdown flag
        self.shutdown_flag = threading.Event()

        self.updateJointStateThread = threading.Thread(target=self.UpdateJointState)
        self.updateJointStateThread.daemon = True
        self.updateJointStateThread.start()

        self.publisher_thread = threading.Thread(target=self.publish_joint_states)
        self.publisher_thread.daemon = True
        self.publisher_thread.start()

        self.publisher_thread2 = threading.Thread(target=self.PublishGoalJointState)
        self.publisher_thread2.daemon = True
        self.publisher_thread2.start()

        self.markerthread = threading.Thread(target=self.UpdateMarker)
        self.markerthread.daemon = True
        self.markerthread.start()

        # Marker publisher 초기화
        self.marker_pub = rospy.Publisher('/visualization_marker', Marker, queue_size=10)


        rospy.on_shutdown(self.shutdown)
        rospy.spin()

    def callback(self, data):
        msg = data.data
        rospy.loginfo(msg)

    def UpdateJointState(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock.recvfrom(1024)
                write_data = data.decode()
                write_datas = write_data.split(",")
                for i in range(0,len(write_datas)):
                    joint_name = f"joint{i}"
                    self.current_positions[joint_name] = float(write_datas[i])
            
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass
    
    def publish_joint_states(self):
        rate = rospy.Rate(100)
        while not rospy.is_shutdown():
            joint_state_msg = JointState()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = list(self.current_positions.keys())
            joint_state_msg.position = list(self.current_positions.values())
            self.joint_states_pub.publish(joint_state_msg)
            rate.sleep()

    def PublishGoalJointState(self):
        rate = rospy.Rate(1000)
        while (True):
            self.goal_positions = self.current_positions
            goal_position_list = list(self.goal_positions.values())
            msg = f"{goal_position_list[1]},{goal_position_list[2]},{goal_position_list[3]},{goal_position_list[4]},{goal_position_list[5]},{goal_position_list[0]}"
            self.sock.sendto(bytes(msg,'utf-8'), (self.TARGET_IP, self.TARGET_PORT))
            rate.sleep()

    def UpdateMarker(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock2.recvfrom(1024)
                write_data = data.decode()
                #rospy.loginfo(write_data)
                write_datas = write_data.split(",")
                self.x = float(write_datas[0])
                self.y = float(write_datas[1])
                self.z = float(write_datas[2])
                self.q1 = float(write_datas[3])
                self.q2 = float(write_datas[4])
                self.q3 = float(write_datas[5])
                self.q4 = float(write_datas[6])
                self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4)
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass

    def add_visual_marker(self, x, y, z,q1,q2,q3,q4):
        marker = Marker()
        marker.header.frame_id = 'base_link'
        marker.header.stamp = rospy.Time.now()
        marker.ns = "visualization_marker"
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        # Set marker position
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = z
        marker.pose.orientation.x = q1
        marker.pose.orientation.y = q2
        marker.pose.orientation.z = q3
        marker.pose.orientation.w = q4

        # Set marker scale and color
        marker.scale.x = 0.01
        marker.scale.y = 0.015
        marker.scale.z = 0.01
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8  # Fully opaque

        self.marker_pub.publish(marker)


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
