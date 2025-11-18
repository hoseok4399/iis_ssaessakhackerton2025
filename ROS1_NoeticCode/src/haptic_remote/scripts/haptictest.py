#!/usr/bin/env python3
import rospy
import geometry_msgs
from geometry_msgs.msg import Pose
from std_msgs.msg import String
from moveit_msgs.msg import *
import moveit_commander

import geometry_msgs.msg
from visualization_msgs.msg import Marker
import copy
import math
import socket
import threading
import sys
import numpy

class MoveItManager():
    # 초기 위치 및 자세 설정
    x = 0
    y = 0
    z = 0
    q1 = 0
    q2 = 0 
    q3 = 0
    q4 = 1

    # 네트워크 설정
    MY_IP = "172.28.115.171"
    MY_PORT = 9996
    MY_PORT2 = 9995
    TARGET_IP = "172.28.112.1"
    TARGET_PORT = 9996

    def __init__(self):
        rospy.init_node('moveit_manager')
        self.initilize_moveit()

        #self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        #self.sock.bind((self.MY_IP,self.MY_PORT))

        self.sock2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock2.bind((self.MY_IP,self.MY_PORT2))

        # Marker publisher 초기화
        self.marker_pub = rospy.Publisher('/visualization_marker', Marker, queue_size=10)
        
        # Goal_Joint_state_Subscriber 
        self.goal_joint_state_subscriber = rospy.Subscriber('/goal_joint_states', String, self.callback)

        # Initialize shutdown flag
        self.shutdown_flag = threading.Event()
        
        # 플래닝 상태 플래그
        self.is_planning = False

        # 이전 목표 위치 저장
        self.previous_target_pose = None

        # Lock for thread safety
        self.lock = threading.Lock()

        self.markerthread = threading.Thread(target=self.UpdateMarker)
        self.markerthread.daemon = True
        self.markerthread.start()
        
        self.moveit_thread = threading.Thread(target=self.ActivateMovevIt)
        self.moveit_thread.daemon = True
        self.moveit_thread.start()

        rospy.spin()

    def calculate_distance(self, p1, p2):
        """
        두 포인트 p1, p2 사이의 유클리드 거리 계산
        p1, p2는 geometry_msgs.msg.Point 타입
        """
        return math.sqrt(
            (p1.x - p2.x) ** 2 +
            (p1.y - p2.y) ** 2 +
            (p1.z - p2.z) ** 2
        )

    def callback(self, data):
        msg = data.data  # 수신된 메시지의 데이터 필드
        #self.sock.sendto(bytes(msg, 'utf-8'), (self.TARGET_IP, self.TARGET_PORT))

    def initilize_moveit(self):
        moveit_commander.roscpp_initialize(sys.argv)
        rospy.loginfo("Initializing MoveIt Commander")
        self.robot = moveit_commander.RobotCommander()
        self.scene = moveit_commander.PlanningSceneInterface()
        self.move_group = moveit_commander.MoveGroupCommander('hand')

        # Retrieve planning frame and end effector link
        self.planning_frame = self.move_group.get_planning_frame()
        rospy.loginfo(f"Planning frame : {self.planning_frame}")
        self.eef_link = self.move_group.get_end_effector_link()
        self.center_pose = self.move_group.get_current_pose().pose
        rospy.loginfo(f"eef_link : {self.eef_link}")
        rospy.loginfo(f"center_pose : {self.center_pose}")
        
        move_group = self.move_group
        move_group.set_planning_time(0.1)
        move_group.set_goal_position_tolerance(0.01)
        move_group.set_goal_orientation_tolerance(numpy.deg2rad(10))
        rospy.loginfo(f"Goal tolerance: {move_group.get_goal_tolerance()}")

    def ActivateMovevIt(self):
        rate = rospy.Rate(10)  # Update at 10 Hz로 주기 감소
        while not rospy.is_shutdown():
            # 로봇에게 포즈 목표 전달
            self.plan_motion()
            rate.sleep()

    def plan_motion(self):
        with self.lock:
            # 이미 플래닝 중이면 종료
            if self.is_planning:
                return
            self.is_planning = True

        try:
            move_group = self.move_group

            # 목표 Pose 설정
            pose_target = Pose()
            pose_target.orientation.x = self.q1
            pose_target.orientation.y = self.q2
            pose_target.orientation.z = self.q3
            pose_target.orientation.w = self.q4
            pose_target.position.x = self.x
            pose_target.position.y = self.y
            pose_target.position.z = self.z

            # 이전 목표와 비교하여 변화가 있는지 확인
            if self.previous_target_pose is not None:
                position_change = self.calculate_distance(
                    self.previous_target_pose.position, pose_target.position)
                orientation_change = self.calculate_orientation_difference(
                    self.previous_target_pose.orientation, pose_target.orientation)

                # 변화가 미미하면 플래닝하지 않음
                if position_change < 0.01 and orientation_change < 0.01:
                    self.is_planning = False
                    return

            # 현재 위치와 목표 위치 사이의 거리 확인
            if self.is_close_to_target(pose_target):
                self.is_planning = False
                return

            # 경로 계획
            move_group.set_pose_target(pose_target)
            plan_success, plan, planning_time, error_code = move_group.plan()
            if plan_success:
                move_group.execute(plan, wait=True)
                move_group.stop()
                move_group.clear_pose_targets()
                # 이전 목표 업데이트
                self.previous_target_pose = copy.deepcopy(pose_target)
            else:
                rospy.logwarn("No valid IK solution found. Not moving.")
        finally:
            with self.lock:
                self.is_planning = False

    def calculate_orientation_difference(self, o1, o2):
        """
        두 쿼터니언 사이의 각도 차이 계산
        """
        dot_product = o1.x * o2.x + o1.y * o2.y + o1.z * o2.z + o1.w * o2.w
        angle = 2 * math.acos(abs(dot_product))
        return angle

    def is_close_to_target(self, target_pose, threshold=0.03):
        current_pose = self.move_group.get_current_pose().pose
        distance = self.calculate_distance(current_pose.position, target_pose.position)
        if distance < threshold:
            return True
        return False

    def UpdateMarker(self):
        rate = rospy.Rate(10)  # 마커 업데이트 주기 감소
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock2.recvfrom(1024)
                write_data = data.decode()
                write_datas = write_data.split(",")
                if(write_datas[0] == "c"):
                    # 필요할 때만 플래닝 장면 업데이트
                    self.update_box(write_datas)
                elif(write_datas[0] == "t"):
                    self.update_target(write_datas)
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass
            rate.sleep()

    def update_box(self, write_datas):
        # 필요한 데이터 파싱
        x2 = float(write_datas[1])
        y2 = float(write_datas[2])
        z2 = float(write_datas[3])
        q12 = float(write_datas[4])
        q22 = float(write_datas[5])
        q32 = float(write_datas[6])
        q42 = float(write_datas[7])
        s12 = float(write_datas[8])
        s22 = float(write_datas[9])
        s32 = float(write_datas[10])
        # 박스 업데이트
        self.add_box(x2, y2, z2, q12, q22, q32, q42, s12, s22, s32)

    def update_target(self, write_datas):
        # 목표 위치 및 자세 업데이트
        self.x = float(write_datas[1])
        self.y = float(write_datas[2])
        self.z = float(write_datas[3])
        self.q1 = float(write_datas[4])
        self.q2 = float(write_datas[5])
        self.q3 = float(write_datas[6])
        self.q4 = float(write_datas[7])
        self.s1 = float(write_datas[8])
        self.s2 = float(write_datas[9])
        self.s3 = float(write_datas[10])
        # 마커 업데이트 (필요한 경우에만)
        self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)

    def add_box(self, x, y, z, q1, q2, q3, q4, s1, s2, s3):
        # 박스 업데이트 빈도를 줄이기 위해 이전 값과 비교
        if hasattr(self, 'previous_box_pose'):
            position_change = self.calculate_distance(
                self.previous_box_pose.pose.position, geometry_msgs.msg.Point(x, y, z))
            if position_change < 0.01:
                return  # 변화가 미미하면 업데이트하지 않음
        box_name = "box"
        self.box_name = box_name
        scene = self.scene
        box_pose = geometry_msgs.msg.PoseStamped()
        box_pose.header.frame_id = self.planning_frame
        box_pose.pose.position.x = x
        box_pose.pose.position.y = y
        box_pose.pose.position.z = z
        box_pose.pose.orientation.x = q1
        box_pose.pose.orientation.y = q2
        box_pose.pose.orientation.z = q3
        box_pose.pose.orientation.w = q4
        box_size = (s1, s2, s3)
        scene.add_box(box_name, box_pose, box_size)
        self.previous_box_pose = copy.deepcopy(box_pose)

    def add_visual_marker(self, x, y, z, q1, q2, q3, q4, s1, s2, s3):
        # 마커 업데이트 빈도를 줄이기 위해 이전 값과 비교
        if hasattr(self, 'previous_marker_pose'):
            position_change = self.calculate_distance(
                self.previous_marker_pose.position, geometry_msgs.msg.Point(x, y, z))
            if position_change < 0.01:
                return  # 변화가 미미하면 업데이트하지 않음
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
        marker.scale.x = s1
        marker.scale.y = s2
        marker.scale.z = s3
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8  # Fully opaque
        self.marker_pub.publish(marker)
        self.previous_marker_pose = copy.deepcopy(marker.pose)

    def shutdown(self):
        rospy.loginfo("Shutting down... Closing socket and threads.")
        self.shutdown_flag.set()  # 플래그 설정

        if self.markerthread.is_alive():
            self.markerthread.join()

        if self.moveit_thread.is_alive():
            self.moveit_thread.join()

        try:
            #self.sock.close()  # 소켓 닫기
            self.sock2.close()
        except OSError as e:
            rospy.logwarn(f"Error while closing socket: {e}")

        rospy.loginfo("Shutdown complete.")
        sys.exit(0)  # 프로그램 종료

if __name__ == '__main__':
    try:
        moveitmanager = MoveItManager()
    except Exception as e:
        rospy.logwarn(e)