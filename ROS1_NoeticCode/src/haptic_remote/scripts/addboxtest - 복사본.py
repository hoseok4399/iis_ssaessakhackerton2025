#!/usr/bin/env python3
from cmath import pi
import rospy
import geometry_msgs
from geometry_msgs.msg import Pose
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
import numpy


class MoveItManager():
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
        rospy.init_node('moveit_manager')
        self.initilize_moveit()

        #self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        #self.sock.bind((self.MY_IP,self.MY_PORT))

        self.sock2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock2.bind((self.MY_IP,self.MY_PORT2))
        self.position_threshold = 0.03

        
        # Marker publisher 초기화
        self.marker_pub = rospy.Publisher('/visualization_marker', Marker, queue_size=10)
        
        # Goal_Joint_state_Subscrbier 
        self.goal_joint_state_subscriber = rospy.Subscriber('/goal_joint_states',String,self.callback)

        # Initialize shutdown flag
        self.shutdown_flag = threading.Event()
        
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
        p1, p2는 geometry_msgs.msg.Pose 또는 geometry_msgs.msg.Point 타입
        """
        return math.sqrt((p1.x - p2.x) ** 2 +(p1.y - p2.y) ** 2 +(p1.z - p2.z) ** 2)

    def callback(self, data):
        msg = data.data  # 수신된 메시지의 데이터 필드
        #self.sock.sendto(bytes(msg,'utf-8'), (self.TARGET_IP, self.TARGET_PORT))
        #rospy.loginfo(f"Received message: {msg}")

    def initilize_moveit(self):
        moveit_commander.roscpp_initialize(sys.argv)
        rospy.loginfo("1")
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
        rospy.loginfo(move_group.get_goal_tolerance())

    def ActivateMovevIt(self):
        rate = rospy.Rate(50)  # Update at 30 Hz
        while not rospy.is_shutdown():
            # Send pose goal to the robot
            
            #self.go_to_position_goal(self.x,self.y,self.z)
            
            self.plan_cartesian_path()
            #self.go_to_approxy_position_goal()
            #self.go_to_pose_goal()
            #self.go_to_position_goal()
            
            rate.sleep()

    def UpdateMarker(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock2.recvfrom(1024)
                write_data = data.decode()
                #rospy.loginfo(write_data)
                write_datas = write_data.split(",")
                if(write_datas[0] == "c"):
                    self.x2 = float(write_datas[1])
                    self.y2 = float(write_datas[2])
                    self.z2 = float(write_datas[3])
                    self.q12 = float(write_datas[4])
                    self.q22 = float(write_datas[5])
                    self.q32 = float(write_datas[6])
                    self.q42 = float(write_datas[7])
                    self.s12 = float(write_datas[8])
                    self.s22 = float(write_datas[9])
                    self.s32 = float(write_datas[10])
                    #self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)
                    self.add_box(self.x2, self.y2, self.z2, self.q12, self.q22, self.q32, self.q42, self.s12, self.s22, self.s32)
                elif(write_datas[0] == "t"):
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
                    self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass

    """
    def UpdateMarker(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock2.recvfrom(1024)
                write_data = data.decode()
                #rospy.loginfo(write_data)
                write_datas = write_data.split(",")
                if(write_datas[0] =='c'):
                    self.x = float(write_datas[0])
                    self.y = float(write_datas[1])
                    self.z = float(write_datas[2])
                    self.q1 = float(write_datas[3])
                    self.q2 = float(write_datas[4])
                    self.q3 = float(write_datas[5])
                    self.q4 = float(write_datas[6])
                    self.s1 = float(write_datas[7])
                    self.s2 = float(write_datas[8])
                    self.s3 = float(write_datas[9])
                    #self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)
                    self.add_box(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)
                elif(write_datas[0] =='t'):
                    self.x = float(write_datas[0])
                    self.y = float(write_datas[1])
                    self.z = float(write_datas[2])
                    self.q1 = float(write_datas[3])
                    self.q2 = float(write_datas[4])
                    self.q3 = float(write_datas[5])
                    self.q4 = float(write_datas[6])
                    self.s1 = float(write_datas[7])
                    self.s2 = float(write_datas[8])
                    self.s3 = float(write_datas[9])
                    self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4, self.s1, self.s2, self.s3)
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass
    """
    def add_box(self, x, y, z,q1,q2,q3,q4,s1,s2,s3):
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
        box_size= (s1,s2,s3)
        scene.add_box(box_name, box_pose, box_size)


    def add_visual_marker(self, x, y, z,q1,q2,q3,q4,s1,s2,s3):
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

    """
    def go_to_pose_goal(self):
        move_group = self.move_group
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4
        move_group.set_pose_target(pose_target)
        success = move_group.go(wait=True)
        move_group.stop()
        move_group.clear_pose_targets()

        if success:
            rospy.loginfo("Pose goal reached successfully.")
        else:
            rospy.logwarn("Failed to reach pose goal.")
    """
    
    def calculate_fk(self, robot_state, link_name):
        """
        Forward Kinematics calculation using RobotState
        """
        try:
            fk_service = rospy.ServiceProxy('/compute_fk', moveit_msgs.srv.GetPositionFK)
            fk_request = moveit_msgs.srv.GetPositionFKRequest()
            fk_request.fk_link_names = [link_name]
            fk_request.robot_state = robot_state
            response = fk_service.call(fk_request)
            if response.error_code.val == response.error_code.SUCCESS:
                return response.pose_stamped[0].pose
            else:
                rospy.logerr(f"FK failed with error code: {response.error_code.val}")
                return None
        except rospy.ServiceException as e:
            rospy.logerr(f"FK service call failed: {e}")
            return None
    
    def plan_cartesian_path(self):
        move_group = self.move_group
        
        waypoints = []
        
        wpose = move_group.get_current_pose().pose
        waypoints.append(copy.deepcopy(wpose))

        # 목표 Pose 설정
        pose_target = Pose()
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        waypoints.append(copy.deepcopy(pose_target))

         #(plan, fraction) = move_group.compute_cartesian_path(waypoints, 0.01, 0.0)
        
        (plan, fraction) = move_group.compute_cartesian_path(waypoints, 0.05, True)
        
        """
        pose_target = geometry_msgs.msg.Pose()
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        waypoints.append(copy.deepcopy(pose_target))
        """
        # We want the Cartesian path to be interpolated at a resolution of 1 cm
        # which is why we will specify 0.01 as the eef_step in Cartesian
        # translation.  We will disable the jump threshold by setting it to 0.0,
        # ignoring the check for infeasible jumps in joint space, which is sufficient
        # for this tutorial.
        # (plan, fraction) = move_group.compute_cartesian_path(waypoints, 0.01, 2.0)
        #rospy.loginfo(f"fraction:{fraction}")
        if fraction <= 0.9:
            move_group.clear_pose_targets()
            self.go_to_approxy_position_goal()
            #self.go_to_pose_goal()
        #    rospy.logwarn("Cartesian path planning incomplete!")

        else:
            move_group.execute(plan, wait=True)
            move_group.stop()
            move_group.clear_pose_targets()
        
    def go_to_approxy_position_goal(self):
        move_group = self.move_group
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4

        # 관절 목표를 설정하며 Allow Approximate IK Solutions 활성화
        move_group.set_joint_value_target(pose_target, self.eef_link, True)

        # 플랜 생성 및 실행
        plan = move_group.plan()
        if(plan[0] == True):
            #move_group.execute(plan[1], wait=True)
            

            
            #rospy.loginfo("Plan found with approximate IK solution. Executing plan...")
            # Trajectory의 마지막 Joint 상태 가져오기
            final_joint_values = plan[1].joint_trajectory.points[-1].positions

            # RobotState 업데이트
            robot_state = self.robot.get_current_state()
            robot_state.joint_state.position = final_joint_values

            # FK 계산
            fk_pose = self.calculate_fk(robot_state, self.eef_link)
            
            if fk_pose:
                #rospy.loginfo(f"FK Position: {fk_pose.position}")
                #rospy.loginfo(f"FK Orientation: {fk_pose.orientation}")
                distance = self.calculate_distance(fk_pose.position, pose_target.position)

                move_group.execute(plan[1], wait=True)
                move_group.stop()
                move_group.clear_pose_targets()
                return
                """
                if distance > self.position_threshold:
                    rospy.logwarn("Distance to target exceeds 3cm. Using position-only goal. - Approxy Method")
                    move_group.stop()
                    move_group.clear_pose_targets()
                    self.go_to_pose_goal()
                    #self.go_to_position_goal(self.x, self.y, self.z)
                else:
                    move_group.execute(plan[1], wait=True)
                    move_group.stop()
                    move_group.clear_pose_targets()
                    return
                """
            
        else:
            #rospy.logwarn("No valid IK solution found.")
            rospy.logwarn("No valid IK solution found. Attempting position-only goal... at approxy method")
            move_group.stop()
            move_group.clear_pose_targets()
            #self.go_to_pose_goal()
        move_group.stop()
        move_group.clear_pose_targets()

    def go_to_pose_goal(self):
        move_group = self.move_group

        # 목표 Pose 설정
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4

        # 현재 Pose 가져오기
        current_pose = move_group.get_current_pose().pose

        # 현재 위치와 목표 위치 사이의 거리 계산
        distance = self.calculate_distance(current_pose.position, pose_target.position)

        # 거리가 position_threshold보다 작으면 움직이지 않음
        if distance < self.position_threshold:
            rospy.loginfo("Current position is within threshold of target. Not moving.")
            return

        # 플래닝 및 실행
        move_group.set_pose_target(pose_target)
        plan = move_group.plan()
        if plan[0]:
            final_joint_values = plan[1].joint_trajectory.points[-1].positions
            robot_state = self.robot.get_current_state()
            robot_state.joint_state.position = final_joint_values
            fk_pose = self.calculate_fk(robot_state, self.eef_link)
            if fk_pose:
                distance = self.calculate_distance(fk_pose.position, pose_target.position)
                if distance > self.position_threshold:
                    rospy.logwarn("Distance to target exceeds threshold. Using position-only goal.")
                    move_group.clear_pose_targets()
                    # 필요 시 다른 메서드 호출 가능
                    # self.go_to_position_goal()
                else:
                    move_group.execute(plan[1], wait=True)
                    move_group.stop()
                    move_group.clear_pose_targets()
                    return
            else:
                move_group.stop()
                move_group.clear_pose_targets()
                #self.go_to_position_goal()
        else:
            rospy.logwarn("No valid IK solution found. Attempting position-only goal...")
            self.go_to_position_goal()
    """
    def go_to_pose_goal(self):
        move_group = self.move_group
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4
        move_group.set_pose_target(pose_target)
        plan = move_group.plan()
        if(plan[0] == True):
            final_joint_values = plan[1].joint_trajectory.points[-1].positions
            robot_state = self.robot.get_current_state()
            robot_state.joint_state.position = final_joint_values
            fk_pose = self.calculate_fk(robot_state, self.eef_link)
            if fk_pose:
                distance = self.calculate_distance(fk_pose.position, pose_target.position)
                if distance > self.position_threshold:
                    rospy.logwarn("Distance to target exceeds 3cm. Using position-only goal.")
                    move_group.clear_pose_targets()
                    #self.go_to_position_goal(self.x, self.y, self.z)
                    #self.go_to_position_goal()
                else:
                    move_group.execute(plan[1], wait=True)
                    move_group.stop()
                    move_group.clear_pose_targets()
                    return
            else:
                move_group.stop()
                move_group.clear_pose_targets()
                self.go_to_position_goal(self.x, self.y, self.z)
        else:
            rospy.logwarn("No valid IK solution found. Attempting position-only goal...")
            #self.go_to_position_goal(self.x, self.y, self.z)
            self.go_to_position_goal()
    """
    
    def go_to_position_goal(self):
        #return
        move_group = self.move_group
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4
        move_group = self.move_group
        #rospy.loginfo(f"Moving to Pose: x={x:.3f}, y={y:.3f}, z={z:.3f}")
        move_group.set_position_target([self.x,self.y,self.z])
        plan = move_group.plan()
        if(plan[0] == True):
            final_joint_values = plan[1].joint_trajectory.points[-1].positions
            robot_state = self.robot.get_current_state()
            robot_state.joint_state.position = final_joint_values
            fk_pose = self.calculate_fk(robot_state, self.eef_link)
            if fk_pose:
                distance = self.calculate_distance(fk_pose.position, pose_target.position)
                if distance > self.position_threshold:
                    rospy.logwarn("Distance to target exceeds 1cm. Don't Move - position method")
                    move_group.stop()
                    move_group.clear_pose_targets()
                    return
                else:
                    #rospy.logwarn(f"Distance :{distance}")
                    move_group.execute(plan[1], wait=True)
                    move_group.stop()
                    move_group.clear_pose_targets()
            else:
                move_group.stop()
                move_group.clear_pose_targets()
                return
        else:
            move_group.stop()
            move_group.clear_pose_targets()
            rospy.logwarn(" Attempting position-only goal - But No valid IK solution found. : No Valid IK Solution found - position method")
            return
    

    """
    def go_to_position_goal(self, x, y, z):
        move_group = self.move_group
        #rospy.loginfo(f"Moving to Pose: x={x:.3f}, y={y:.3f}, z={z:.3f}")
        move_group.set_position_target([x,y,z])
        plan = move_group.plan()
        if(plan[0] == True):
            final_joint_values = plan[1].joint_trajectory.points[-1].positions
            robot_state = self.robot.get_current_state()
            robot_state.joint_state.position = final_joint_values
            fk_pose = self.calculate_fk(robot_state, self.eef_link)
            if fk_pose:
                distance = self.calculate_distance(fk_pose.position, pose_target.position)
                if distance > 0.03:
                    rospy.logwarn("Distance to target exceeds 3cm. Don't Move")
                    return
                else:
                    move_group.execute(plan[1], wait=True)
                    move_group.stop()
                    move_group.clear_pose_targets()
            else:
                return
        else:
            rospy.logwarn(" Attempting position-only goal - But No valid IK solution found.")
    """
    """
    def go_to_position_goal(self, x, y, z):
        move_group = self.move_group
        #rospy.loginfo(f"Moving to Pose: x={x:.3f}, y={y:.3f}, z={z:.3f}")
        move_group.set_position_target([x,y,z])
        
        success = move_group.go(wait=True)
        move_group.stop()
        move_group.clear_pose_targets()

        if success:
            rospy.loginfo("Pose goal reached successfully.")
        else:
            rospy.logwarn("Failed to reach pose goal.")
    """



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
            #self.sock.close()  # 소켓 닫기
            self.sock2.close()  # 소켓 닫기
        except OSError as e:
            rospy.logwarn(f"Error while closing socket: {e}")

        rospy.loginfo("Shutdown complete.")
        sys.exit(0)  # 프로그램 종료

if __name__ == '__main__':
    try:
        moveitmanager = MoveItManager()
    except Exception as e:
        rospy.logwarn(e)