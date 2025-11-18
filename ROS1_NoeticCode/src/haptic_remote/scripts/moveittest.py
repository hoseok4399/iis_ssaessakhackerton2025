#!/usr/bin/env python3
import rospy
import actionlib
import sys
import moveit_commander
import geometry_msgs.msg
from math import pi, sin, cos
from moveit_commander.conversions import pose_to_list
from visualization_msgs.msg import Marker  # 수정: 메시지 타입 임포트
import time
import socket
import threading
import signal
import copy
import numpy

class PathPlanning(object):
    x = 0
    y = 0
    z = 0
    q1 = 0
    q2 = 0 
    q3 = 0
    q4 = 1

    MY_IP = "172.28.115.171"
    MY_PORT = 9995

    TARGET_IP = "172.28.112.1"
    TARGET_PORT = 9995

    def __init__(self):
        rospy.loginfo("Initializing Path Planning Node")
        moveit_commander.roscpp_initialize(sys.argv)
        self.robot = moveit_commander.RobotCommander()
        self.scene = moveit_commander.PlanningSceneInterface()
        
        self.move_group = moveit_commander.MoveGroupCommander('panda_arm')

        # Marker publisher 초기화
        self.marker_pub = rospy.Publisher('/visualization_marker', Marker, queue_size=10)

        # Retrieve planning frame and end effector link
        self.planning_frame = self.move_group.get_planning_frame()
        rospy.loginfo(f"Planning frame: {self.planning_frame}")
        self.eef_link = self.move_group.get_end_effector_link()
        self.center_pose = self.move_group.get_current_pose().pose

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.MY_IP,self.MY_PORT))

        move_group = self.move_group
        move_group.set_planning_time(0.1)
        move_group.set_goal_position_tolerance(0.003)
        move_group.set_goal_orientation_tolerance(numpy.deg2rad(3))
        rospy.loginfo(move_group.get_goal_tolerance())
        #t1 = threading.Thread(target = self.targetupdate)
        #t1.start()
        
        # Initialize shutdown flag
        self.shutdown_flag = threading.Event()
        
        
        self.receiver_thread = threading.Thread(target = self.receive)
        self.receiver_thread.start()

        t3 = threading.Thread(target = self.move_in_circle)
        t3.start()
        
        
        #signal.signal(signal.SIGINT, self.shutdown)
        rospy.on_shutdown(self.shutdown)

        """
        """

    def receive(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock.recvfrom(1024)
                write_data = data.decode()
                #rospy.loginfo(write_data)
                write_datas = write_data.split(",")
                self.x = self.center_pose.position.x + float(write_datas[0])
                self.y = self.center_pose.position.y + float(write_datas[1])
                self.z = self.center_pose.position.z + float(write_datas[2])
                self.q1 = float(write_datas[3])
                self.q2 = float(write_datas[4])
                self.q3 = float(write_datas[5])
                self.q4 = float(write_datas[6])
                self.add_visual_marker(self.x, self.y, self.z, self.q1, self.q2, self.q3, self.q4)
            except Exception as e:
                rospy.logwarn(f"Socket error: {e}")
                pass
                
                
            #print("recevied message: %s" % data)


    def targetupdate(self):
        start_time = time.time()
        while(True):
            current_time = time.time()
            elapsed_time = current_time - start_time
            angle = self.angular_velocity * elapsed_time
            x_offset = self.radius * cos(angle)
            y_offset = self.radius * sin(angle)

            new_x = self.center_pose.position.x + x_offset
            new_y = self.center_pose.position.y + y_offset
            new_z = self.center_pose.position.z  # Keep z constant
            self.x = new_x
            self.y = new_y
            self.z = new_z

            # Update marker position
            self.add_visual_marker(new_x, new_y, new_z)
            time.sleep(0.01)
    
    def add_visual_marker(self, x, y, z,q1,q2,q3,q4):
        marker = Marker()
        marker.header.frame_id = self.planning_frame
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
        marker.scale.x = 0.1
        marker.scale.y = 0.15
        marker.scale.z = 0.1
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.8  # Fully opaque

        self.marker_pub.publish(marker)
        

    def move_in_circle(self):
        """
        Move the end effector in a circular trajectory and update the marker.
        """
        rate = rospy.Rate(50)  # Update at 30 Hz
        start_time = rospy.Time.now().to_sec()
        while not rospy.is_shutdown():
            # Send pose goal to the robot
            self.go_to_pose_goal()
            #self.go_to_position_goal(self.x,self.y,self.z)
            #self.go_to_approxy_position_goal(self.x,self.y,self.z)
            #self.plan_cartesian_path(self.x,self.y,self.z)
            rate.sleep()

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

    def go_to_approxy_position_goal(self, x, y, z):
        move_group = self.move_group
        pose_target = geometry_msgs.msg.Pose()
        pose_target.position.x = x
        pose_target.position.y = y
        pose_target.position.z = z
        pose_target.orientation.x = self.q1
        pose_target.orientation.y = self.q2
        pose_target.orientation.z = self.q3
        pose_target.orientation.w = self.q4

        # 관절 목표를 설정하며 Allow Approximate IK Solutions 활성화
        move_group.set_joint_value_target(pose_target, self.eef_link, True)

        # 플랜 생성 및 실행
        plan = move_group.plan()
        if(plan[0] == True):
            rospy.loginfo("Plan found with approximate IK solution. Executing plan...")
            move_group.execute(plan[1], wait=True)
        else:
            rospy.logwarn("No valid IK solution found.")
        move_group.stop()
        move_group.clear_pose_targets()
        
    def go_to_position_goal(self, x, y, z):
        """
        Move the end effector to a specific pose
        """        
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
    
    def plan_cartesian_path(self,x,y, z):
        move_group = self.move_group
        waypoints = []

        wpose = move_group.get_current_pose().pose
        waypoints.append(copy.deepcopy(wpose))

        pose_target = geometry_msgs.msg.Pose()
        pose_target.orientation.w = 1.0
        pose_target.position.x = self.x
        pose_target.position.y = self.y
        pose_target.position.z = self.z
        waypoints.append(copy.deepcopy(pose_target))

        # We want the Cartesian path to be interpolated at a resolution of 1 cm
        # which is why we will specify 0.01 as the eef_step in Cartesian
        # translation.  We will disable the jump threshold by setting it to 0.0,
        # ignoring the check for infeasible jumps in joint space, which is sufficient
        # for this tutorial.
        (plan, fraction) = move_group.compute_cartesian_path(
            waypoints, 0.05  # waypoints to follow  # eef_step
        )
        rospy.loginfo(f"fraction:{fraction}")
        move_group.execute(plan, wait=True)
        move_group.stop()
        move_group.clear_pose_targets()

        # Note: We are just planning, not asking move_group to actually move the robot yet:
        #return plan, fraction

        ## END_SUB_TUTORIAL

    def shutdown(self):
        rospy.loginfo("Shutting down... Closing socket and threads.")
        self.shutdown_flag.set()  # 플래그 설정

        if self.receiver_thread.is_alive():
            self.receiver_thread.join()  # 스레드가 종료될 때까지 대기

        try:
            self.sock.close()  # 소켓 닫기
        except OSError as e:
            rospy.logwarn(f"Error while closing socket: {e}")

        moveit_commander.roscpp_shutdown()
        rospy.loginfo("Shutdown complete.")
        sys.exit(0)  # 프로그램 종료
        
    """
    def shutdown(self, signum, frame):
        rospy.loginfo("Shutting down... Closing socket.")
        self.sock.close()  # 소켓 닫기
        sys.exit(0)  # 프로그램 종료
    """
if __name__ == '__main__':
    rospy.init_node('path_planning', anonymous=False)
    planner = PathPlanning()
    """
    try:
        planner.move_in_circle()
    except rospy.ROSInterruptException:
        pass
    """