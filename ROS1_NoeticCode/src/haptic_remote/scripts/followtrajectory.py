#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult
from control_msgs.msg import GripperCommandAction, GripperCommandActionResult
from trajectory_msgs.msg import JointTrajectoryPoint
import actionlib
import socket
import threading
import signal
import sys

class HapticController:
    def __init__(self):
        rospy.init_node('haptic_joint_state_publisher')
        self.arm_joint_names = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5']
        self.end_effector_group = 'ee'

        self.current_positions = {joint: 0.0 for joint in self.arm_joint_names}
        self.cmd_positions = {joint: 0.0 for joint in self.arm_joint_names}

        self.joint_states_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)
        self.goal_command_pub = rospy.Publisher('/goal_joint_states',String, queue_size=100)
        self.arm_server = actionlib.SimpleActionServer(
            'hand_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            self.execute_arm_trajectory,
            False
        )

        self.arm_server.start()
        rospy.loginfo("Arm action server started.")

        self.publisher_thread = threading.Thread(target=self.publish_joint_states)
        self.publisher_thread.daemon = True
        self.publisher_thread.start()

    def execute_arm_trajectory(self, goal):
        rospy.loginfo("Received arm trajectory.")
        self.execute_trajectory(goal, self.arm_joint_names)

    """ """
    def execute_trajectory(self, goal, joint_names):
        start_time = rospy.Time.now()
        for point in goal.trajectory.points:
            target_time = start_time + point.time_from_start
            for i, joint_name in enumerate(goal.trajectory.joint_names):
                if joint_name in joint_names:
                    self.cmd_positions[joint_name] = point.positions[i]
                    rospy.loginfo(f"Moving {joint_name} to position {point.positions[i]}")
                cmd_positions_list = list(self.cmd_positions.values())
                msg = f"{cmd_positions_list[1]},{cmd_positions_list[2]},{cmd_positions_list[3]},{cmd_positions_list[4]},{cmd_positions_list[5]},{cmd_positions_list[0]}"
                rospy.loginfo(msg)
                self.goal_command_pub.publish(msg)

        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        self.arm_server.set_succeeded(result)
        rospy.loginfo("Arm trajectory execution complete.")
    
    def ActivateMovevIt(self):
        """
        Move the end effector in a circular trajectory and update the marker.
        """
        rate = rospy.Rate(50)  # Update at 30 Hz
        while not rospy.is_shutdown():
            # Send pose goal to the robot
            #self.go_to_pose_goal()
            self.go_to_position_goal(self.x,self.y,self.z)
            #self.go_to_approxy_position_goal(self.x,self.y,self.z)
            #self.plan_cartesian_path(self.x,self.y,self.z)
            rate.sleep()

    """
    def execute_trajectory(self, goal, joint_names):
        start_time = rospy.Time.now()

        for point in goal.trajectory.points:
            # 목표 시간 계산
            target_time = start_time + point.time_from_start

            # 현재 시간과 목표 시간의 차이 계산
            now = rospy.Time.now()
            delay = (target_time - now).to_sec()

            # 목표 시간까지 대기
            if delay > 0:
                rospy.sleep(delay * 0.01)

            # 목표 상태 업데이트
            for i, joint_name in enumerate(goal.trajectory.joint_names):
                if joint_name in joint_names:
                    self.cmd_positions[joint_name] = point.positions[i]
                    rospy.loginfo(f"Moving {joint_name} to position {point.positions[i]}")

            # 메시지 생성 및 발행
            cmd_positions_list = list(self.cmd_positions.values())
            msg = f"{cmd_positions_list[1]},{cmd_positions_list[2]},{cmd_positions_list[3]},{cmd_positions_list[4]},{cmd_positions_list[5]},{cmd_positions_list[0]}"
            rospy.loginfo(msg)
            self.goal_command_pub.publish(msg)
    """
    def publish_joint_states(self):
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            self.current_positions = self.cmd_positions
            joint_state_msg = JointState()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = list(self.current_positions.keys())
            joint_state_msg.position = list(self.current_positions.values())
            self.joint_states_pub.publish(joint_state_msg)
            rate.sleep()

if __name__ == '__main__':
    try:
        HapticController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass

"""
#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import JointState
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult
from control_msgs.msg import GripperCommandAction, GripperCommandActionResult
from trajectory_msgs.msg import JointTrajectoryPoint
import actionlib
import socket
import threading
import signal
import sys

class PandaController:
    MY_IP = "172.28.115.171"
    MY_PORT = 9996

    TARGET_IP = "172.28.112.1"
    TARGET_PORT = 9996

    def __init__(self):
        rospy.init_node('panda_joint_state_publisher')

        self.arm_joint_names = [
            'panda_joint1', 'panda_joint2', 'panda_joint3',
            'panda_joint4', 'panda_joint5', 'panda_joint6', 'panda_joint7'
        ]
        self.gripper_joint_names = ['panda_finger_joint1', 'panda_finger_joint2']

        self.current_positions = {joint: 0.0 for joint in self.arm_joint_names + self.gripper_joint_names}
        self.cmd_positions = {joint: 0.0 for joint in self.arm_joint_names + self.gripper_joint_names}

        self.joint_states_pub = rospy.Publisher('/joint_states', JointState, queue_size=10)

        self.arm_server = actionlib.SimpleActionServer(
            'effort_joint_trajectory_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            self.execute_arm_trajectory,
            False
        )

        self.gripper_server = actionlib.SimpleActionServer(
            'franka_gripper/gripper_action',
            GripperCommandAction,
            self.execute_gripper_command,
            False
        )

        self.arm_server.start()
        rospy.loginfo("Arm action server started.")
        self.gripper_server.start()
        rospy.loginfo("Gripper action server started.")

        self.publisher_thread = threading.Thread(target=self.publish_joint_states)
        self.publisher_thread.daemon = True
        self.publisher_thread.start()

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.MY_IP,self.MY_PORT))

        # Initialize shutdown flag
        self.shutdown_flag = threading.Event()

        self.t2 = threading.Thread(target = self.receive)
        self.t2.daemon = True
        self.t2.start()

        self.t3 = threading.Thread(target = self.PublishJointStatesUDP)
        self.t3.daemon = True
        self.t3.start()

        signal.signal(signal.SIGINT, self.shutdown)

    def execute_arm_trajectory(self, goal):
        rospy.loginfo("Arm trajectory received with %d points.", len(goal.trajectory.points))
        self.execute_trajectory(goal, self.arm_joint_names)

    def execute_gripper_command(self, goal):
        rospy.loginfo(f"Gripper command received: position={goal.command.position}, max_effort={goal.command.max_effort}")
        self.cmd_positions['panda_finger_joint1'] = goal.command.position
        self.cmd_positions['panda_finger_joint2'] = goal.command.position

        result = GripperCommandActionResult()
        result.result.position = goal.command.position
        result.result.effort = goal.command.max_effort
        result.result.stalled = False
        result.result.reached_goal = True

        self.gripper_server.set_succeeded(result)
        rospy.loginfo("Gripper command execution completed.")

    def execute_trajectory(self, goal, joint_names):
        start_time = rospy.Time.now()
        for point in goal.trajectory.points:
            target_time = start_time + point.time_from_start
            #while rospy.Time.now() < target_time:
            #    rospy.sleep(0.01)

            for i, joint_name in enumerate(goal.trajectory.joint_names):
                if joint_name in joint_names:
                    self.cmd_positions[joint_name] = point.positions[i]
                    rospy.loginfo(f"Updated {joint_name} to position {point.positions[i]}")

        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        if joint_names == self.arm_joint_names:
            self.arm_server.set_succeeded(result)
        rospy.loginfo(f"Trajectory execution completed for joints: {joint_names}")

    def publish_joint_states(self):
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            #self.current_positions = self.cmd_positions
            joint_state_msg = JointState()
            joint_state_msg.header.stamp = rospy.Time.now()
            joint_state_msg.name = list(self.current_positions.keys())
            joint_state_msg.position = list(self.current_positions.values())
            self.joint_states_pub.publish(joint_state_msg)
            rate.sleep()

    def PublishJointStatesUDP(self):
        rate = rospy.Rate(100)
        while (True):
            try:
                rate.sleep()
                joint_states= list(self.cmd_positions.values())
                msg = f"{joint_states[0]},{joint_states[1]},{joint_states[2]},{joint_states[3]},{joint_states[4]},{joint_states[5]},{joint_states[6]}"
                self.sock.sendto(bytes(msg,'utf-8'), (self.TARGET_IP, self.TARGET_PORT))
            except Exception as e:
                rospy.loginfo(e)
                pass
            
    def receive(self):
        while not self.shutdown_flag.is_set():
            try:
                data, addr = self.sock.recvfrom(1024)
                write_data = data.decode()
                write_datas = write_data.split(",")
                self.current_positions['panda_joint1'] = float(write_datas[0])
                self.current_positions['panda_joint2'] = float(write_datas[1])
                self.current_positions['panda_joint3'] = float(write_datas[2])
                self.current_positions['panda_joint4'] = float(write_datas[3])
                self.current_positions['panda_joint5'] = float(write_datas[4])
                self.current_positions['panda_joint6'] = float(write_datas[5])
                self.current_positions['panda_joint7'] = float(write_datas[6])
            except Exception as e:
                rospy.loginfo(e)
                pass

    def shutdown(self, signum, frame):
        rospy.loginfo("Shutting down...")
        rospy.signal_shutdown("User requested shutdown.")
        sys.exit(0)

if __name__ == '__main__':
    try:
        PandaController()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
"""