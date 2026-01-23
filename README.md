Final_ARUCO_Marker_tracker
==========================

Notes
-----
- 2026-01-23: Updated `franka_marker_tracker/aruco_servo_bridge_v2` to fix ArUco
  orientation flip ambiguity. The marker normal is forced to face the camera
  (180 deg flip when needed), which stabilizes roll/pitch alignment and prevents
  drift when the marker is flat on a table.

Usage
-----
1) Source your ROS 2 and workspace:
   `source /opt/ros/jazzy/setup.bash`
   `source ~/franka_ws/install/setup.bash`

2) Start MoveIt/Servo (single instance):
   `ros2 launch mul_franka_launch franka_moveit_camera.launch.py`

3) Switch Servo to twist mode:
   `ros2 service call /servo_node/switch_command_type moveit_msgs/srv/ServoCommandType "{command_type: 1}"`

4) Run the ArUco tracker:
   `ros2 run franka_marker_tracker aruco_tracker --ros-args -p image_topic:=/camera/color/image_raw/compressed -p camera_info_topic:=/camera/color/camera_info -p marker_size:=0.15`

5) Run the servo bridge:
   `ros2 run franka_marker_tracker aruco_servo_bridge_v2 --ros-args -p desired_distance:=0.50`
