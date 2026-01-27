# Final_tracker

### Overview

This repository contains the servoing and control layer for a Franka Emika Panda robot that is able to track and follow visual targets in real time using MoveIt Servo.

Two tracking pipelines are supported:

ArUco marker tracking (camera → ArUco → robot)

Object pose tracking (external detector → robot), e.g. LINEMOD

Important:
This repository does not implement object detection itself (e.g. LINEMOD, template matching, 3D model fitting).

### Problem Statement

Robots often need to react continuously to visual information (e.g. follow an object, align with a marker, keep a distance).
Classical motion planning (MoveIt planning) is not ideal for this, because it is:

Discrete

Slow to replan

Not reactive to continuous pose updates

This project solves the problem by:

Using visual tracking (ArUco or object pose)

Converting poses into Cartesian velocity commands

Executing motion through MoveIt Servo, which guarantees:

Collision checking

Joint limit enforcement

Singularity handling

System Architecture (High Level)
Camera
  │
  ▼
[ ArUco Tracker ] OR [ Object Detection Node (external) ]
  │
  ▼
Pose (PoseStamped / PoseArray)
  │
  ▼
[ Servo Bridge (this repo) ]
  │
  ▼
TwistStamped (/servo_node/delta_twist_cmds)
  │
  ▼
[ MoveIt Servo ]
  │
  ▼
Franka Robot

## Nodes in This Repository
### 1️. aruco_tracker.py

Purpose
Detects ArUco markers in the camera image and estimates their 6D pose.

Input

RGB image

Camera intrinsics

Output

/aruco_pose (geometry_msgs/PoseStamped)

Position: tvec

Orientation: quaternion

Frame: camera_color_optical_frame

Logic

Detect ArUco corners using OpenCV

Estimate pose using solvePnP

Convert rotation matrix → quaternion

Publish pose relative to the camera frame

This node provides pure perception, no robot logic.

### 2️. aruco_servo_bridge_v2.py

Purpose
Convert the ArUco pose into safe Cartesian velocity commands for the robot.

Key idea

Do not plan positions — control velocities in Cartesian space.

Subscribes to

/aruco_pose (PoseStamped)

Publishes

/servo_node/delta_twist_cmds (TwistStamped)

Core steps

Transform ArUco pose from camera frame → robot base frame (TF)

Compute geometric error:

Position error (x, y, z)

Orientation error (yaw, optionally roll & pitch)

Apply P control:

v = K * error


Apply filters, deadbands, and saturations

Publish TwistStamped to MoveIt Servo

### 3️. object_servo_bridge.py

Purpose
Same concept as the ArUco bridge, but generalized for object pose tracking.

Important distinction

Object detection is external (e.g. LINEMOD)

This node only consumes object poses

Subscribes to

/linemod/poses (PoseArray)

Publishes

/servo_node/delta_twist_cmds (TwistStamped)

Additional features

Selection of object pose (by index or closest)

Depth-based distance control

Orientation alignment (yaw, pitch, roll)

Filtering and stability gating

IDLE / TRACK state machine

### Why MoveIt Servo (and not a custom controller)?

MoveIt Servo provides:

Collision checking

Joint limits

Singularity avoidance

Smooth execution

This project does not create a new servo controller.
Instead, it feeds Cartesian velocity commands into the existing Servo node.

 This is why no additional servo node is launched
 This is why /servo_node/switch_command_type must be set to TWIST

### Key Technical Concepts
TF Transformations

Poses are initially expressed in the camera frame

The robot operates in the base frame

TF is used to transform:

camera → base → end-effector


This allows consistent geometric error computation.

### Geometric vs Joint Control

This project uses geometric control, not joint-space control.

Errors are computed in Cartesian space

Servo converts them internally to joint motion

This makes the system:

Sensor-driven

Reactive

Independent of robot kinematics details

### Control Law (P Control)

For translation:

v = K_pos * (p_target − p_ee)


For orientation:

ω = K_rot * angle_error


No integral or derivative terms are used to keep behavior predictable.

### Filters and Stability Measures

To prevent oscillations and drift:

EMA filters (position & orientation)

Deadbands (ignore tiny errors)

Velocity saturation

Ramp-in on tracking start

IDLE / TRACK state machine

Roll/pitch gating based on depth & XY error

### ArUco Orientation Flip Fix (Critical)

ArUco markers have an orientation ambiguity when flat.

Problem:

Marker appears flipped

Roll/pitch ≈ π radians

Causes unstable behavior

Solution:

R_mc = quat_to_rotmat(q_mc)
if R_mc[2,2] < 0.0:
    q_flip = [1, 0, 0, 0]  # 180° rotation
    q_mc = quat_mul(q_mc, q_flip)


This forces the marker normal to face the camera and stabilizes control.

### Usage
#### 1️ Source environment
source /opt/ros/jazzy/setup.bash
source ~/franka_ws/install/setup.bash

#### 2️ Launch MoveIt + Servo
ros2 launch mul_franka_launch franka_moveit_camera.launch.py

#### 3️ Switch Servo to twist mode
ros2 service call /servo_node/switch_command_type \
  moveit_msgs/srv/ServoCommandType "{command_type: 1}"

#### 4️ Run ArUco tracker
ros2 run franka_marker_tracker aruco_tracker \
  --ros-args \
  -p image_topic:=/camera/color/image_raw/compressed \
  -p camera_info_topic:=/camera/color/camera_info \
  -p marker_size:=0.15

#### 5️ Run ArUco servo bridge
ros2 run franka_marker_tracker aruco_servo_bridge_v2 \
  --ros-args -p desired_distance:=0.50

#### Object servo bridge
ros2 run franka_marker_tracker object_servo_bridge
