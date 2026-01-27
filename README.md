# Final_ARUCO_Marker_tracker

## Project Overview

This project implements a **vision-based Cartesian tracking system**
for a **Franka Emika Panda robot** using **RGB-D perception** and
**MoveIt Servo**.

The system enables the robot end-effector to:
- detect visual targets (ArUco markers or known objects),
- estimate their 6D pose relative to the camera,
- and continuously track them in real time using **Cartesian velocity commands**.

The solution works both in **simulation** and on the **real robot**
and avoids direct joint-level control for safety and stability.

---

## Problem Statement

Tracking a visual target with a robotic manipulator is challenging because:

- vision-based pose estimation is noisy,
- object orientation can be ambiguous,
- direct joint control is unsafe for reactive tasks,
- and naive position control easily leads to oscillations or singularities.

The goal of this project is to design a **safe, stable and reactive**
tracking pipeline that:
- uses perception directly,
- works in Cartesian space,
- integrates cleanly with MoveIt Servo,
- and remains robust under real-world conditions.

---

## System Architecture

The system is composed of three main layers:

1. **Perception**
2. **Cartesian Servo Bridge**
3. **Execution (MoveIt Servo + Robot)**

### High-level data flow

RGB-D Camera
│
▼
aruco_tracker / object_tracker
(PoseStamped / PoseArray)
│
▼
aruco_servo_bridge_v2 / object_servo_bridge
(TwistStamped)
│
▼
/servo_node/delta_twist_cmds
│
▼
MoveIt Servo
│
▼
Franka Panda Robot

markdown
Copiar código

---

## Perception Nodes

### ArUco Tracker

**File:** `franka_marker_tracker/aruco_tracker.py`

This node detects ArUco markers in the RGB image stream using OpenCV
and estimates their **6D pose**.

- **Input:**
  - RGB image
  - Camera info
- **Output topic:**
  - `/aruco_pose`
  - Type: `geometry_msgs/PoseStamped`
- **Reference frame:**
  - `camera_color_optical_frame`

The pose contains:
- translation (`tvec`)
- orientation (quaternion)

---

## Cartesian Servo Bridge (ArUco)

### ArUco Servo Bridge v2

**File:** `franka_marker_tracker/aruco_servo_bridge_v2`

This node converts the detected ArUco pose into **Cartesian velocity commands**
for MoveIt Servo.

Key design choices:
- Control is **geometric**, not joint-based
- Commands are velocity-based (`TwistStamped`)
- Uses **TF transformations** to work in the robot base frame
- Includes safety mechanisms and filters

### Core functionality
- Transforms marker pose from camera frame to robot base frame
- Computes Cartesian errors between marker and end-effector
- Applies proportional control (P control)
- Publishes velocity commands to MoveIt Servo

---

## Orientation Ambiguity Fix (Key Contribution)

A critical issue encountered was **orientation ambiguity** when the ArUco
marker lies flat on a table.

Symptoms:
- roll and pitch ≈ 2.4 rad
- unstable behavior despite correct position tracking

### Solution

The marker normal is **forced to face the camera** by applying a 180° flip
when needed:

```python
R_mc = quat_to_rotmat(q_mc)
if R_mc[2, 2] < 0.0:
    q_flip = [1, 0, 0, 0]  # 180° rotation around X
    q_mc = quat_mul(q_mc, q_flip)
This resolves the ambiguity and stabilizes roll/pitch alignment.

Object Servo Bridge
File: franka_marker_tracker/object_servo_bridge.py

This node generalizes the ArUco-based servoing approach to generic object
pose trackers (e.g. template-based detection such as LINEMOD).

Differences with the ArUco bridge:

Subscribes to PoseArray instead of a single pose

Supports object selection strategies

Reuses the same Cartesian control logic and safety filters

MoveIt Servo Integration
The system relies on MoveIt Servo for safe execution.

Important design decision:

No additional servo node is launched

The Servo instance started by the MoveIt launch file is reused

Commands are sent via /servo_node/delta_twist_cmds

This avoids:

duplicated controllers

conflicting command sources

unsafe joint-level motion

Usage
1. Source ROS 2 and workspace
bash
Copiar código
source /opt/ros/jazzy/setup.bash
source ~/franka_ws/install/setup.bash
2. Start MoveIt + Servo (single instance)
bash
Copiar código
ros2 launch mul_franka_launch franka_moveit_camera.launch.py
3. Switch Servo to twist mode
bash
Copiar código
ros2 service call /servo_node/switch_command_type \
moveit_msgs/srv/ServoCommandType "{command_type: 1}"
4. Run ArUco tracker
bash
Copiar código
ros2 run franka_marker_tracker aruco_tracker \
  --ros-args \
  -p image_topic:=/camera/color/image_raw/compressed \
  -p camera_info_topic:=/camera/color/camera_info \
  -p marker_size:=0.15
5. Run the servo bridge
bash
Copiar código
ros2 run franka_marker_tracker aruco_servo_bridge_v2 \
  --ros-args \
  -p desired_distance:=0.50
Example Results
When running the system:

The robot smoothly tracks the ArUco marker in XY

Maintains a fixed distance along the camera Z axis

Aligns yaw, roll and pitch with the marker orientation

Remains stable under noisy detections

Avoids singularities and reflex stops

Notes
2026-01-23: Fixed ArUco orientation flip ambiguity by enforcing
marker normal consistency. This eliminated roll/pitch instability
when the marker is flat on a surface.
