#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TwistStamped
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def clamp_norm(vec, max_norm):
    n = float(np.linalg.norm(vec))
    if n < 1e-9:
        return vec
    if n > max_norm:
        return vec * (max_norm / n)
    return vec


def quat_norm(q):
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return q
    return q / n


def quat_conj(q):
    # q = [x,y,z,w]
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_mul(q1, q2):
    # Hamilton product, q = [x,y,z,w]
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=float)


def quat_to_axis_angle(q):
    # q assumed normalized
    x, y, z, w = q
    w = clamp(w, -1.0, 1.0)
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w*w))
    if s < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=float), 0.0
    axis = np.array([x/s, y/s, z/s], dtype=float)
    return axis, angle


class ArucoServoBridge(Node):
    """
    Consumes:
      - /aruco_pose (PoseStamped): marker pose relative to camera frame (frame_id should be camera optical frame)
    Requires TF:
      - planning_frame -> camera_frame
      - planning_frame -> ee_frame
    Publishes:
      - TwistStamped to MoveIt Servo (delta_twist_cmds)
    """

    def __init__(self):
        super().__init__("aruco_servo_bridge")

        # ----- Parameters -----
        self.aruco_pose_topic = self.declare_parameter("aruco_pose_topic", "/aruco_pose").value
        self.cmd_twist_topic = self.declare_parameter("cmd_twist_topic", "/servo_node/delta_twist_cmds").value

        self.planning_frame = self.declare_parameter("planning_frame", "panda_link0").value
        self.ee_frame = self.declare_parameter("ee_frame", "panda_hand").value

        # If empty, we use msg.header.frame_id from /aruco_pose
        self.camera_frame_override = self.declare_parameter("camera_frame", "").value

        # Control mode
        self.xy_only = bool(self.declare_parameter("xy_only", True).value)  # start safe: only X,Y translation
        self.enable_rotation = bool(self.declare_parameter("enable_rotation", True).value)

        # Gains and limits (start conservative on real robot)
        self.k_lin = float(self.declare_parameter("k_lin", 0.15).value)
        self.max_lin = float(self.declare_parameter("max_lin", 0.03).value)

        self.k_ang = float(self.declare_parameter("k_ang", 0.6).value)
        self.max_ang = float(self.declare_parameter("max_ang", 0.25).value)

        # Optional: keep distance from marker along marker Z (meters). Useful later; off by default.
        self.offset_along_marker_z = float(self.declare_parameter("offset_along_marker_z", 0.0).value)

        # Optional workspace clamp in planning frame
        self.use_workspace_limits = bool(self.declare_parameter("use_workspace_limits", True).value)
        self.x_min = float(self.declare_parameter("x_min", 0.20).value)
        self.x_max = float(self.declare_parameter("x_max", 0.70).value)
        self.y_min = float(self.declare_parameter("y_min", -0.30).value)
        self.y_max = float(self.declare_parameter("y_max", 0.30).value)
        self.z_min = float(self.declare_parameter("z_min", 0.15).value)
        self.z_max = float(self.declare_parameter("z_max", 0.70).value)

        self.rate_hz = float(self.declare_parameter("rate_hz", 30.0).value)

        # ----- TF -----
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ----- State -----
        self.latest_marker_pose = None  # PoseStamped

        # ----- ROS IO -----
        self.sub = self.create_subscription(PoseStamped, self.aruco_pose_topic, self.marker_cb, 10)
        self.pub = self.create_publisher(TwistStamped, self.cmd_twist_topic, 10)
        self.timer = self.create_timer(1.0 / self.rate_hz, self.control_step)

        self.get_logger().info(
            "ArucoServoBridge started.\n"
            f"  aruco_pose_topic: {self.aruco_pose_topic}\n"
            f"  cmd_twist_topic : {self.cmd_twist_topic}\n"
            f"  planning_frame  : {self.planning_frame}\n"
            f"  ee_frame        : {self.ee_frame}\n"
            f"  camera_frame    : {'<from msg.header.frame_id>' if not self.camera_frame_override else self.camera_frame_override}\n"
            f"  xy_only         : {self.xy_only}\n"
            f"  enable_rotation : {self.enable_rotation}\n"
        )

    def marker_cb(self, msg: PoseStamped):
        self.latest_marker_pose = msg

    def _lookup(self, target_frame, source_frame):
        return self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time())

    def control_step(self):
        if self.latest_marker_pose is None:
            return

        camera_frame = self.camera_frame_override or self.latest_marker_pose.header.frame_id
        if not camera_frame:
            return

        # TF: planning_frame -> camera_frame
        try:
            T_pc = self._lookup(self.planning_frame, camera_frame)
        except (LookupException, ConnectivityException, ExtrapolationException):
            return

        # TF: planning_frame -> ee_frame
        try:
            T_pe = self._lookup(self.planning_frame, self.ee_frame)
        except (LookupException, ConnectivityException, ExtrapolationException):
            return

        # EE pose in planning frame
        p_e = np.array([
            T_pe.transform.translation.x,
            T_pe.transform.translation.y,
            T_pe.transform.translation.z
        ], dtype=float)

        q_e = quat_norm(np.array([
            T_pe.transform.rotation.x,
            T_pe.transform.rotation.y,
            T_pe.transform.rotation.z,
            T_pe.transform.rotation.w
        ], dtype=float))

        # Marker pose in camera frame
        p_mc = np.array([
            self.latest_marker_pose.pose.position.x,
            self.latest_marker_pose.pose.position.y,
            self.latest_marker_pose.pose.position.z
        ], dtype=float)

        q_mc = quat_norm(np.array([
            self.latest_marker_pose.pose.orientation.x,
            self.latest_marker_pose.pose.orientation.y,
            self.latest_marker_pose.pose.orientation.z,
            self.latest_marker_pose.pose.orientation.w
        ], dtype=float))

        # planning <- camera transform
        p_pc = np.array([
            T_pc.transform.translation.x,
            T_pc.transform.translation.y,
            T_pc.transform.translation.z
        ], dtype=float)

        q_pc = quat_norm(np.array([
            T_pc.transform.rotation.x,
            T_pc.transform.rotation.y,
            T_pc.transform.rotation.z,
            T_pc.transform.rotation.w
        ], dtype=float))

        # Rotation matrix from q_pc (quaternion -> rot matrix)
        x, y, z, w = q_pc
        R_pc = np.array([
            [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
            [2*(x*y + z*w), 1-2*(x*x+z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w),   1-2*(x*x+y*y)]
        ], dtype=float)

        # Marker position in planning frame
        p_m = p_pc + (R_pc @ p_mc)

        # Marker orientation in planning frame: q_pm = q_pc * q_mc
        q_pm = quat_norm(quat_mul(q_pc, q_mc))

        # Optional offset along marker Z (in planning frame)
        p_target = p_m.copy()
        if abs(self.offset_along_marker_z) > 1e-9:
            # marker Z axis in planning frame
            x, y, z, w = q_pm
            R_pm = np.array([
                [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
                [2*(x*y + z*w), 1-2*(x*x+z*z),   2*(y*z - x*w)],
                [2*(x*z - y*w), 2*(y*z + x*w),   1-2*(x*x+y*y)]
            ], dtype=float)
            z_axis = R_pm @ np.array([0.0, 0.0, 1.0], dtype=float)
            p_target = p_target - self.offset_along_marker_z * z_axis

        # Workspace clamp (recommended on real robot)
        if self.use_workspace_limits:
            p_target[0] = clamp(p_target[0], self.x_min, self.x_max)
            p_target[1] = clamp(p_target[1], self.y_min, self.y_max)
            p_target[2] = clamp(p_target[2], self.z_min, self.z_max)

        # --- Translation control ---
        if self.xy_only:
            # keep EE height, only follow X/Y
            p_target[2] = p_e[2]

        e_pos = p_target - p_e

        if self.xy_only:
            e_pos[2] = 0.0

        v_lin = self.k_lin * e_pos
        v_lin = clamp_norm(v_lin, self.max_lin)

        # --- Rotation control ---
        if self.enable_rotation:
            # Align EE orientation with marker orientation (q_pm)
            q_target = q_pm
            q_err = quat_norm(quat_mul(q_target, quat_conj(q_e)))
            axis, angle = quat_to_axis_angle(q_err)
            w_cmd = self.k_ang * axis * angle
            w_cmd = clamp_norm(w_cmd, self.max_ang)
        else:
            w_cmd = np.array([0.0, 0.0, 0.0], dtype=float)

        # Publish TwistStamped for Servo
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.planning_frame

        out.twist.linear.x = float(v_lin[0])
        out.twist.linear.y = float(v_lin[1])
        out.twist.linear.z = float(v_lin[2])

        # YAW-only rotation: keep only angular.z, block roll/pitch
        out.twist.angular.x = 0.0
        out.twist.angular.y = 0.0
        out.twist.angular.z = float(w_cmd[2])


        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoServoBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
