#!/usr/bin/env python3
import math
import time
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, PoseArray, TwistStamped
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def clamp_norm(v, max_norm):
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return v
    if n > max_norm:
        return v * (max_norm / n)
    return v


def quat_norm(q):
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return q
    return q / n


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    ], dtype=float)


def quat_to_yaw(q):
    x, y, z, w = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_to_rotmat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)]
    ], dtype=float)


class ObjectServoBridge(Node):
    """
    Converts tracked object pose into TwistStamped commands for MoveIt Servo.
    """

    def __init__(self):
        super().__init__("object_servo_bridge")

        # Topics
        self.input_topic = self.declare_parameter("input_topic", "/linemod/poses").value
        self.cmd_twist_topic = self.declare_parameter("cmd_twist_topic", "/servo_node/delta_twist_cmds").value

        # Frames
        self.base_frame = self.declare_parameter("base_frame", "panda_link0").value
        self.ee_frame = self.declare_parameter("ee_frame", "panda_hand_tcp").value
        self.camera_frame_override = self.declare_parameter("camera_frame", "").value

        # Control toggles
        self.track_xy = bool(self.declare_parameter("track_xy", True).value)
        self.use_depth_control = bool(self.declare_parameter("use_depth_control", True).value)
        self.depth_axis = self.declare_parameter("depth_axis", "camera").value  # "camera" or "base"
        self.enable_yaw = bool(self.declare_parameter("enable_yaw", True).value)
        self.yaw_offset_rad = float(self.declare_parameter("yaw_offset_rad", 0.0).value)

        # Targets
        self.desired_distance = float(self.declare_parameter("desired_distance", 0.50).value)

        # Gains / limits
        self.k_xy = float(self.declare_parameter("k_xy", 0.6).value)
        self.k_depth = float(self.declare_parameter("k_depth", 0.6).value)
        self.k_yaw = float(self.declare_parameter("k_yaw", 0.7).value)

        self.max_lin = float(self.declare_parameter("max_lin", 0.03).value)
        self.max_ang = float(self.declare_parameter("max_ang", 0.10).value)

        # Filters
        self.alpha_pos = float(self.declare_parameter("alpha_pos", 0.25).value)
        self.alpha_depth = float(self.declare_parameter("alpha_depth", 0.25).value)

        # State machine
        self.lost_timeout_s = float(self.declare_parameter("lost_timeout_s", 0.30).value)
        self.hold_on_empty = bool(self.declare_parameter("hold_on_empty", True).value)
        self.stable_frames_needed = int(self.declare_parameter("stable_frames_needed", 5).value)
        self.ramp_time_s = float(self.declare_parameter("ramp_time_s", 1.0).value)

        # Workspace limits
        self.use_workspace_limits = bool(self.declare_parameter("use_workspace_limits", True).value)
        self.x_min = float(self.declare_parameter("x_min", 0.20).value)
        self.x_max = float(self.declare_parameter("x_max", 0.70).value)
        self.y_min = float(self.declare_parameter("y_min", -0.30).value)
        self.y_max = float(self.declare_parameter("y_max", 0.30).value)
        self.z_min = float(self.declare_parameter("z_min", 0.10).value)
        self.z_max = float(self.declare_parameter("z_max", 0.70).value)

        # TF
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ROS
        self.pose_index = int(self.declare_parameter("pose_index", 0).value)
        self.select_mode = self.declare_parameter("select_mode", "index").value  # index|closest

        self.sub = self.create_subscription(PoseArray, self.input_topic, self.pose_cb, 10)
        self.pub = self.create_publisher(TwistStamped, self.cmd_twist_topic, 10)
        self.timer = self.create_timer(1.0 / 30.0, self.step)

        # State
        self.latest_pose = None
        self.last_pose_time = None
        self.filtered_p_m = None
        self.filtered_depth = None
        self.stable_count = 0
        self.state = "IDLE"
        self.track_start_time = None
        self.pose_scale = float(self.declare_parameter("pose_scale", 0.001).value)

        self.get_logger().info(
            "ObjectServoBridge ready.\n"
            f"  input_topic: {self.input_topic}\n"
            f"  cmd_twist_topic: {self.cmd_twist_topic}\n"
            f"  base_frame: {self.base_frame}\n"
            f"  ee_frame: {self.ee_frame}\n"
            f"  camera_frame: {self.camera_frame_override or '<from msg.header.frame_id>'}\n"
            f"  select_mode: {self.select_mode}\n"
            f"  depth_axis: {self.depth_axis}\n"
            f"  yaw_offset_rad: {self.yaw_offset_rad}\n"
            f"  track_xy={self.track_xy}, use_depth_control={self.use_depth_control}, enable_yaw={self.enable_yaw}"
        )

    def pose_cb(self, msg: PoseArray):
        if not msg.poses:
            if self.hold_on_empty:
                return
            self.latest_pose = None
            self.last_pose_time = None
            return
        pose_msg = PoseStamped()
        pose_msg.header = msg.header

        if self.select_mode == "closest":
            best_idx = None
            best_depth = None
            for i, pose in enumerate(msg.poses):
                depth = pose.position.z * self.pose_scale
                if depth <= 0.0:
                    continue
                if best_depth is None or depth < best_depth:
                    best_depth = depth
                    best_idx = i
            if best_idx is None:
                best_idx = 0
            pose_msg.pose = msg.poses[best_idx]
        else:
            if self.pose_index < 0 or self.pose_index >= len(msg.poses):
                if self.hold_on_empty:
                    return
                self.latest_pose = None
                self.last_pose_time = None
                return
            pose_msg.pose = msg.poses[self.pose_index]

        pose_msg.pose.position.x *= self.pose_scale
        pose_msg.pose.position.y *= self.pose_scale
        pose_msg.pose.position.z *= self.pose_scale
        self.latest_pose = pose_msg
        self.last_pose_time = time.time()

    def _lookup(self, target_frame, source_frame):
        return self.tf_buffer.lookup_transform(target_frame, source_frame, rclpy.time.Time())

    def _transform_pose(self, target_frame, pose_msg: PoseStamped):
        source_frame = pose_msg.header.frame_id
        if not source_frame:
            return None, None
        if target_frame == source_frame:
            p = np.array([
                pose_msg.pose.position.x,
                pose_msg.pose.position.y,
                pose_msg.pose.position.z
            ], dtype=float)
            q = quat_norm(np.array([
                pose_msg.pose.orientation.x,
                pose_msg.pose.orientation.y,
                pose_msg.pose.orientation.z,
                pose_msg.pose.orientation.w
            ], dtype=float))
            return p, q

        try:
            T = self._lookup(target_frame, source_frame)
        except (LookupException, ConnectivityException, ExtrapolationException):
            return None, None

        p_ts = np.array([
            T.transform.translation.x,
            T.transform.translation.y,
            T.transform.translation.z
        ], dtype=float)

        q_ts = quat_norm(np.array([
            T.transform.rotation.x,
            T.transform.rotation.y,
            T.transform.rotation.z,
            T.transform.rotation.w
        ], dtype=float))

        R_ts = quat_to_rotmat(q_ts)

        p_s = np.array([
            pose_msg.pose.position.x,
            pose_msg.pose.position.y,
            pose_msg.pose.position.z
        ], dtype=float)

        q_s = quat_norm(np.array([
            pose_msg.pose.orientation.x,
            pose_msg.pose.orientation.y,
            pose_msg.pose.orientation.z,
            pose_msg.pose.orientation.w
        ], dtype=float))

        p_t = p_ts + (R_ts @ p_s)
        q_t = quat_norm(quat_mul(q_ts, q_s))
        return p_t, q_t

    def publish_zero(self):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        self.pub.publish(msg)

    def step(self):
        now = time.time()

        if self.last_pose_time is None or (now - self.last_pose_time) > self.lost_timeout_s:
            self.state = "IDLE"
            self.stable_count = 0
            self.filtered_p_m = None
            self.filtered_depth = None
            self.publish_zero()
            return

        if self.latest_pose is None:
            self.publish_zero()
            return

        if not self.latest_pose.header.frame_id:
            self.publish_zero()
            return

        p_bm, q_bm = self._transform_pose(self.base_frame, self.latest_pose)
        if p_bm is None:
            self.publish_zero()
            return

        try:
            T_be = self._lookup(self.base_frame, self.ee_frame)
        except (LookupException, ConnectivityException, ExtrapolationException):
            self.publish_zero()
            return

        p_e = np.array([
            T_be.transform.translation.x,
            T_be.transform.translation.y,
            T_be.transform.translation.z
        ], dtype=float)

        q_e = quat_norm(np.array([
            T_be.transform.rotation.x,
            T_be.transform.rotation.y,
            T_be.transform.rotation.z,
            T_be.transform.rotation.w
        ], dtype=float))

        depth = None
        z_axis_base = None

        if self.use_depth_control:
            if self.depth_axis == "camera":
                camera_frame = self.camera_frame_override or self.latest_pose.header.frame_id
                if not camera_frame:
                    self.publish_zero()
                    return

                p_mc, _ = self._transform_pose(camera_frame, self.latest_pose)
                if p_mc is None:
                    self.publish_zero()
                    return

                depth = float(p_mc[2])

                try:
                    T_bc = self._lookup(self.base_frame, camera_frame)
                except (LookupException, ConnectivityException, ExtrapolationException):
                    self.publish_zero()
                    return

                q_bc = quat_norm(np.array([
                    T_bc.transform.rotation.x,
                    T_bc.transform.rotation.y,
                    T_bc.transform.rotation.z,
                    T_bc.transform.rotation.w
                ], dtype=float))

                R_bc = quat_to_rotmat(q_bc)
                z_axis_base = R_bc @ np.array([0.0, 0.0, 1.0], dtype=float)
            else:
                depth = float(p_bm[2] - p_e[2])

        if self.filtered_p_m is None:
            self.filtered_p_m = p_bm
            self.stable_count = 1
        else:
            self.filtered_p_m = self.alpha_pos * p_bm + (1.0 - self.alpha_pos) * self.filtered_p_m
            self.stable_count += 1

        if self.use_depth_control:
            if self.filtered_depth is None:
                self.filtered_depth = depth
            else:
                self.filtered_depth = self.alpha_depth * depth + (1.0 - self.alpha_depth) * self.filtered_depth

        if self.state == "IDLE":
            if self.stable_count >= self.stable_frames_needed:
                self.state = "TRACK"
                self.track_start_time = now
            else:
                self.publish_zero()
                return

        p_target = self.filtered_p_m.copy()

        if self.use_workspace_limits:
            p_target[0] = clamp(p_target[0], self.x_min, self.x_max)
            p_target[1] = clamp(p_target[1], self.y_min, self.y_max)
            p_target[2] = clamp(p_target[2], self.z_min, self.z_max)

        v = np.array([0.0, 0.0, 0.0], dtype=float)

        if self.track_xy:
            e_xy = p_target - p_e
            v[0] += self.k_xy * e_xy[0]
            v[1] += self.k_xy * e_xy[1]

        if self.use_depth_control:
            if self.depth_axis == "camera":
                if self.filtered_depth is None or z_axis_base is None:
                    self.publish_zero()
                    return
                e_depth = self.desired_distance - self.filtered_depth
                v += (-self.k_depth * e_depth) * z_axis_base
            else:
                if self.filtered_depth is None:
                    self.publish_zero()
                    return
                e_depth = self.filtered_depth - self.desired_distance
                v[2] += self.k_depth * e_depth

        v = clamp_norm(v, self.max_lin)

        wz = 0.0
        if self.enable_yaw:
            yaw_m = quat_to_yaw(q_bm)
            yaw_m += self.yaw_offset_rad
            yaw_e = quat_to_yaw(q_e)
            yaw_err = yaw_m - yaw_e
            while yaw_err > math.pi:
                yaw_err -= 2.0 * math.pi
            while yaw_err < -math.pi:
                yaw_err += 2.0 * math.pi
            wz = clamp(self.k_yaw * yaw_err, -self.max_ang, self.max_ang)

        if self.track_start_time is not None and self.ramp_time_s > 1e-6:
            s = clamp((now - self.track_start_time) / self.ramp_time_s, 0.0, 1.0)
            v *= s
            wz *= s

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame

        msg.twist.linear.x = float(v[0])
        msg.twist.linear.y = float(v[1])
        msg.twist.linear.z = float(v[2])

        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(wz)

        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ObjectServoBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
