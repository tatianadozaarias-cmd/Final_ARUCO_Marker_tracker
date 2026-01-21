#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import cv2
import cv2.aruco as aruco
import numpy as np

from sensor_msgs.msg import CompressedImage, CameraInfo
from geometry_msgs.msg import PoseStamped
import tf_transformations as tf


class ArucoTracker(Node):

    def __init__(self):
        super().__init__('aruco_tracker')

        # -------- Parameters (no more hardcoded topics) --------
        self.image_topic = self.declare_parameter(
            'image_topic', '/camera/color/image_raw/compressed'
        ).value

        self.camera_info_topic = self.declare_parameter(
            'camera_info_topic', '/camera/color/camera_info'
        ).value

        self.marker_size = float(self.declare_parameter('marker_size', 0.15).value)

        # Optional: if you want to force a frame_id instead of using CameraInfo frame_id
        self.override_frame_id = self.declare_parameter('override_frame_id', '').value

        # -------- ArUco config --------
        self.aruco_dict = aruco.Dictionary_get(aruco.DICT_6X6_250)
        self.aruco_params = aruco.DetectorParameters_create()

        # -------- Camera parameters --------
        self.camera_matrix = None
        self.dist_coeffs = None
        self.camera_ready = False
        self.camera_frame_id = None  # from CameraInfo

        # -------- ROS interfaces --------
        self.create_subscription(
            CompressedImage,
            self.image_topic,
            self.image_callback,
            10
        )

        self.create_subscription(
            CameraInfo,
            self.camera_info_topic,
            self.camera_info_callback,
            10
        )

        self.pose_pub = self.create_publisher(PoseStamped, '/aruco_pose', 10)

        self.get_logger().info(
            "ArUco Tracker iniciado (robot-ready)\n"
            f"  image_topic: {self.image_topic}\n"
            f"  camera_info_topic: {self.camera_info_topic}\n"
            f"  marker_size: {self.marker_size} m"
        )

    # -----------------------------------
    def camera_info_callback(self, msg: CameraInfo):
        # You can allow updates, but usually one-time is enough.
        if self.camera_ready:
            return

        self.camera_matrix = np.array(msg.k, dtype=np.float32).reshape((3, 3))
        self.dist_coeffs = np.array(msg.d, dtype=np.float32).reshape((-1, 1))
        self.camera_frame_id = msg.header.frame_id
        self.camera_ready = True

        self.get_logger().info(
            f"Camera intrinsics recibidos. frame_id='{self.camera_frame_id}'"
        )

    # -----------------------------------
    def image_callback(self, msg: CompressedImage):
        if not self.camera_ready:
            self.get_logger().warn('Esperando camera_info...')
            return

        # Decode compressed image -> OpenCV BGR
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warn("No se pudo decodificar la imagen comprimida")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = aruco.detectMarkers(
            gray,
            self.aruco_dict,
            parameters=self.aruco_params
        )

        # Show image even when no markers (optional)
        if ids is None:
            cv2.imshow('Aruco Tracker', frame)
            cv2.waitKey(1)
            return

        # Pose estimation
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
            corners,
            self.marker_size,
            self.camera_matrix,
            self.dist_coeffs
        )

        # Draw once per frame
        aruco.drawDetectedMarkers(frame, corners, ids)

        for i, marker_id in enumerate(ids.flatten()):
            tvec = tvecs[i][0]
            rvec = rvecs[i][0]

            # rvec -> rotation matrix
            rot_mat, _ = cv2.Rodrigues(rvec)

            # rotation matrix -> quaternion
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = rot_mat
            quat = tf.quaternion_from_matrix(T)

            # PoseStamped
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()

            if self.override_frame_id:
                pose_msg.header.frame_id = self.override_frame_id
            else:
                pose_msg.header.frame_id = self.camera_frame_id if self.camera_frame_id else 'camera_frame'

            pose_msg.pose.position.x = float(tvec[0])
            pose_msg.pose.position.y = float(tvec[1])
            pose_msg.pose.position.z = float(tvec[2])

            pose_msg.pose.orientation.x = float(quat[0])
            pose_msg.pose.orientation.y = float(quat[1])
            pose_msg.pose.orientation.z = float(quat[2])
            pose_msg.pose.orientation.w = float(quat[3])

            self.pose_pub.publish(pose_msg)

            # Draw axes for this marker
            cv2.drawFrameAxes(
                frame,
                self.camera_matrix,
                self.dist_coeffs,
                rvec,
                tvec,
                0.05
            )

            self.get_logger().info(
                f'ArUco ID {int(marker_id)} → '
                f'Pos: x={tvec[0]:.3f}, y={tvec[1]:.3f}, z={tvec[2]:.3f} | '
                f'Quat: x={quat[0]:.3f}, y={quat[1]:.3f}, z={quat[2]:.3f}, w={quat[3]:.3f}'
            )

        cv2.imshow('Aruco Tracker', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.destroy_node()

    # -----------------------------------
    def destroy_node(self):
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ArucoTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
