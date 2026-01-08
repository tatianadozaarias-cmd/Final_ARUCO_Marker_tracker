#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import cv2
import cv2.aruco as aruco
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped
import tf_transformations as tf

class ArucoTracker(Node):

    def __init__(self):
        super().__init__('aruco_tracker')

        self.bridge = CvBridge()

        # Configuración ArUco
        self.aruco_dict = aruco.Dictionary_get(aruco.DICT_6X6_250)
        self.aruco_params = aruco.DetectorParameters_create()

        # Parámetros de cámara
        self.camera_matrix = None
        self.dist_coeffs = None
        self.camera_ready = False

        # Tamaño del marcador (metros)
        self.marker_size = 0.15  # Ajusta según tu marcador

        # Subscribers
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.camera_info_callback, 10)

        # Publisher
        self.pose_pub = self.create_publisher(PoseStamped, '/aruco_pose', 10)

        self.get_logger().info('ArUco Tracker iniciado (ROS-correcto)')

    # -----------------------------------
    def camera_info_callback(self, msg: CameraInfo):
        if self.camera_ready:
            return

        # Convertir CameraInfo a matriz y distorsión
        self.camera_matrix = np.array(msg.k).reshape((3,3))
        self.dist_coeffs = np.array(msg.d)
        self.camera_ready = True
        self.get_logger().info('Camera intrinsics recibidos')

    # -----------------------------------
    def image_callback(self, msg: Image):
        if not self.camera_ready:
            self.get_logger().warn('Esperando camera_info...')
            return

        # Convertir mensaje ROS a imagen OpenCV
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detectar marcadores
        corners, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is None:
            cv2.imshow('Aruco Tracker', frame)
            cv2.waitKey(1)
            return

        # Estimar pose 3D
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, self.marker_size, self.camera_matrix, self.dist_coeffs)

        for i, marker_id in enumerate(ids.flatten()):
            tvec = tvecs[i][0]
            rvec = rvecs[i][0]

            # Convertir rvec a matriz de rotación
            rot_mat, _ = cv2.Rodrigues(rvec)

            # Convertir matriz de rotación a quaternion
            quat = tf.quaternion_from_matrix(np.vstack((np.hstack((rot_mat, [[0],[0],[0]])), [0,0,0,1])))

            # Publicar PoseStamped
            pose_msg = PoseStamped()
            pose_msg.header.stamp = self.get_clock().now().to_msg()
            pose_msg.header.frame_id = 'camera_frame'

            pose_msg.pose.position.x = float(tvec[0])
            pose_msg.pose.position.y = float(tvec[1])
            pose_msg.pose.position.z = float(tvec[2])

            pose_msg.pose.orientation.x = float(quat[0])
            pose_msg.pose.orientation.y = float(quat[1])
            pose_msg.pose.orientation.z = float(quat[2])
            pose_msg.pose.orientation.w = float(quat[3])

            self.pose_pub.publish(pose_msg)

            # Dibujar marcador y ejes
            aruco.drawDetectedMarkers(frame, corners, ids)
            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.05)

            # Información por consola
            self.get_logger().info(
                f'ArUco ID {marker_id} → '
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

# -----------------------------------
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
