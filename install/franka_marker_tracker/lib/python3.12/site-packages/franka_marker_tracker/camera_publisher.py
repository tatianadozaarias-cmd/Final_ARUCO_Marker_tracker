#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo

class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')
        
        self.bridge = CvBridge()
        
        # Abrir cámara con V4L2
        self.cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            # Intentar método alternativo
            self.cap = cv2.VideoCapture(0)
            
        if not self.cap.isOpened():
            self.get_logger().error('No se pudo abrir la cámara')
            return
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Publisher para imagen
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        
        # Publisher para información de cámara
        self.camera_info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
        
        # Información de cámara (valores por defecto)
        self.camera_info = CameraInfo()
        self.camera_info.header.frame_id = 'camera_link'
        self.camera_info.height = 480
        self.camera_info.width = 640
        self.camera_info.distortion_model = 'plumb_bob'
        self.camera_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]  # Sin distorsión
        self.camera_info.k = [800.0, 0.0, 320.0, 
                             0.0, 800.0, 240.0,
                             0.0, 0.0, 1.0]
        self.camera_info.p = [800.0, 0.0, 320.0, 0.0,
                             0.0, 800.0, 240.0, 0.0,
                             0.0, 0.0, 1.0, 0.0]
        
        self.timer = self.create_timer(0.033, self.publish_frame)  # ~30 FPS
        
        self.get_logger().info('Camera Publisher iniciado')
    
    def publish_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn('Error leyendo cámara')
            return
        
        # Convertir BGR a RGB (ROS usa RGB)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Crear mensaje de imagen
        image_msg = self.bridge.cv2_to_imgmsg(frame_rgb, encoding='rgb8')
        image_msg.header.stamp = self.get_clock().now().to_msg()
        image_msg.header.frame_id = 'camera_link'
        
        # Publicar imagen
        self.image_pub.publish(image_msg)
        
        # Publicar información de cámara
        self.camera_info.header.stamp = image_msg.header.stamp
        self.camera_info_pub.publish(self.camera_info)
        
        # Mostrar frame localmente (opcional, para debug)
        cv2.imshow('Camera Feed', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.destroy_node()
    
    def destroy_node(self):
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
