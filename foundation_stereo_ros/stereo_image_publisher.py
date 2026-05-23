#!/usr/bin/env python3
"""
Exemplo de uso do nó Foundation Stereo.

Este script mostra como:
1. Publicar imagens estéreo simuladas
2. Receber disparidade e nuvem de pontos
3. Visualizar os resultados
"""

import sys
import os
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from camera_info_manager import CameraInfoManager
import time


class StereoImagePublisher(Node):
    """Publisher de imagens estéreo para teste."""

    def __init__(self, image_left_path=None, image_right_path=None):
        super().__init__("stereo_image_publisher")
        
        self.bridge = CvBridge()
        
        # Publishers
        self.left_img_pub = self.create_publisher(
            Image, "camera/left/image_rect", 10
        )
        self.right_img_pub = self.create_publisher(
            Image, "camera/right/image_rect", 10
        )
        self.left_info_pub = self.create_publisher(
            CameraInfo, "camera/left/camera_info", 10
        )
        self.right_info_pub = self.create_publisher(
            CameraInfo, "camera/right/camera_info", 10
        )
        
        # Load images
        self.left_img = None
        self.right_img = None
        
        if image_left_path and image_right_path:
            self.left_img = cv2.imread(image_left_path)
            self.right_img = cv2.imread(image_right_path)
            
            if self.left_img is not None:
                self.left_img = cv2.cvtColor(self.left_img, cv2.COLOR_BGR2RGB)
            if self.right_img is not None:
                self.right_img = cv2.cvtColor(self.right_img, cv2.COLOR_BGR2RGB)
        
        # Create default stereo images if not provided
        if self.left_img is None:
            self.left_img = np.zeros((480, 640, 3), dtype=np.uint8)
            self.right_img = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Add some pattern for visualization
            cv2.rectangle(self.left_img, (100, 100), (300, 300), (255, 0, 0), -1)
            cv2.rectangle(self.right_img, (90, 100), (290, 300), (255, 0, 0), -1)
        
        self.timer = self.create_timer(0.1, self.timer_callback)  # 10 Hz
        self.get_logger().info("Stereo image publisher initialized")

    def timer_callback(self):
        """Publish images and camera info."""
        timestamp = self.get_clock().now().to_msg()
        
        # Publish left image
        left_msg = self.bridge.cv2_to_imgmsg(self.left_img, encoding="rgb8")
        left_msg.header.stamp = timestamp
        left_msg.header.frame_id = "camera_left"
        self.left_img_pub.publish(left_msg)
        
        # Publish right image
        right_msg = self.bridge.cv2_to_imgmsg(self.right_img, encoding="rgb8")
        right_msg.header.stamp = timestamp
        right_msg.header.frame_id = "camera_right"
        self.right_img_pub.publish(right_msg)
        
        # Create and publish camera info
        left_info = CameraInfo()
        left_info.header.stamp = timestamp
        left_info.header.frame_id = "camera_left"
        left_info.height = self.left_img.shape[0]
        left_info.width = self.left_img.shape[1]
        left_info.distortion_model = "plumb_bob"
        
        # Default camera matrix (should be replaced with real calibration)
        fx = 800.0
        fy = 800.0
        cx = self.left_img.shape[1] / 2
        cy = self.left_img.shape[0] / 2
        
        left_info.k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        left_info.d = [0, 0, 0, 0, 0]
        left_info.r = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        left_info.p = [fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]
        
        self.left_info_pub.publish(left_info)
        
        # Right camera info (with baseline offset)
        right_info = CameraInfo()
        right_info.header.stamp = timestamp
        right_info.header.frame_id = "camera_right"
        right_info.height = self.right_img.shape[0]
        right_info.width = self.right_img.shape[1]
        right_info.distortion_model = "plumb_bob"
        
        baseline = -0.12  # 12 cm baseline (negative for stereo)
        right_info.k = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        right_info.d = [0, 0, 0, 0, 0]
        right_info.r = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        right_info.p = [fx, 0, cx, baseline * fx, 0, fy, cy, 0, 0, 0, 1, 0]
        
        self.right_info_pub.publish(right_info)


def main(args=None):
    """Main function."""
    rclpy.init(args=args)
    
    # Parse command line arguments
    left_path = None
    right_path = None
    
    if len(sys.argv) > 1:
        left_path = sys.argv[1]
    if len(sys.argv) > 2:
        right_path = sys.argv[2]
    
    publisher = StereoImagePublisher(left_path, right_path)
    
    try:
        rclpy.spin(publisher)
    except KeyboardInterrupt:
        publisher.get_logger().info("Shutting down stereo publisher...")
    finally:
        publisher.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
