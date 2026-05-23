#!/usr/bin/env python3
"""
Exemplo de subscriber para receber disparidade e nuvem de pontos.

Este script mostra como receber e processar os dados do nó Foundation Stereo.
"""

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, PointField
from cv_bridge import CvBridge
from sensor_msgs_py import point_cloud2
import struct


class DisparityViewer(Node):
    """Visualiza disparidade e ponto de nuvem do Foundation Stereo."""

    def __init__(self):
        super().__init__("disparity_viewer")
        
        self.bridge = CvBridge()
        
        # Subscribe to outputs
        self.create_subscription(
            Image, 
            "foundation_stereo/disparity",
            self.disparity_callback,
            10
        )
        
        self.create_subscription(
            Image,
            "foundation_stereo/depth",
            self.depth_callback,
            10
        )
        
        self.create_subscription(
            PointCloud2,
            "foundation_stereo/point_cloud",
            self.pointcloud_callback,
            10
        )
        
        self.get_logger().info("Disparity viewer initialized")
        self.frame_count = 0

    def disparity_callback(self, msg):
        """Process disparity message."""
        try:
            # Convert to OpenCV image
            disp = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            
            # Normalize for visualization
            disp_normalized = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX)
            disp_colored = cv2.applyColorMap(
                disp_normalized.astype(np.uint8), 
                cv2.COLORMAP_TURBO
            )
            
            # Display
            cv2.imshow("Disparity Map", disp_colored)
            cv2.waitKey(1)
            
            self.frame_count += 1
            if self.frame_count % 10 == 0:
                self.get_logger().info(
                    f"Received disparity - Min: {disp[disp>0].min():.2f}, "
                    f"Max: {disp.max():.2f}, Mean: {disp[disp>0].mean():.2f}"
                )
            
        except Exception as e:
            self.get_logger().error(f"Error processing disparity: {e}")

    def depth_callback(self, msg):
        """Process depth message."""
        try:
            # Convert to OpenCV image
            depth = self.bridge.imgmsg_to_cv2(msg, "passthrough")
            
            # Normalize for visualization (clip to 10 meters)
            depth_clipped = np.clip(depth, 0, 10)
            depth_normalized = cv2.normalize(
                depth_clipped, None, 0, 255, cv2.NORM_MINMAX
            )
            depth_colored = cv2.applyColorMap(
                depth_normalized.astype(np.uint8),
                cv2.COLORMAP_TURBO
            )
            
            # Display
            cv2.imshow("Depth Map", depth_colored)
            cv2.waitKey(1)
            
        except Exception as e:
            self.get_logger().error(f"Error processing depth: {e}")

    def pointcloud_callback(self, msg):
        """Process point cloud message."""
        try:
            # Extract points
            points_list = point_cloud2.read_points(
                msg, skip_nans=True, field_names=("x", "y", "z")
            )
            points = np.array(list(points_list))
            
            if len(points) > 0:
                self.get_logger().info(
                    f"Received point cloud with {len(points)} points. "
                    f"X: [{points[:, 0].min():.2f}, {points[:, 0].max():.2f}], "
                    f"Y: [{points[:, 1].min():.2f}, {points[:, 1].max():.2f}], "
                    f"Z: [{points[:, 2].min():.2f}, {points[:, 2].max():.2f}]"
                )
            
        except Exception as e:
            self.get_logger().error(f"Error processing point cloud: {e}")


def main(args=None):
    """Main function."""
    rclpy.init(args=args)
    
    viewer = DisparityViewer()
    
    try:
        rclpy.spin(viewer)
    except KeyboardInterrupt:
        viewer.get_logger().info("Shutting down disparity viewer...")
    finally:
        cv2.destroyAllWindows()
        viewer.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
