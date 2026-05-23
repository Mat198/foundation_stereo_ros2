#!/usr/bin/env python3
"""
ROS 2 Node for Foundation Stereo inference with intraprocess communication support.

This node subscribes to stereo images and publishes:
- Disparity map
- Point cloud
"""

import sys
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from message_filters import ApproximateTimeSynchronizer, Subscriber

# Add the project root to path to import Foundation Stereo modules
project_root = str(Path(__file__).parent.parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder


class FoundationStereoInferenceNode(Node):
    """ROS 2 node for Foundation Stereo inference."""

    def __init__(self):
        super().__init__("foundation_stereo_inference_node")

        # Declare parameters
        self.declare_parameter("model_path", "")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("max_disp", 192)
        self.declare_parameter("iters", 12)
        self.declare_parameter("low_memory", False)
        self.declare_parameter("vit_size", "vitl")
        self.declare_parameter("n_downsample", 2)
        self.declare_parameter("n_gru_layers", 3)
        self.declare_parameter("corr_radius", 4)
        self.declare_parameter("corr_levels", 3)
        self.declare_parameter("mixed_precision", True)

        # Get parameters
        self.model_path = self.get_parameter("model_path").value
        self.device = self.get_parameter("device").value
        self.max_disp = self.get_parameter("max_disp").value
        self.iters = self.get_parameter("iters").value
        self.low_memory = self.get_parameter("low_memory").value
        self.vit_size = self.get_parameter("vit_size").value
        self.n_downsample = self.get_parameter("n_downsample").value
        self.n_gru_layers = self.get_parameter("n_gru_layers").value
        self.corr_radius = self.get_parameter("corr_radius").value
        self.corr_levels = self.get_parameter("corr_levels").value
        self.mixed_precision = self.get_parameter("mixed_precision").value

        self.get_logger().info(
            f"Initializing Foundation Stereo node with device: {self.device}"
        )

        # Initialize model
        self._initialize_model()

        # CV Bridge
        self.bridge = CvBridge()

        # Camera calibration (will be set from camera_info messages)
        self.camera_matrix = None
        self.baseline = None

        # Create callback groups for intraprocess communication
        self.img_callback_group = ReentrantCallbackGroup()

        # Subscribers with message_filters for synchronized processing
        self.left_image_sub = Subscriber(
            self, Image, "camera/left/image_rect"
        )
        self.right_image_sub = Subscriber(
            self, Image, "camera/right/image_rect"
        )
        self.left_info_sub = Subscriber(
            self, CameraInfo, "camera/left/camera_info"
        )
        self.right_info_sub = Subscriber(
            self, CameraInfo, "camera/right/camera_info"
        )

        # Time synchronizer for stereo images
        self.ts = ApproximateTimeSynchronizer(
            [self.left_image_sub, self.right_image_sub, 
             self.left_info_sub, self.right_info_sub],
            queue_size=10,
            slop=0.1,
        )
        self.ts.registerCallback(self.stereo_callback)

        # Publishers
        self.disparity_pub = self.create_publisher(
            Image, "disparity", 10, callback_group=self.img_callback_group
        )
        self.depth_pub = self.create_publisher(
            Image, "depth", 10, callback_group=self.img_callback_group
        )
        self.pointcloud_pub = self.create_publisher(
            PointCloud2, "point_cloud", 10, callback_group=self.img_callback_group
        )

        self.get_logger().info(
            "Foundation Stereo inference node initialized successfully!"
        )

    def _initialize_model(self):
        """Initialize the Foundation Stereo model."""
        try:
            # Model configuration
            model_cfg = {
                "max_disp": self.max_disp,
                "n_downsample": self.n_downsample,
                "n_gru_layers": self.n_gru_layers,
                "corr_radius": self.corr_radius,
                "corr_levels": self.corr_levels,
                "vit_size": self.vit_size,
                "mixed_precision": int(self.mixed_precision),
                "low_memory": self.low_memory,
            }

            # Initialize model
            self.model = FoundationStereo(model_cfg)
            self.model = self.model.to(self.device)
            self.model.eval()

            # Load checkpoint if provided
            if self.model_path and os.path.exists(self.model_path):
                self.get_logger().info(f"Loading checkpoint from {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                if "model" in checkpoint:
                    self.model.load_state_dict(checkpoint["model"])
                else:
                    self.model.load_state_dict(checkpoint)
                self.get_logger().info("Checkpoint loaded successfully!")
            else:
                self.get_logger().warn(
                    "No model checkpoint provided. Using untrained model."
                )

        except Exception as e:
            self.get_logger().error(f"Failed to initialize model: {e}")
            raise

    def stereo_callback(
        self, left_image_msg, right_image_msg, left_info_msg, right_info_msg
    ):
        """Callback for synchronized stereo images and camera info."""
        try:
            # Convert ROS images to OpenCV format
            left_img = self.bridge.imgmsg_to_cv2(left_image_msg, "rgb8")
            right_img = self.bridge.imgmsg_to_cv2(right_image_msg, "rgb8")

            # Update camera calibration from camera_info messages
            self._update_camera_calibration(left_info_msg, right_info_msg)

            # Run inference
            disparity, depth = self._run_inference(left_img, right_img)

            # Create header with timestamp from left image
            header = Header()
            header.stamp = left_image_msg.header.stamp
            header.frame_id = left_image_msg.header.frame_id

            # Publish disparity map
            disparity_msg = self.bridge.cv2_to_imgmsg(
                disparity.astype(np.float32), "passthrough"
            )
            disparity_msg.header = header
            self.disparity_pub.publish(disparity_msg)

            # Publish depth map
            depth_msg = self.bridge.cv2_to_imgmsg(
                depth.astype(np.float32), "passthrough"
            )
            depth_msg.header = header
            self.depth_pub.publish(depth_msg)

            # Create and publish point cloud
            if self.camera_matrix is not None and self.baseline is not None:
                pointcloud_msg = self._create_pointcloud(
                    depth, header, left_img
                )
                self.pointcloud_pub.publish(pointcloud_msg)

        except Exception as e:
            self.get_logger().error(f"Error in stereo callback: {e}", throttle_duration_sec=5.0)

    def _update_camera_calibration(self, left_info_msg, right_info_msg):
        """Update camera calibration from camera_info messages."""
        try:
            if self.camera_matrix is None:
                # Extract camera matrix from left camera info
                self.camera_matrix = np.array(left_info_msg.k).reshape(3, 3)
                
                # Calculate baseline from camera positions
                # Assuming stereo pair with only horizontal displacement
                left_tx = left_info_msg.p[3]  # Left camera tx (usually 0)
                right_tx = right_info_msg.p[3]  # Right camera tx (usually negative)
                
                # Baseline is the difference in x positions divided by focal length
                if right_tx != 0:
                    self.baseline = -right_tx  # Baseline in camera frame
                else:
                    self.baseline = 0.12  # Default 12cm baseline
                
                self.get_logger().info(
                    f"Camera calibration updated. Baseline: {self.baseline}m"
                )
        except Exception as e:
            self.get_logger().warn(
                f"Failed to extract camera calibration: {e}"
            )

    @torch.no_grad()
    def _run_inference(self, left_img, right_img):
        """Run Foundation Stereo inference on stereo image pair."""
        try:
            # Convert numpy arrays to torch tensors
            left_tensor = torch.from_numpy(left_img).float().to(self.device)
            right_tensor = torch.from_numpy(right_img).float().to(self.device)

            # Add batch dimension and arrange as (B, C, H, W)
            left_tensor = left_tensor.permute(2, 0, 1).unsqueeze(0)
            right_tensor = right_tensor.permute(2, 0, 1).unsqueeze(0)

            # Pad images to be divisible by 32
            padder = InputPadder(left_tensor.shape[-2:], divis_by=32, force_square=False)
            left_tensor, right_tensor = padder.pad(left_tensor, right_tensor)

            # Run inference
            with torch.cuda.amp.autocast(enabled=bool(self.mixed_precision)):
                disparity = self.model(
                    left_tensor,
                    right_tensor,
                    iters=self.iters,
                    test_mode=True,
                    low_memory=self.low_memory,
                )

            # Unpad disparity
            disparity = padder.unpad(disparity)

            # Convert to numpy and squeeze batch dimension
            disparity_np = disparity.cpu().numpy()[0, 0]

            # Calculate depth from disparity
            # depth = (baseline * focal_length) / disparity
            if self.camera_matrix is not None and self.baseline is not None:
                focal_length = self.camera_matrix[0, 0]
                depth_np = np.zeros_like(disparity_np)
                
                # Avoid division by zero
                valid_mask = disparity_np > 0
                depth_np[valid_mask] = (
                    (self.baseline * focal_length) / disparity_np[valid_mask]
                )
            else:
                # If calibration not available, use disparity as proxy
                depth_np = disparity_np.copy()

            return disparity_np, depth_np

        except Exception as e:
            self.get_logger().error(f"Error during inference: {e}")
            raise

    def _create_pointcloud(self, depth, header, left_img):
        """Create PointCloud2 message from depth map and color image."""
        try:
            # Get image dimensions
            h, w = depth.shape

            # Camera matrix parameters
            fx = self.camera_matrix[0, 0]
            fy = self.camera_matrix[1, 1]
            cx = self.camera_matrix[0, 2]
            cy = self.camera_matrix[1, 2]

            # Create meshgrid of pixel coordinates
            x_coords = np.arange(w, dtype=np.float32)
            y_coords = np.arange(h, dtype=np.float32)
            xx, yy = np.meshgrid(x_coords, y_coords)

            # Reproject to 3D using camera intrinsics
            z = depth
            x = (xx - cx) * z / fx
            y = (yy - cy) * z / fy

            # Stack coordinates
            points_3d = np.stack([x, y, z], axis=-1)  # (h, w, 3)
            points_3d = points_3d.reshape(-1, 3)  # (h*w, 3)

            # Get colors from left image
            if left_img.ndim == 3:
                colors = left_img.reshape(-1, 3)
            else:
                colors = np.stack([left_img] * 3, axis=-1).reshape(-1, 3)

            # Filter out invalid points (where depth is 0 or too far)
            valid_mask = (z.reshape(-1) > 0) & (z.reshape(-1) < 100)
            points_3d = points_3d[valid_mask]
            colors = colors[valid_mask]

            # Create PointCloud2 message
            fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="rgb", offset=12, datatype=PointField.UINT32, count=1),
            ]

            # Combine color as RGB
            rgb = (
                colors[:, 0].astype(np.uint32) << 16 |
                colors[:, 1].astype(np.uint32) << 8 |
                colors[:, 2].astype(np.uint32)
            )

            # Create point data
            point_data = np.zeros(
                len(points_3d),
                dtype=[("x", np.float32), ("y", np.float32), ("z", np.float32), ("rgb", np.uint32)]
            )
            point_data["x"] = points_3d[:, 0]
            point_data["y"] = points_3d[:, 1]
            point_data["z"] = points_3d[:, 2]
            point_data["rgb"] = rgb

            # Create PointCloud2 message
            cloud_msg = PointCloud2()
            cloud_msg.header = header
            cloud_msg.height = 1
            cloud_msg.width = len(points_3d)
            cloud_msg.fields = fields
            cloud_msg.is_bigendian = False
            cloud_msg.point_step = 16  # 4 bytes per point * 4 fields
            cloud_msg.row_step = cloud_msg.point_step * cloud_msg.width
            cloud_msg.data = point_data.tobytes()

            return cloud_msg

        except Exception as e:
            self.get_logger().error(f"Error creating point cloud: {e}")
            raise


def main(args=None):
    """Main function to initialize and run the ROS 2 node."""
    rclpy.init(args=args)

    # Create node with intraprocess communication
    node = FoundationStereoInferenceNode()

    # Use SingleThreadedExecutor for intraprocess communication
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Foundation Stereo node...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
