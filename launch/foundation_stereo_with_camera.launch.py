"""Launch file for Foundation Stereo with camera driver (example with Basler stereo camera)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from pathlib import Path
import os


def generate_launch_description():
    """Generate launch description with camera driver."""

    # Arguments
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Path to the Foundation Stereo model checkpoint",
    )
    
    camera_config_arg = DeclareLaunchArgument(
        "camera_config",
        default_value="",
        description="Path to camera configuration file",
    )

    # Enable intraprocess communication for better performance
    # Using CycloneDDS by default for intraprocess communication
    enable_intraprocess = SetEnvironmentVariable(
        name="RMW_IMPLEMENTATION",
        value="rmw_cyclonedds_cpp"
    )

    # Foundation Stereo inference node
    foundation_stereo_node = Node(
        package="foundation_stereo_node",
        executable="foundation_stereo_inference_node.py",
        name="foundation_stereo_inference",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("model_path"),
                "device": "cuda",
                "max_disp": 192,
                "iters": 12,
                "low_memory": False,
                "vit_size": "vitl",
                "n_downsample": 2,
                "n_gru_layers": 3,
                "corr_radius": 4,
                "corr_levels": 3,
                "mixed_precision": True,
            }
        ],
        remappings=[
            ("camera/left/image_rect", "camera/left/image_rect"),
            ("camera/left/camera_info", "camera/left/camera_info"),
            ("camera/right/image_rect", "camera/right/image_rect"),
            ("camera/right/camera_info", "camera/right/camera_info"),
        ],
    )

    ld = LaunchDescription()
    
    # Add arguments and environment
    ld.add_action(model_path_arg)
    ld.add_action(camera_config_arg)
    ld.add_action(enable_intraprocess)
    
    # Add Foundation Stereo node
    ld.add_action(foundation_stereo_node)

    return ld
