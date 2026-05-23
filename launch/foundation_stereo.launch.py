"""Launch file for Foundation Stereo inference node with intraprocess communication."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Generate launch description."""

    # Arguments
    model_path_arg = DeclareLaunchArgument(
        "model_path",
        default_value="",
        description="Path to the Foundation Stereo model checkpoint",
    )
    
    device_arg = DeclareLaunchArgument(
        "device",
        default_value="cuda",
        description="Device to run inference on (cuda or cpu)",
    )
    
    max_disp_arg = DeclareLaunchArgument(
        "max_disp",
        default_value="192",
        description="Maximum disparity in pixels",
    )
    
    iters_arg = DeclareLaunchArgument(
        "iters",
        default_value="12",
        description="Number of GRU iterations",
    )
    
    low_memory_arg = DeclareLaunchArgument(
        "low_memory",
        default_value="false",
        description="Enable low-memory mode",
    )
    
    vit_size_arg = DeclareLaunchArgument(
        "vit_size",
        default_value="vitl",
        description="Vision Transformer size (vits, vitb, vitl)",
    )

    # Enable intraprocess communication
    enable_intraprocess = SetEnvironmentVariable(
        name="RMW_IMPLEMENTATION",
        value="rmw_cyclonedds_cpp"
    )

    # Foundation Stereo node
    foundation_stereo_node = Node(
        package="foundation_stereo_node",
        executable="foundation_stereo_inference_node.py",
        name="foundation_stereo_inference",
        output="screen",
        parameters=[
            {
                "model_path": LaunchConfiguration("model_path"),
                "device": LaunchConfiguration("device"),
                "max_disp": LaunchConfiguration("max_disp"),
                "iters": LaunchConfiguration("iters"),
                "low_memory": LaunchConfiguration("low_memory"),
                "vit_size": LaunchConfiguration("vit_size"),
            }
        ],
        remappings=[
            ("camera/left/image_rect", "camera/left/image_rect"),
            ("camera/left/camera_info", "camera/left/camera_info"),
            ("camera/right/image_rect", "camera/right/image_rect"),
            ("camera/right/camera_info", "camera/right/camera_info"),
            ("disparity", "foundation_stereo/disparity"),
            ("depth", "foundation_stereo/depth"),
            ("point_cloud", "foundation_stereo/point_cloud"),
        ],
    )

    ld = LaunchDescription()
    
    # Add arguments
    ld.add_action(model_path_arg)
    ld.add_action(device_arg)
    ld.add_action(max_disp_arg)
    ld.add_action(iters_arg)
    ld.add_action(low_memory_arg)
    ld.add_action(vit_size_arg)
    
    # Add environment variable for intraprocess communication
    ld.add_action(enable_intraprocess)
    
    # Add node
    ld.add_action(foundation_stereo_node)

    return ld
