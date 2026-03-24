from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    yolo_node = Node(
        package='rpi_cam',
        executable='yolo_bottle',
        name='yolo_bottle',
        output='screen',
        respawn=True,
        respawn_delay=2.0,
    )

    lidar_node = Node(
        package='rpi_control',
        executable='lidar_reader',
        name='lidar_reader',
        output='screen',
        respawn=True,
        respawn_delay=2.0,
    )

    return LaunchDescription([
        yolo_node,
        lidar_node
    ])