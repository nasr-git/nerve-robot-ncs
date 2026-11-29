from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    panda_pkg = get_package_share_directory(
        "moveit_resources_panda_moveit_config"
    )

    panda_launch = os.path.join(
        panda_pkg,
        "launch",
        "demo.launch.py"
    )

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(panda_launch)
        )
    ])
