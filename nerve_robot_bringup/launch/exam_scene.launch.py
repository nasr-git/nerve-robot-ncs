"""Full simulated examination, run from the clinician GUI.

Starts the Panda + MoveIt demo, the camera landmark detection, the examination
scene, the simulated probe force sensor, the simulated NCS acquisition, the NCS
analysis, the robot exam node (site_motion, waits for Start) and the clinician GUI.

Arguments:
  patient:=normal|carpal_tunnel|demyelinating|axonal   simulated patient (default normal)
  seed:=7                                              changes the individual patient
  gui:=true|false                                      start the clinician GUI (default true)
  approval:=true|false                                 clinician approves each stimulation
  arm_seed:=0                                          patient arm: 0 nominal, other = different arm
  use_camera:=true|false                               robot targets from camera (or ground truth)
  show_patient:=true|false                             room, patient, probe and live status in RViz
  patient_collision:=true|false                        patient body as MoveIt obstacles (default false)

Without the GUI, start an exam from a terminal with:
  ros2 topic pub --once /exam/command std_msgs/msg/String "{data: start}"
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    panda_launch = os.path.join(
        get_package_share_directory("moveit_resources_panda_moveit_config"),
        "launch", "demo.launch.py")

    args = [
        DeclareLaunchArgument("patient", default_value="normal",
                              description="normal, carpal_tunnel, demyelinating, axonal"),
        DeclareLaunchArgument("seed", default_value="7",
                              description="Random seed of the simulated patient"),
        DeclareLaunchArgument("gui", default_value="true",
                              description="Start the clinician GUI"),
        DeclareLaunchArgument("approval", default_value="true",
                              description="Clinician must approve each stimulation"),
        DeclareLaunchArgument("arm_seed", default_value="0",
                              description="Patient arm: 0 nominal, any other number = different arm"),
        DeclareLaunchArgument("use_camera", default_value="true",
                              description="Robot targets from the camera (false: ground truth)"),
        DeclareLaunchArgument("show_patient", default_value="true",
                              description="Show the table, chair and seated patient in RViz"),
        DeclareLaunchArgument("patient_collision", default_value="false",
                              description="Add the patient's torso, head and upper arm to MoveIt"),
    ]
    arm = {"arm_seed": LaunchConfiguration("arm_seed")}

    landmarks = Node(package="nerve_robot", executable="landmark_node",
                     name="landmark_node", output="screen",
                     parameters=[arm, {"use_camera": LaunchConfiguration("use_camera")}])
    scene_node = Node(package="nerve_robot", executable="scene_node",
                      name="exam_scene", output="screen",
                      parameters=[arm, {"show_patient": LaunchConfiguration("show_patient"),
                                        "patient_collision": LaunchConfiguration("patient_collision")}])
    contact_sensor = Node(package="nerve_robot", executable="contact_sensor_sim",
                          name="contact_sensor_sim", output="screen", parameters=[arm])
    acquisition = Node(package="nerve_robot", executable="ncs_acquisition_sim",
                       name="ncs_acquisition_sim", output="screen",
                       parameters=[arm, {"patient": LaunchConfiguration("patient"),
                                         "seed": LaunchConfiguration("seed")}])
    live_viz = Node(package="nerve_robot", executable="exam_live_viz",
                    name="exam_live_viz", output="screen", parameters=[arm],
                    condition=IfCondition(LaunchConfiguration("show_patient")))
    analysis = Node(package="nerve_robot", executable="ncs_analysis",
                    name="ncs_analysis", output="screen")
    site_motion = Node(package="nerve_robot", executable="site_motion",
                       name="site_motion", output="screen",
                       parameters=[{"require_approval": LaunchConfiguration("approval")}])
    gui = Node(package="nerve_robot", executable="clinician_gui",
               name="clinician_gui", output="screen",
               condition=IfCondition(LaunchConfiguration("gui")))

    return LaunchDescription(args + [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(panda_launch)),
        # give move_group a few seconds to start before adding the scene
        TimerAction(period=3.0, actions=[landmarks, scene_node, contact_sensor,
                                         acquisition, analysis, live_viz]),
        TimerAction(period=5.0, actions=[site_motion, gui]),
    ])
