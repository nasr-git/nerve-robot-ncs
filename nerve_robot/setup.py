import os
from glob import glob

from setuptools import setup

package_name = "nerve_robot"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, package_name + ".ncs"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"),
         glob("config/*.yaml") + glob("config/*.json")),
        (os.path.join("share", package_name, "meshes", "patient"), glob("meshes/patient/*.dae")),
        (os.path.join("share", package_name, "meshes", "patient", "textures"),
         glob("meshes/patient/textures/*.png")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nasr Eddine Slimani",
    maintainer_email="nasreeddineslimani@gmail.com",
    description="Nodes for the robot-assisted median nerve conduction study platform.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "scene_node = nerve_robot.scene_node:main",
            "site_motion = nerve_robot.site_motion:main",
            "contact_sensor_sim = nerve_robot.contact_sensor_sim:main",
            "ncs_acquisition_sim = nerve_robot.ncs_acquisition_sim:main",
            "ncs_analysis = nerve_robot.ncs_analysis:main",
            "clinician_gui = nerve_robot.clinician_gui:main",
            "landmark_node = nerve_robot.landmark_node:main",
            "exam_live_viz = nerve_robot.exam_live_viz:main",
            "train_classifier = nerve_robot.train_classifier:main",
            "evaluation_study = nerve_robot.evaluation_study:main",
        ],
    },
)
