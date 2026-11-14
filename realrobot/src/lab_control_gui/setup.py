from glob import glob

from setuptools import find_packages, setup


package_name = "lab_control_gui"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="rvl",
    maintainer_email="rvl@example.com",
    description="Qt control panel for a UR5 and Robotiq 2F gripper.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "control_panel = lab_control_gui.app:main",
            "sam2_pick = lab_control_gui.sam2_pick:main",
        ],
    },
)
