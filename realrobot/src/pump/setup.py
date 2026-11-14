from glob import glob
from setuptools import find_packages, setup


package_name = "lfp101st_pump"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    py_modules=["irs42_test"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=False,
    maintainer="rvl",
    maintainer_email="rvl@todo.todo",
    description="Safe ROS 2 water dosing node for LFP101ST and IRS42.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "pump_node = lfp101st_pump.pump_node:main",
        ],
    },
)
