from setuptools import find_packages, setup

package_name = 'franka_marker_tracker'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='tatianadoza',
    maintainer_email='tatianadoza@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
	entry_points={
    		'console_scripts': [
        		'aruco_tracker = franka_marker_tracker.aruco_tracker:main',
        'camera_publisher = franka_marker_tracker.camera_publisher:main',
        'object_servo_bridge = franka_marker_tracker.object_servo_bridge:main',	 ],
	},
)
