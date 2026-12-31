from setuptools import find_packages, setup

package_name = 'genz_semantic_map'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/genz_semantic_map.yaml']),
        ('share/' + package_name + '/launch', ['launch/semantic_mapping.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Guo',
    maintainer_email='guo@example.com',
    description='3D semantic point cloud fusion for GenZ-LIO + SemMap.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'semantic_cloud_node = genz_semantic_map.semantic_cloud_node:main',
        ],
    },
)
