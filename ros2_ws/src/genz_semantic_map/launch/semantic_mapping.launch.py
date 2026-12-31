"""GenZ-LIO SLAM + SemMap + 3D semantic point cloud fusion.

    ros2 launch genz_semantic_map semantic_mapping.launch.py \\
        genz_config:=default/velodyne.yaml \\
        lidar_topic:=/points_raw imu_topic:=/imu/data \\
        image_topic:=/camera/color/image_raw \\
        camera_info_topic:=/camera/color/camera_info \\
        image_width:=1280 image_height:=720

The camera driver is not started here. SemMap runs in a component container;
GenZ-LIO runs as its own node. The bridge projects SemMap traversability onto
GenZ-LIO's world cloud and publishes /semantic_map/cloud.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument('genz_config', default_value='default/velodyne.yaml',
                              description='GenZ-LIO sensor config (package config/ path)'),
        DeclareLaunchArgument('lidar_topic', default_value=''),
        DeclareLaunchArgument('imu_topic', default_value=''),
        DeclareLaunchArgument('image_topic', default_value='/camera/color/image_raw'),
        DeclareLaunchArgument('camera_info_topic', default_value='/camera/color/camera_info'),
        DeclareLaunchArgument('image_width', default_value='1280'),
        DeclareLaunchArgument('image_height', default_value='720'),
        DeclareLaunchArgument('seg_layer', default_value=''),
        DeclareLaunchArgument('world_frame', default_value='world',
                              description='Output frame of the 3D semantic cloud'),
        DeclareLaunchArgument('sem_world_frame', default_value='camera_init',
                              description='SemMap world frame; must match /Odometry header'),
        DeclareLaunchArgument('base_frame', default_value='body'),
        DeclareLaunchArgument('pose_frame', default_value='camera_init'),
        DeclareLaunchArgument('voxel_size_m', default_value='0.15'),
        DeclareLaunchArgument('output_dir', default_value='/data/semantic_maps'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('genz_rviz', default_value='false'),
        DeclareLaunchArgument('save_on_shutdown', default_value='true'),
    ]

    genz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('genz_lio'), 'launch', 'odometry.launch.py'])),
        launch_arguments={
            'config': LaunchConfiguration('genz_config'),
            'rviz': LaunchConfiguration('genz_rviz'),
            'lidar_topic': LaunchConfiguration('lidar_topic'),
            'imu_topic': LaunchConfiguration('imu_topic'),
        }.items(),
    )

    sem_map = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('sem_map'), 'launch', 'sem_map_camera.launch.py'])),
        launch_arguments={
            'robot': 'genz_lio',
            'image_topic': LaunchConfiguration('image_topic'),
            'camera_info_topic': LaunchConfiguration('camera_info_topic'),
            'image_width': LaunchConfiguration('image_width'),
            'image_height': LaunchConfiguration('image_height'),
            'seg_layer': LaunchConfiguration('seg_layer'),
            'pose_topic': '/Odometry',
            'pointcloud_topic': '/cloud_registered_body',
            'world_frame': LaunchConfiguration('sem_world_frame'),
            'base_frame': LaunchConfiguration('base_frame'),
            'pose_frame': LaunchConfiguration('pose_frame'),
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }.items(),
    )

    bridge = Node(
        package='genz_semantic_map',
        executable='semantic_cloud_node',
        name='genz_semantic_map',
        output='screen',
        parameters=[
            PathJoinSubstitution([
                FindPackageShare('genz_semantic_map'), 'config', 'genz_semantic_map.yaml']),
            {
                'traversability_topic': '/sem_map/traversability',
                'camera_info_topic': LaunchConfiguration('camera_info_topic'),
                'world_frame': LaunchConfiguration('world_frame'),
                'voxel_size_m': ParameterValue(
                    LaunchConfiguration('voxel_size_m'), value_type=float),
                'output_dir': LaunchConfiguration('output_dir'),
                'save_on_shutdown': ParameterValue(
                    LaunchConfiguration('save_on_shutdown'), value_type=bool),
                'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool),
            },
        ],
    )

    return LaunchDescription(args + [genz, sem_map, bridge])
