from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config_arg = DeclareLaunchArgument(
        'system_config',
        default_value=PathJoinSubstitution([
            FindPackageShare('genz_relocalization'), 'config', 'system.yaml'
        ]),
        description='Unified SLAM/localization configuration YAML',
    )
    genz_config_arg = DeclareLaunchArgument(
        'genz_config',
        default_value='default/velodyne.yaml',
        description='GenZ-LIO sensor/config YAML',
    )
    rviz_arg = DeclareLaunchArgument(
        'relocalization_rviz', default_value='true',
        description='Open the relocalization-specific RViz view',
    )
    lidar_topic_arg = DeclareLaunchArgument('lidar_topic', default_value='')
    imu_topic_arg = DeclareLaunchArgument('imu_topic', default_value='')

    genz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('genz_lio'), 'launch', 'odometry.launch.py'
            ])
        ),
        launch_arguments={
            'config': LaunchConfiguration('genz_config'),
            'rviz': 'false',
            'lidar_topic': LaunchConfiguration('lidar_topic'),
            'imu_topic': LaunchConfiguration('imu_topic'),
        }.items(),
    )

    relocalization = Node(
        package='genz_relocalization',
        executable='relocalization_node',
        name='genz_relocalization',
        output='screen',
        parameters=[LaunchConfiguration('system_config')],
    )

    relocalization_rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='genz_relocalization_rviz',
        condition=IfCondition(LaunchConfiguration('relocalization_rviz')),
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('genz_relocalization'), 'rviz', 'relocalization.rviz'
        ])],
        output='screen',
    )

    return LaunchDescription([
        config_arg,
        genz_config_arg,
        rviz_arg,
        lidar_topic_arg,
        imu_topic_arg,
        genz_launch,
        relocalization,
        relocalization_rviz,
    ])
