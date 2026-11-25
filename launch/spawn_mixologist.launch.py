import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro

# Task 3: devono coincidere con ctc_task3_gazebo.py (Z_B, M_SHAKER, M_PAYLOAD_L, P_S, P_G) e con il nome del mondo
BASE_HEIGHT = 0.90               # Z_B: quota della terna b nel mondo Gazebo
M_SHAKER = 0.6                   # massa dello shaker [kg]
M_PAYLOAD_R = M_SHAKER           # carico al TCP del braccio destro (lo tiene da solo)
M_PAYLOAD_L = 0.0                # braccio sinistro a riposo, nessun carico
P_S = (0.30, 0.0, 0.0)           # posizione iniziale dello shaker nella terna b (sul bancone)
P_G = (0.40, -0.20, -0.05)       # base del bicchiere nella terna b (appoggiato sul bancone, z = TABLE_TOP_Z)
TABLE_TOP_Z = -0.05              # piano del bancone nella terna b (xacro: table_top_z)
WORLD = 'empty'


def generate_launch_description():
    pkg_name = 'mixologist_description'
    pkg_share = get_package_share_directory(pkg_name)
    
    xacro_file = os.path.join(pkg_share, 'urdf', 'dual_arm_mixologist.urdf.xacro')
    robot_description_config = xacro.process_file(
        xacro_file, mappings={'base_height': str(BASE_HEIGHT),
                  'payload_r': str(M_PAYLOAD_R),
                  'payload_l': str(M_PAYLOAD_L)})
    robot_urdf = robot_description_config.toxml()

    shaker_xacro = os.path.join(pkg_share, 'urdf', 'shaker.urdf.xacro')
    shaker_urdf = xacro.process_file(shaker_xacro, mappings={'shaker_mass': str(M_SHAKER)}).toxml()
    
    glass_xacro = os.path.join(pkg_share, 'urdf', 'glass.urdf.xacro')
    glass_urdf = xacro.process_file(glass_xacro).toxml()

    # Gazebo risolve package://mixologist_description/... come model://mixologist_description/...:
    # la cartella che CONTIENE il pacchetto (install/<pkg>/share, non la sua sottocartella) deve stare nel resource path.
    set_resource_path = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.dirname(pkg_share))

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{'robot_description': robot_urdf}]
    )
    
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': 'empty.sdf -r --render-engine ogre'}.items()
    )
    
    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description',
                   '-name', 'dual_arm_mixologist',
                   '-z', '0.0'],
        output='screen'
    )
    
    # Shaker: modello cinematico (solo visivo), nome 'shaker' come atteso dallo script, appoggiato sul bancone.
    # Il robot e' a quota BASE_HEIGHT gia' nell'xacro, quindi qui -z resta 0.0 per il robot.
    spawn_shaker = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-string', shaker_urdf,
                   '-name', 'shaker',
                   '-x', str(P_S[0]), '-y', str(P_S[1]), '-z', str(BASE_HEIGHT + P_S[2])],
        output='screen'
    )

    # Bicchiere: solo vetro, modello statico (solo visivo), nome 'glass', appoggiato sul bancone in P_G.
    spawn_glass = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-string', glass_urdf,
                   '-name', 'glass',
                   '-x', str(P_G[0]), '-y', str(P_G[1]), '-z', str(BASE_HEIGHT + P_G[2])],
        output='screen'
    )

    # Servizio con cui lo script sposta lo shaker (~50 Hz)
    set_pose_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[f'/world/{WORLD}/set_pose@ros_gz_interfaces/srv/SetEntityPose'],
        output='screen'
    )

    load_joint_state_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['joint_state_broadcaster'],
        output='screen',
    )
    
    load_right_arm_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['right_arm_effort_controller'],
        output='screen',
    )

    load_left_arm_controller = Node(
        package='controller_manager',
        executable='spawner',
        arguments=['left_arm_effort_controller'],
        output='screen',
    )

    load_controllers_after_spawn = RegisterEventHandler(
        event_handler=OnProcessStart(
            target_action=spawn_entity,
            on_start=[
                load_joint_state_controller,
                load_right_arm_controller,
                load_left_arm_controller
            ]
        )
    )
    
    # Camera di Gazebo davanti al robot (da +X, guarda verso -X), impostata dopo l'avvio della GUI.
    # Se non si sposta, aumenta 'period'.
    set_camera = TimerAction(
        period=5.0,
        actions=[ExecuteProcess(
            cmd=['gz', 'service', '-s', '/gui/move_to/pose',
                 '--reqtype', 'gz.msgs.GUICamera',
                 '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '2000',
                 '--req',
                 'pose: {position: {x: 2.6, y: 0, z: 1.3}, '
                 'orientation: {x: -0.1987, y: 0, z: 0.9801, w: 0}}'],
            output='screen')]
    )

    return LaunchDescription([
        set_resource_path,
        robot_state_publisher,
        gazebo,
        spawn_entity,
        spawn_shaker,
        spawn_glass,
        set_pose_bridge,
        load_controllers_after_spawn,
        set_camera
    ])
