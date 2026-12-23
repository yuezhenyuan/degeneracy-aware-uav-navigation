cmake_minimum_required(VERSION 3.0.2)
project(lidar_nav_sim)
add_compile_options(-std=c++14 -O3)
find_package(catkin REQUIRED COMPONENTS roscpp rospy roslib pcl_ros sensor_msgs geometry_msgs nav_msgs std_msgs diagnostic_msgs message_generation quadrotor_msgs cv_bridge tf2_ros)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)
add_message_files(FILES LocalizationStatus.msg)
generate_messages(DEPENDENCIES std_msgs geometry_msgs nav_msgs)
catkin_package(CATKIN_DEPENDS message_runtime)
# Compile only the CPU LiDAR renderer. The upstream root has CATKIN_IGNORE
# because its utility packages duplicate several packages supplied by EGO.
set(MARSIM_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../MARSIM/local_sensing)
add_executable(marsim_lidar
  ${MARSIM_DIR}/src/pointcloud_render_node.cpp
  ${MARSIM_DIR}/include/ikd-Tree/ikd_Tree.cpp
  ${MARSIM_DIR}/include/FOV_Checker/FOV_Checker.cpp)
target_include_directories(marsim_lidar SYSTEM PRIVATE ${MARSIM_DIR}/include ${catkin_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(marsim_lidar ${catkin_LIBRARIES} ${OpenCV_LIBS} OpenMP::OpenMP_CXX)
add_dependencies(marsim_lidar ${catkin_EXPORTED_TARGETS})
catkin_install_python(PROGRAMS
  scripts/collaboration/status_bridge.py scripts/collaboration/recorder.py scripts/collaboration/recovery_coordinator.py scripts/collaboration/map_snapshot_recorder.py
  scripts/corridor_sim.py scripts/diagnostics.py scripts/experiments.py scripts/visualization.py
  scripts/navigation/transition.py scripts/navigation/transition_geometry.py
  scripts/navigation/normal_scene.py scripts/navigation/lio_predictor.py scripts/navigation/check_navigation.py
  scripts/compat/corridor_scene.py
  scripts/compat/corridor_probe.py
  scripts/compat/corridor_lidar.py
  scripts/compat/scan_geometry.py
  scripts/compat/collect_corridor.py
  scripts/compat/analyze_update_audit.py
  scripts/compat/run_auto_degeneracy.py
  scripts/compat/run_axial_ablation.py
  scripts/compat/run_corridor_comparison.py
  scripts/compat/run_update_audit.py
  scripts/compat/probe_visualization.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
