cmake_minimum_required(VERSION 3.18)
project(genz_relocalization LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(nlohmann_json REQUIRED)
find_path(ZIP_INCLUDE_DIR zip.h REQUIRED)
find_library(ZIP_LIBRARY zip REQUIRED)
include(cmake/dependencies.cmake)

add_library(relocalization_core STATIC src/database.cpp src/localization.cpp)
target_include_directories(relocalization_core PUBLIC src)
target_include_directories(relocalization_core SYSTEM PRIVATE
  ${ZIP_INCLUDE_DIR} ${libnpy_SOURCE_DIR}/include)
target_link_libraries(relocalization_core PUBLIC inlier_core
  PRIVATE small_gicp nlohmann_json::nlohmann_json ${ZIP_LIBRARY})

add_executable(relocalization_node src/relocalization_node.cpp src/visualization.cpp)
target_link_libraries(relocalization_node relocalization_core)
ament_target_dependencies(relocalization_node
  rclcpp geometry_msgs nav_msgs sensor_msgs std_msgs std_srvs tf2_ros visualization_msgs)

if(BUILD_TESTING)
  enable_testing()
  add_executable(test_localization test/test_localization.cpp)
  target_link_libraries(test_localization PRIVATE relocalization_core)
  add_test(NAME localization COMMAND test_localization)
  set_tests_properties(localization PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
  add_executable(test_recovery test/test_recovery.cpp)
  target_link_libraries(test_recovery PRIVATE relocalization_core)
  add_test(NAME recovery COMMAND test_recovery)
  set_tests_properties(recovery PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
  add_executable(test_point_cloud test/test_point_cloud.cpp)
  target_link_libraries(test_point_cloud relocalization_core)
  ament_target_dependencies(test_point_cloud sensor_msgs)
  add_test(NAME point_cloud COMMAND test_point_cloud)

  # Explicit target only. Timing depends on the machine and current load.
  add_executable(benchmark_localization EXCLUDE_FROM_ALL test/benchmark_localization.cpp)
  target_link_libraries(benchmark_localization PRIVATE relocalization_core)
endif()

install(TARGETS relocalization_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch rviz DESTINATION share/${PROJECT_NAME})
ament_package()
