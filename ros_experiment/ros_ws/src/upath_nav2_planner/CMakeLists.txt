cmake_minimum_required(VERSION 3.16)
project(upath_nav2_planner)
set(CMAKE_CXX_STANDARD 17)
find_package(ament_cmake REQUIRED)
foreach(dep nav2_core nav2_costmap_2d pluginlib rclcpp_lifecycle nav_msgs geometry_msgs diagnostic_msgs tf2_geometry_msgs ament_index_cpp nlohmann_json)
  find_package(${dep} REQUIRED)
endforeach()
add_library(upath_astar_core STATIC src/astar_core.cpp)
set_target_properties(upath_astar_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(upath_astar_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_options(upath_astar_core PRIVATE -Wall -Wextra -Wpedantic)
# This is a private implementation library; its hot helpers are not interposed.
# Permit inlining of Costmap bounds/index and distance helpers in shared builds.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # Match the Python reference's separately rounded cost calculations on FMA-capable CPUs.
  target_compile_options(upath_astar_core PRIVATE -fno-semantic-interposition -ffp-contract=off)
endif()
add_library(upath_planner SHARED src/planner.cpp)
ament_target_dependencies(upath_planner nav2_core nav2_costmap_2d pluginlib rclcpp_lifecycle nav_msgs geometry_msgs diagnostic_msgs tf2_geometry_msgs ament_index_cpp)
target_link_libraries(upath_planner upath_astar_core nlohmann_json::nlohmann_json)
target_compile_options(upath_planner PRIVATE -Wall -Wextra -Wpedantic)
pluginlib_export_plugin_description_file(nav2_core plugin.xml)
install(TARGETS upath_planner upath_astar_core
  EXPORT upath_astar_core_targets
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(upath_astar_core_targets HAS_LIBRARY_TARGET)
install(FILES worker.py model_worker.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(plugin_test test/plugin_test.cpp)
  ament_target_dependencies(plugin_test pluginlib nav2_core)
  if(DEFINED ENV{EXPERIMENT_DIR})
    set(UPATH_EXPERIMENT_ROOT "$ENV{EXPERIMENT_DIR}")
  else()
    get_filename_component(UPATH_EXPERIMENT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
  endif()
  ament_add_gtest(astar_core_test test/astar_core_test.cpp)
  target_link_libraries(astar_core_test upath_astar_core nlohmann_json::nlohmann_json)
  target_compile_definitions(astar_core_test PRIVATE
    UPATH_ASTAR_GOLDEN_DIR="${UPATH_EXPERIMENT_ROOT}/artifacts/golden/upath_astar_python_v1")
endif()
ament_package()
