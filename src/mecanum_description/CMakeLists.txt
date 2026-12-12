cmake_minimum_required(VERSION 3.8)
project(mecanum_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  urdf
  config
  launch
  rviz
  worlds
  maps
  models
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/esp32_bridge.py
  scripts/lidar_scan_filter.py
  scripts/astra_object_follower.py
  scripts/astra_dataset_collector.py
  scripts/local_yolo_labeler.py
  scripts/train_custom_yolo.py
  scripts/astra_yolo_object_tracker.py
  scripts/pi5_astra_rgbd_streamer.py
  scripts/find_pi5.py
  scripts/setup_pi5_astra_depth.sh
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_mecanum_algorithms test/test_mecanum_algorithms.py)
  ament_add_pytest_test(
    test_ros2_integration_scenarios test/test_ros2_integration_scenarios.py
  )
endif()

ament_package()
