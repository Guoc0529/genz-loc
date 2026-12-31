include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# Use only the native InLiER subproject. The top-level project builds pybind11.
# Pin nanoflann as well: Humble's older headers lack SearchParameters.
FetchContent_Declare(nanoflann
  SOURCE_SUBDIR include
  URL https://codeload.github.com/jlblancoc/nanoflann/tar.gz/refs/tags/v1.6.2
  URL_HASH SHA256=c1b8f2e4d32c040249dad14a89dd03c5106a8c56f3e9ca4e60a0836a59259c0c)
FetchContent_Declare(inlier
  URL https://codeload.github.com/LTU-RAI/InLiER/tar.gz/d9777eb77884d9891a57e08d98fbf77cb0c2b6ee
  URL_HASH SHA256=85cec53155de99b8db021051fdd0ecc61bcb80a7aaf689d8a44658db4bcc7ebf
  SOURCE_SUBDIR cpp/inlier_core)
FetchContent_Declare(small_gicp
  URL https://codeload.github.com/koide3/small_gicp/tar.gz/refs/tags/v1.0.1
  URL_HASH SHA256=5aa0bc4f1a1d8c749f520315bbfbf57b6d4184d3c5452aa2567920876f65cb50)
FetchContent_Declare(libnpy
  URL https://codeload.github.com/llohse/libnpy/tar.gz/b56cf00cc40ab7b18bcc9fdba79daab2375c10cc
  URL_HASH SHA256=842cdd8f898ba2d3a8a0689909b4e865564c39f297a656ac5653728b36034f83)

# Do not install third-party headers or CMake exports into the ROS overlay.
function(add_native_dependencies)
  set(CMAKE_DISABLE_FIND_PACKAGE_nanoflann TRUE)
  FetchContent_MakeAvailable(nanoflann)
  add_library(nanoflann::nanoflann INTERFACE IMPORTED)
  target_include_directories(nanoflann::nanoflann INTERFACE ${nanoflann_SOURCE_DIR}/include)
  set(BUILD_SHARED_LIBS OFF)
  FetchContent_MakeAvailable(inlier small_gicp)
  set_property(DIRECTORY "${inlier_SOURCE_DIR}/cpp/inlier_core" PROPERTY EXCLUDE_FROM_ALL TRUE)
  set_property(DIRECTORY "${small_gicp_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
  install(FILES "${inlier_SOURCE_DIR}/LICENSE" DESTINATION share/${PROJECT_NAME}/licenses RENAME InLiER)
  install(FILES "${nanoflann_SOURCE_DIR}/COPYING" DESTINATION share/${PROJECT_NAME}/licenses RENAME nanoflann)
  install(FILES "${small_gicp_SOURCE_DIR}/LICENSE" DESTINATION share/${PROJECT_NAME}/licenses RENAME small_gicp)
endfunction()

add_native_dependencies()
FetchContent_MakeAvailable(libnpy)
install(FILES "${libnpy_SOURCE_DIR}/LICENSE" DESTINATION share/${PROJECT_NAME}/licenses RENAME libnpy)
