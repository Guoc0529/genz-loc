# Everything-in-one-container integration for GenZ-LIO + SemMap.
#
# Extends the official SemMap image (ROS 2 Humble + CUDA + TensorRT + grid_map +
# Sophus + DINOv3 deps) with the extra system libraries GenZ-LIO needs, then
# builds the whole ros2_ws inside the container at runtime.
#
# Build the base image first, from the SemMap repo:
#   cd src/sem_map && docker compose --profile desktop build
#
# Then build this image (context = ros2_ws):
#   docker compose -f docker/docker-compose.yaml build

ARG SEM_MAP_IMAGE=sem_map:desktop
FROM ${SEM_MAP_IMAGE}

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
      libpcl-dev \
      libboost-all-dev \
      libeigen3-dev \
      libzip-dev \
      nlohmann-json3-dev \
      libyaml-cpp-dev \
      ros-humble-pcl-ros \
      ros-humble-pcl-conversions \
      ros-humble-tf2-geometry-msgs \
      ros-humble-tf2-sensor-msgs \
      python3-numpy \
    && rm -rf /var/lib/apt/lists/*

USER dev
WORKDIR /genz_ws

CMD ["/bin/bash"]
