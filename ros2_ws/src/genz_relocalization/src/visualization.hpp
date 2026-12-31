#pragma once

#include "localization.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

namespace genz {

using CloudMsg = sensor_msgs::msg::PointCloud2;
using Markers = visualization_msgs::msg::MarkerArray;

class Visualization {
 public:
  Visualization(rclcpp::Node& node, const Database& db, std::string map_frame, std::string body_frame);
  bool needsScan(bool localized) const;
  void publishMap();
  void candidates(const inlier::BeamResult& beam, std::optional<Id> selected = {});
  void query(const Cloud& cloud, const rclcpp::Time& stamp);
  void aligned(const Cloud& cloud, const Pose& pose, const rclcpp::Time& stamp);
  void matched(Id id, const rclcpp::Time& stamp);

 private:
  using Publisher = rclcpp::Publisher<CloudMsg>::SharedPtr;
  void preparePrior();
  void publish(const Publisher& pub, const Cloud& cloud, const Pose& pose,
               const std::string& frame, const rclcpp::Time& stamp);

  rclcpp::Node& node_;
  const Database& db_;
  std::string map_frame_, body_frame_;
  Cloud prior_;
  Eigen::Index prior_limit_ = 0, frame_limit_ = 0;
  Publisher query_, aligned_, matched_, prior_map_;
  rclcpp::Publisher<Markers>::SharedPtr keyframes_, candidates_;
};

}  // namespace genz
