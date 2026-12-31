#include "visualization.hpp"

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <algorithm>
#include <iomanip>
#include <sstream>

namespace genz {
namespace {
using Marker = visualization_msgs::msg::Marker;

geometry_msgs::msg::Point position(const Pose& pose) {
  geometry_msgs::msg::Point p;
  p.x = pose.translation().x();
  p.y = pose.translation().y();
  p.z = pose.translation().z();
  return p;
}

Eigen::Index stride(Eigen::Index count, Eigen::Index limit) {
  return count > 0 ? 1 + (count - 1) / limit : 1;
}
}  // namespace

Visualization::Visualization(rclcpp::Node& node, const Database& db, std::string map_frame,
                             std::string body_frame)
    : node_(node), db_(db), map_frame_(std::move(map_frame)), body_frame_(std::move(body_frame)) {
  query_ = node.create_publisher<CloudMsg>("/relocalization/query_body", 10);
  aligned_ = node.create_publisher<CloudMsg>("/relocalization/aligned_query", 10);
  matched_ = node.create_publisher<CloudMsg>("/relocalization/matched_map_cloud", 10);
  prior_map_ = node.create_publisher<CloudMsg>("/relocalization/prior_map", 1);
  keyframes_ = node.create_publisher<Markers>("/relocalization/map_keyframes", 10);
  candidates_ = node.create_publisher<Markers>("/relocalization/topk_candidates", 10);
  node.declare_parameter("viz_max_points", 30000);
  node.declare_parameter("viz_map_points_per_keyframe", 1200);
}

bool Visualization::needsScan(bool localized) const {
  return query_->get_subscription_count() || (localized && aligned_->get_subscription_count());
}

void Visualization::preparePrior() {
  const auto limit = std::max<int64_t>(1000, node_.get_parameter("viz_max_points").as_int());
  const auto per_frame = std::max<int64_t>(50, node_.get_parameter("viz_map_points_per_keyframe").as_int());
  if (limit == prior_limit_ && per_frame == frame_limit_) return;

  // Apply the global stride to the concatenated per-keyframe samples without
  // allocating or transforming the full intermediate map.
  Eigen::Index total = 0;
  for (const auto& [id, frame] : db_.frames()) {
    const auto step = stride(frame.raw.rows(), per_frame);
    total += (frame.raw.rows() + step - 1) / step;
  }
  const auto map_step = stride(total, limit);
  prior_.resize((total + map_step - 1) / map_step, 3);
  Eigen::Index row = 0;
  Eigen::Index offset = 0;
  for (const auto& [id, frame] : db_.frames()) {
    const auto step = stride(frame.raw.rows(), per_frame);
    const auto count = (frame.raw.rows() + step - 1) / step;
    while (offset < count) {
      prior_.row(row++) = (frame.pose * frame.raw.row(offset * step).transpose()).transpose();
      offset += map_step;
    }
    offset -= count;
  }
  prior_limit_ = limit;
  frame_limit_ = per_frame;
}

void Visualization::publish(const Publisher& pub, const Cloud& cloud, const Pose& pose,
                            const std::string& frame, const rclcpp::Time& stamp) {
  if (pub->get_subscription_count() == 0 || !cloud.rows()) return;
  const auto limit = std::max<int64_t>(1000, node_.get_parameter("viz_max_points").as_int());
  const auto step = stride(cloud.rows(), limit);
  CloudMsg out;
  out.header.frame_id = frame;
  out.header.stamp = stamp;
  out.height = 1;
  out.is_dense = true;
  sensor_msgs::PointCloud2Modifier modifier(out);
  using Field = sensor_msgs::msg::PointField;
  modifier.setPointCloud2Fields(3, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32);
  modifier.resize((cloud.rows() + step - 1) / step);
  sensor_msgs::PointCloud2Iterator<float> xyz(out, "x");
  for (Eigen::Index i = 0; i < cloud.rows(); i += step, ++xyz) {
    const Eigen::Vector3d p = pose * cloud.row(i).transpose();
    for (int d = 0; d < 3; ++d) xyz[d] = static_cast<float>(p[d]);
  }
  pub->publish(out);
}

void Visualization::query(const Cloud& cloud, const rclcpp::Time& stamp) {
  publish(query_, cloud, Pose::Identity(), body_frame_, stamp);
}

void Visualization::aligned(const Cloud& cloud, const Pose& pose, const rclcpp::Time& stamp) {
  publish(aligned_, cloud, pose, map_frame_, stamp);
}

void Visualization::matched(Id id, const rclcpp::Time& stamp) {
  const auto& frame = db_.frames().at(id);
  publish(matched_, frame.raw, frame.pose, map_frame_, stamp);
}

void Visualization::publishMap() {
  const auto stamp = node_.now();
  if (prior_map_->get_subscription_count()) {
    preparePrior();
    publish(prior_map_, prior_, Pose::Identity(), map_frame_, stamp);
  }
  if (keyframes_->get_subscription_count() == 0) return;
  Markers markers;
  Marker clear;
  clear.header.frame_id = map_frame_;
  clear.header.stamp = stamp;
  clear.ns = "map_keyframe_path";
  clear.action = Marker::DELETE;
  markers.markers.push_back(clear);

  Marker points;
  points.header = clear.header;
  points.ns = "map_keyframes";
  points.id = 1;
  points.type = Marker::POINTS;
  points.pose.orientation.w = 1;
  points.scale.x = points.scale.y = 0.7;
  points.color.r = 0.78f;
  points.color.g = 0.82f;
  points.color.b = 0.88f;
  points.color.a = 0.95f;
  for (const auto& [id, frame] : db_.frames()) points.points.push_back(position(frame.pose));
  markers.markers.push_back(std::move(points));
  keyframes_->publish(markers);
}

void Visualization::candidates(const inlier::BeamResult& beam, std::optional<Id> selected) {
  if (candidates_->get_subscription_count() == 0) return;
  Markers markers;
  Marker clear;
  clear.header.frame_id = map_frame_;
  clear.header.stamp = node_.now();
  clear.action = Marker::DELETEALL;
  markers.markers.push_back(clear);
  for (size_t i = 0; i < beam.ids.size(); ++i) {
    const auto id = beam.ids[i];
    const bool match = selected == id;
    Marker sphere;
    sphere.header = clear.header;
    sphere.ns = "topk_spheres";
    sphere.id = i * 2;
    sphere.type = Marker::SPHERE;
    sphere.pose.position = position(db_.frames().at(id).pose);
    sphere.pose.position.z += 0.6;
    sphere.pose.orientation.w = 1;
    sphere.scale.x = sphere.scale.y = sphere.scale.z = match ? 1.6 : 1.0;
    sphere.color.r = match ? 0.15f : 1.0f;
    sphere.color.g = match ? 0.9f : 0.65f;
    sphere.color.b = match ? 0.25f : 0.1f;
    sphere.color.a = 0.95f;
    markers.markers.push_back(sphere);

    Marker label;
    label.header = sphere.header;
    label.ns = "topk_labels";
    label.id = sphere.id + 1;
    label.type = Marker::TEXT_VIEW_FACING;
    label.pose = sphere.pose;
    label.pose.position.z += 1.4;
    label.scale.z = 1;
    label.color.r = label.color.g = label.color.b = label.color.a = 1;
    std::ostringstream text;
    text << (match ? "MATCH" : "#" + std::to_string(i + 1)) << "  KF" << id
         << "  BEAM=" << std::fixed << std::setprecision(3) << beam.scores[i];
    label.text = text.str();
    markers.markers.push_back(std::move(label));
  }
  candidates_->publish(markers);
}

}  // namespace genz
