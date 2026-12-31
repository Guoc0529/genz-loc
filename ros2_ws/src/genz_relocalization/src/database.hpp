#pragma once

#include <Eigen/Geometry>
#include <inlier_core/encoder.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace genz {

using Cloud = inlier::Encoder::PointMatrix;
using Pose = Eigen::Isometry3d;
using Id = std::int64_t;
using Tokens = std::vector<std::uint64_t>;

struct Keyframe {
  Pose pose;
  Cloud raw;
  inlier::Keypoints keypoints;
  Tokens tokens;
};

// Version 1 is shared with the original NumPy writer. Mapping opens only
// the manifest, while localization loads and indexes all prior keyframes.
class Database {
 public:
  Database(std::filesystem::path root, bool mapping, const std::string& overrides,
           const std::string& map_frame, const std::string& odom_frame,
           const std::string& body_frame, int load_threads = 4);

  const auto& config() const { return config_; }
  const auto& frames() const { return frames_; }
  Id append(double stamp, const Pose& pose, const Cloud& raw,
            const inlier::Keypoints& keypoints, const Tokens& tokens);

 private:
  std::filesystem::path root_;
  inlier::InLiERConfig config_;
  std::map<Id, Keyframe> frames_;
  Id next_id_ = 0;
};

}  // namespace genz
