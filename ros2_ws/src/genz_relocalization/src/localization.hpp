#pragma once

#include "database.hpp"

#include <inlier_core/matcher.hpp>
#include <list>
#include <memory>
#include <optional>

namespace genz {

struct MatchSettings {
  int query_threads = 4;
  int gicp_cache_size = 8;
  int mint_top_k = 50;
  int top_k = 5;
  inlier::VerifyConfig verify;
  double min_ratio = 0.08;
  double max_rmse = 3.0;
  bool use_gicp = true;
  std::string gicp_type = "GICP";
  double max_corr = 5.0;
  double downsample = 0.5;
  double max_error = 4.0;
  double fine_downsample = 0.0;  // >0 enables a 2nd fine GICP pass on the winning match
  double fine_max_corr = 1.0;
  bool keep_verified = false;
  double rival_error_factor = 1.5;
  double candidate_nms_radius_m = 0.0;
};

struct Match {
  Id id;
  Pose map_body;
  double rmse;
};

struct QueryTiming {
  double encode_ms = 0;
  double mint_ms = 0;
  double beam_ms = 0;
  double verify_ms = 0;
  double prepare_ms = 0;
  double align_ms = 0;
  double total_ms = 0;
  size_t cache_hits = 0;
  size_t refinements = 0;
};

struct QueryResult {
  QueryTiming timing;
  inlier::BeamResult candidates;
  std::optional<Match> best;
  std::vector<Match> verified;
};

struct HealthSettings {
  double inlier_dist_m = 0.5;
  double max_keyframe_dist_m = 15.0;
  double downsample_m = 0.5;
  int query_threads = 4;
  int gicp_cache_size = 8;
};

struct HealthResult {
  bool valid = false;
  Id nearest_id = -1;
  double nearest_keyframe_m = 0.0;
  double inlier_ratio = 0.0;
  double median_dist_m = 0.0;
  size_t sample_count = 0;
};

class Localizer {
 public:
  explicit Localizer(const Database& database);
  ~Localizer();
  void prepareFineMap(double resolution_m, int threads = 4);
  QueryResult query(const Cloud& cloud, const MatchSettings& settings);
  HealthResult checkHealth(const Cloud& cloud, const Pose& map_body, const HealthSettings& settings);
  std::optional<Match> alignNearPose(const Cloud& cloud, const Pose& hint_map_body,
                                     const MatchSettings& settings, double max_keyframe_dist_m = 15.0);
  std::optional<Id> nearestKeyframe(const Eigen::Vector3d& map_xyz, double* distance_m = nullptr) const;

 private:
  struct Target;
  struct FineMap;
  bool ensureFineMap(double resolution_m, int threads);
  bool refineAgainstFineMap(const Cloud& cloud, const Pose& init_map_body, const MatchSettings& settings,
                            int threads, Pose* out_pose, double* out_rmse);
  std::list<Target> targets_;
  std::unique_ptr<FineMap> fine_map_;
  const Database& db_;
  inlier::Encoder encoder_;
  std::optional<inlier::Encoder> verification_encoder_;
  inlier::Matcher matcher_;
};

bool isKeyframe(const Pose& previous, const Pose& current, double elapsed,
                double translation_m, double rotation_deg, double time_s);

}  // namespace genz
