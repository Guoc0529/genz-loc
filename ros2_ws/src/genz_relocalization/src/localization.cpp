#include "localization.hpp"
#include "gicp_reduction.hpp"
#include "query_plane.hpp"
#include "query_threads.hpp"

#include <inlier_core/verify.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/util/downsampling_omp.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

// Let small_gicp sample the original matrix without copying every raw point
// into a vector and then a PointCloud with unused normals and covariances.
namespace small_gicp::traits {
template <>
struct Traits<genz::Cloud> {
  static size_t size(const genz::Cloud& cloud) { return cloud.rows(); }
  static Eigen::Vector4d point(const genz::Cloud& cloud, size_t i) {
    return {cloud(i, 0), cloud(i, 1), cloud(i, 2), 1.0};
  }
};
}  // namespace small_gicp::traits

namespace genz {
namespace {
using Registration = small_gicp::RegistrationSetting;

using Points = small_gicp::PointCloud;
using Tree = small_gicp::KdTree<Points>;
using Clock = std::chrono::steady_clock;

Registration registration(const MatchSettings& settings, int threads) {
  Registration reg;
  auto type = settings.gicp_type;
  std::transform(type.begin(), type.end(), type.begin(), [](unsigned char c) { return std::toupper(c); });
  if (type == "GICP") reg.type = Registration::GICP;
  else if (type == "VGICP") reg.type = Registration::VGICP;
  else if (type == "ICP") reg.type = Registration::ICP;
  else if (type == "PLANE_ICP") reg.type = Registration::PLANE_ICP;
  else throw std::invalid_argument("Unknown gicp_type: " + type);
  if (settings.downsample <= 0 || settings.max_corr <= 0) {
    throw std::invalid_argument("gicp_downsample_m and gicp_max_corr_m must be positive");
  }
  reg.max_correspondence_distance = settings.max_corr;
  reg.downsampling_resolution = settings.downsample;
  reg.max_iterations = 64;
  reg.num_threads = threads;
  return reg;
}

// ICP needs coordinates only. Plane ICP uses target normals, while both
// GICP variants use covariances on both sides.
struct PreparedCloud {
  Points::Ptr points;
  Tree::Ptr tree;
};

PreparedCloud preprocess(const Cloud& cloud, const Registration& reg, bool target) {
  auto points = small_gicp::voxelgrid_sampling_omp<Cloud, Points>(
      cloud, reg.downsampling_resolution, reg.num_threads);
  const bool covariance = reg.type == Registration::GICP || reg.type == Registration::VGICP;
  if (points->size() < 10 || (!target && !covariance)) return {points, nullptr};
  auto tree = std::make_shared<Tree>(points, small_gicp::KdTreeBuilderOMP(reg.num_threads));
  if (covariance) {
    small_gicp::estimate_covariances_omp(*points, *tree, 10, reg.num_threads);
  } else if (reg.type == Registration::PLANE_ICP) {
    small_gicp::estimate_normals_omp(*points, *tree, 10, reg.num_threads);
  }
  // PointCloud::resize allocates every attribute at the raw scan size.
  // Do not retain unused buffers in cached targets.
  if (reg.type != Registration::PLANE_ICP) std::vector<Eigen::Vector4d>().swap(points->normals);
  if (!covariance) std::vector<Eigen::Matrix4d>().swap(points->covs);
  return {points, tree};
}
}  // namespace

struct Localizer::Target {
  Id id;
  Registration::RegistrationType type;
  double resolution;
  PreparedCloud cloud;
  small_gicp::GaussianVoxelMap::Ptr voxels;

  Target(Id id, const Cloud& raw, const Registration& reg)
      : id(id), type(reg.type), resolution(reg.downsampling_resolution),
        cloud(preprocess(raw, reg, true)) {
    if (type == Registration::VGICP && cloud.tree) {
      voxels = small_gicp::create_gaussian_voxelmap(*cloud.points, reg.voxel_resolution);
      cloud = {};  // VGICP searches the voxel map directly.
    }
  }
};

struct Localizer::FineMap {
  double resolution = 0.0;
  PreparedCloud cloud;
};

Localizer::~Localizer() = default;

void Localizer::prepareFineMap(double resolution_m, int threads) {
  const QueryThreads qt(threads);
  ensureFineMap(resolution_m, qt.count);
}

bool Localizer::ensureFineMap(double resolution_m, int threads) {
  if (resolution_m <= 0.0 || db_.frames().empty()) return false;
  if (fine_map_ && std::abs(fine_map_->resolution - resolution_m) < 1e-6 && fine_map_->cloud.tree) {
    return true;
  }
  auto merged = std::make_shared<Points>();
  for (const auto& [id, frame] : db_.frames()) {
    (void)id;
    if (frame.raw.rows() < 10) continue;
    auto kf_ds = small_gicp::voxelgrid_sampling_omp<Cloud, Points>(frame.raw, resolution_m, threads);
    if (!kf_ds || kf_ds->empty()) continue;
    const size_t base = merged->points.size();
    merged->points.resize(base + kf_ds->size());
    for (size_t i = 0; i < kf_ds->size(); ++i) {
      const Eigen::Vector3d p = frame.pose * kf_ds->point(i).head<3>();
      merged->points[base + i] = Eigen::Vector4d(p.x(), p.y(), p.z(), 1.0);
    }
  }
  if (merged->size() < 20) return false;
  auto global_ds = small_gicp::voxelgrid_sampling_omp(*merged, resolution_m, threads);
  if (!global_ds || global_ds->size() < 20) return false;
  auto tree = std::make_shared<Tree>(global_ds, small_gicp::KdTreeBuilderOMP(threads));
  small_gicp::estimate_covariances_omp(*global_ds, *tree, 10, threads);
  std::vector<Eigen::Vector4d>().swap(global_ds->normals);
  auto fm = std::make_unique<FineMap>();
  fm->resolution = resolution_m;
  fm->cloud = PreparedCloud{std::move(global_ds), std::move(tree)};
  fine_map_ = std::move(fm);
  return true;
}

bool Localizer::refineAgainstFineMap(const Cloud& cloud, const Pose& init_map_body,
                                     const MatchSettings& settings, int threads,
                                     Pose* out_pose, double* out_rmse) {
  if (!ensureFineMap(settings.fine_downsample, threads)) return false;
  Registration fine_reg;
  fine_reg.type = Registration::GICP;
  fine_reg.downsampling_resolution = settings.fine_downsample;
  fine_reg.max_correspondence_distance = settings.fine_max_corr > 0.0 ? settings.fine_max_corr : 1.0;
  fine_reg.max_iterations = 32;
  fine_reg.translation_eps = 1e-4;
  fine_reg.rotation_eps = 1e-4;
  fine_reg.num_threads = threads;
  auto fine_src = preprocess(cloud, fine_reg, false).points;
  if (!fine_src || fine_src->size() < 20) return false;
  const auto refined = alignTarget(*fine_map_->cloud.points, *fine_src, *fine_map_->cloud.tree,
                                   init_map_body, fine_reg);
  if (!refined.converged || refined.num_inliers < 20 || !std::isfinite(refined.error) ||
      !refined.T_target_source.matrix().allFinite()) {
    return false;
  }
  if (out_pose) *out_pose = refined.T_target_source;
  if (out_rmse) *out_rmse = std::sqrt(std::max(0.0, refined.error) / refined.num_inliers);
  return true;
}

Localizer::Localizer(const Database& database)
    : db_(database), encoder_(db_.config()), matcher_(db_.config()) {
  matcher_.Reserve(db_.frames().size());
  for (const auto& [id, frame] : db_.frames()) matcher_.Add(id, frame.tokens);
  matcher_.Finalize();
  if (db_.config().point_mode == "all_points") {
    // Verify compares only height, radius and azimuth. For dense maps we
    // need one token per keypoint, but no second round of shape PCA.
    auto grid = db_.config();
    grid.point_mode = "keypoints";
    grid.N_s = 1;
    verification_encoder_.emplace(grid);
  }
}

QueryResult Localizer::query(const Cloud& cloud, const MatchSettings& settings) {
  const auto start = Clock::now();
  auto previous = start;
  const auto elapsed = [&]() {
    const auto now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - previous).count();
    previous = now;
    return ms;
  };
  QueryResult result;
  auto& timing = result.timing;
  const QueryThreads threads(settings.query_threads);
  const auto reg = settings.use_gicp ? registration(settings, threads.count) : Registration{};
  const size_t capacity = settings.use_gicp ? std::max(0, settings.gicp_cache_size) : 0;
  while (targets_.size() > capacity) targets_.pop_back();
  auto [keypoints, tokens] = encoder_.Encode(cloud, queryPlane(cloud, db_.config(), threads.count));
  if (tokens.token_id.empty()) throw std::runtime_error("Query produced zero InLiER tokens");
  timing.encode_ms = elapsed();
  const auto shortlist = matcher_.Shortlist(tokens.token_id, {}, settings.mint_top_k, -1.0);
  if (shortlist.ids.empty()) throw std::runtime_error("MINT returned no candidates");
  timing.mint_ms = elapsed();
  auto& beam = result.candidates;
  const int beam_top_k = settings.candidate_nms_radius_m > 0.0
      ? std::min(settings.mint_top_k, std::max(settings.top_k * 4, 20))
      : settings.top_k;
  beam = matcher_.BeamScore(tokens.token_id, shortlist.ids, {}, beam_top_k, -1.0);
  if (beam.ids.empty()) throw std::runtime_error("BEAM returned no candidates");
  if (settings.candidate_nms_radius_m > 0.0 && beam.ids.size() > static_cast<size_t>(settings.top_k)) {
    inlier::BeamResult filtered;
    const size_t limit = static_cast<size_t>(std::max(1, settings.top_k));
    std::vector<bool> picked(beam.ids.size(), false);
    const auto push = [&](size_t idx) {
      picked[idx] = true;
      filtered.ids.push_back(beam.ids[idx]);
      if (idx < beam.scores.size()) filtered.scores.push_back(beam.scores[idx]);
      if (idx < beam.best_shifts.size()) filtered.best_shifts.push_back(beam.best_shifts[idx]);
    };
    for (size_t i = 0; i < beam.ids.size() && filtered.ids.size() < limit; ++i) {
      const auto& p = db_.frames().at(beam.ids[i]).pose.translation();
      bool close = false;
      for (const auto chosen_id : filtered.ids) {
        if ((p - db_.frames().at(chosen_id).pose.translation()).norm() < settings.candidate_nms_radius_m) {
          close = true;
          break;
        }
      }
      if (!close) push(i);
    }
    for (size_t i = 0; i < beam.ids.size() && filtered.ids.size() < limit; ++i) {
      if (!picked[i]) push(i);
    }
    beam = std::move(filtered);
  }

  timing.beam_ms = elapsed();
  // In all_points mode retrieval uses dense tokens. Verify indexes keypoint
  // coordinates, so it must be given a separate token per keypoint.
  if (verification_encoder_) tokens = verification_encoder_->Tokenize(cloud, keypoints);
  const auto& grid = verification_encoder_ ? verification_encoder_->config() : db_.config();

  small_gicp::PointCloud::Ptr source;
  for (size_t i = 0; i < beam.ids.size(); ++i) {
    const auto id = beam.ids[i];
    const auto& frame = db_.frames().at(id);
    inlier::Tokens sparse;
    if (verification_encoder_) sparse = verification_encoder_->Tokenize(frame.raw, frame.keypoints);
    const auto verified = inlier::Verify(
        tokens.token_id, keypoints, verification_encoder_ ? sparse.token_id : frame.tokens, frame.keypoints,
        beam.best_shifts[i], grid, settings.verify);
    timing.verify_ms += elapsed();
    if (!verified.success || !verified.T_sensor.allFinite() ||
        !std::isfinite(verified.keypoint_inlier_ratio) || !std::isfinite(verified.inlier_rmse) ||
        verified.keypoint_inlier_ratio < settings.min_ratio || verified.inlier_rmse > settings.max_rmse) {
      continue;
    }

    Pose db_query(verified.T_sensor);
    double error = verified.inlier_rmse;
    if (settings.use_gicp) {
      // Reuse the processed query for all candidates that pass verification.
      if (!source) source = preprocess(cloud, reg, false).points;
      if (source->size() < 10) {
        timing.prepare_ms += elapsed();
        break;
      }
      // The database is immutable. Reuse only targets built for this sampling
      // resolution and registration method, including the VGICP voxel map.
      const auto hit = std::find_if(targets_.begin(), targets_.end(), [&](const Target& t) {
        return t.id == id && t.type == reg.type && t.resolution == reg.downsampling_resolution;
      });
      if (hit != targets_.end()) {
        targets_.splice(targets_.begin(), targets_, hit);
        ++timing.cache_hits;
      } else {
        targets_.emplace_front(id, frame.raw, reg);
      }
      const auto& target = targets_.front();
      timing.prepare_ms += elapsed();
      if (!target.cloud.tree && !target.voxels) {
        targets_.pop_front();
        continue;
      }
      ++timing.refinements;
      const auto refined = target.voxels
          ? small_gicp::align(*target.voxels, *source, db_query, reg)
          : alignTarget(*target.cloud.points, *source, *target.cloud.tree, db_query, reg);
      if (targets_.size() > capacity) targets_.pop_back();
      timing.align_ms += elapsed();
      if (!refined.converged || !refined.num_inliers || !std::isfinite(refined.error) ||
          !refined.T_target_source.matrix().allFinite()) continue;
      // small_gicp returns a sum of squared residuals, not a per-point error.
      error = std::sqrt(std::max(0.0, refined.error) / refined.num_inliers);
      db_query = refined.T_target_source;
      const double rival_cap = settings.max_error * std::max(1.0, settings.rival_error_factor);
      if (error > settings.max_error) {
        if (settings.keep_verified && error <= rival_cap) {
          result.verified.push_back(Match{id, frame.pose * db_query, error});
        }
        continue;
      }
    }
    const Match match{id, frame.pose * db_query, error};
    if (settings.keep_verified) result.verified.push_back(match);
    if (!result.best || error < result.best->rmse) {
      result.best = match;
    }
  }
  // Optional 2nd fine GICP pass against the unified global prior map to achieve
  // centimeter-level accuracy without single-keyframe bias or occlusion gaps.
  if (result.best && settings.use_gicp && settings.fine_downsample > 0.0 &&
      settings.fine_downsample < settings.downsample) {
    Pose fine_pose = Pose::Identity();
    double fine_rmse = 0.0;
    if (refineAgainstFineMap(cloud, result.best->map_body, settings, threads.count, &fine_pose, &fine_rmse) &&
        (fine_pose.translation() - result.best->map_body.translation()).norm() <= 0.8) {
      result.best->map_body = fine_pose;
    }
  }
  timing.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  return result;
}

std::optional<Id> Localizer::nearestKeyframe(const Eigen::Vector3d& map_xyz, double* distance_m) const {
  if (db_.frames().empty()) return std::nullopt;
  Id best_id = -1;
  double best_dist = std::numeric_limits<double>::infinity();
  for (const auto& [id, frame] : db_.frames()) {
    const double d = (frame.pose.translation() - map_xyz).norm();
    if (d < best_dist) {
      best_dist = d;
      best_id = id;
    }
  }
  if (distance_m) *distance_m = best_dist;
  return best_id >= 0 ? std::optional<Id>(best_id) : std::nullopt;
}

HealthResult Localizer::checkHealth(const Cloud& cloud, const Pose& map_body, const HealthSettings& settings) {
  HealthResult out;
  if (cloud.rows() < 10 || db_.frames().empty()) return out;
  double nearest_dist = std::numeric_limits<double>::infinity();
  const auto nearest = nearestKeyframe(map_body.translation(), &nearest_dist);
  if (!nearest) return out;

  out.valid = true;
  out.nearest_id = *nearest;
  out.nearest_keyframe_m = nearest_dist;
  if (nearest_dist > settings.max_keyframe_dist_m) {
    out.inlier_ratio = 0.0;
    out.median_dist_m = std::numeric_limits<double>::infinity();
    return out;
  }

  const QueryThreads threads(settings.query_threads);
  const double res = std::max(0.05, settings.downsample_m);
  const auto query_ds = small_gicp::voxelgrid_sampling_omp<Cloud, Points>(cloud, res, threads.count);
  if (!query_ds || query_ds->size() < 10) {
    out.valid = false;
    return out;
  }

  // Reuse any cached target KD-tree for this keyframe at matching resolution, or build a lightweight ICP tree.
  const size_t capacity = static_cast<size_t>(std::max(1, settings.gicp_cache_size));
  while (targets_.size() > capacity) targets_.pop_back();
  auto hit = std::find_if(targets_.begin(), targets_.end(), [&](const Target& t) {
    return t.id == *nearest && t.cloud.tree && std::abs(t.resolution - res) < 1e-6;
  });
  if (hit != targets_.end()) {
    targets_.splice(targets_.begin(), targets_, hit);
  } else {
    Registration reg;
    reg.type = Registration::ICP;
    reg.downsampling_resolution = res;
    reg.num_threads = threads.count;
    targets_.emplace_front(*nearest, db_.frames().at(*nearest).raw, reg);
    if (targets_.size() > capacity) targets_.pop_back();
  }
  const auto& tree = targets_.front().cloud.tree;
  if (!tree) {
    out.valid = false;
    return out;
  }

  const Pose T_kf_body = db_.frames().at(*nearest).pose.inverse() * map_body;
  const size_t n = query_ds->size();
  std::vector<double> dists(n, std::numeric_limits<double>::infinity());
  const double thresh_sq = settings.inlier_dist_m * settings.inlier_dist_m;
  size_t inliers = 0;

#pragma omp parallel for num_threads(threads.count) reduction(+ : inliers) schedule(static)
  for (size_t i = 0; i < n; ++i) {
    const Eigen::Vector4d pt_body = query_ds->point(i);
    const Eigen::Vector3d p = T_kf_body * pt_body.head<3>();
    const Eigen::Vector4d q(p.x(), p.y(), p.z(), 1.0);
    size_t k_idx = 0;
    double k_sq_dist = 0.0;
    if (tree->nearest_neighbor_search(q, &k_idx, &k_sq_dist) > 0) {
      dists[i] = std::sqrt(std::max(0.0, k_sq_dist));
      if (k_sq_dist <= thresh_sq) ++inliers;
    }
  }

  out.sample_count = n;
  out.inlier_ratio = static_cast<double>(inliers) / static_cast<double>(n);
  auto mid = dists.begin() + static_cast<std::ptrdiff_t>(n / 2);
  std::nth_element(dists.begin(), mid, dists.end());
  out.median_dist_m = *mid;
  return out;
}

std::optional<Match> Localizer::alignNearPose(const Cloud& cloud, const Pose& hint_map_body,
                                              const MatchSettings& settings, double max_keyframe_dist_m) {
  if (cloud.rows() < 10 || db_.frames().empty()) return std::nullopt;
  std::vector<std::pair<double, Id>> nearby;
  for (const auto& [id, frame] : db_.frames()) {
    const double d = (frame.pose.translation() - hint_map_body.translation()).norm();
    if (d <= max_keyframe_dist_m) nearby.emplace_back(d, id);
  }
  if (nearby.empty()) return std::nullopt;
  std::sort(nearby.begin(), nearby.end());
  if (nearby.size() > 3) nearby.resize(3);

  const QueryThreads threads(settings.query_threads);
  const double max_err = settings.max_error * 1.25;

  // Fast path: when fine global map is enabled and hint is already near the map,
  // align directly against the unified multi-keyframe map to avoid single-keyframe bias.
  if (settings.fine_downsample > 0.0 && ensureFineMap(settings.fine_downsample, threads.count)) {
    Pose fine_pose = Pose::Identity();
    double fine_rmse = 0.0;
    const double max_step = settings.fine_max_corr > 0.0 ? settings.fine_max_corr : 1.0;
    if (refineAgainstFineMap(cloud, hint_map_body, settings, threads.count, &fine_pose, &fine_rmse) &&
        fine_rmse <= max_err &&
        (fine_pose.translation() - hint_map_body.translation()).norm() <= max_step) {
      double kf_dist = 0.0;
      const auto nearest = nearestKeyframe(fine_pose.translation(), &kf_dist);
      if (nearest && kf_dist <= max_keyframe_dist_m) {
        return Match{*nearest, fine_pose, fine_rmse};
      }
    }
  }

  const auto reg = registration(settings, threads.count);
  auto source = preprocess(cloud, reg, false).points;
  if (!source || source->size() < 10) return std::nullopt;

  const size_t capacity = static_cast<size_t>(std::max(1, settings.gicp_cache_size));
  while (targets_.size() > capacity) targets_.pop_back();

  std::optional<Match> best;
  for (const auto& [dist, id] : nearby) {
    (void)dist;
    const auto hit = std::find_if(targets_.begin(), targets_.end(), [&](const Target& t) {
      return t.id == id && t.type == reg.type && t.resolution == reg.downsampling_resolution;
    });
    if (hit != targets_.end()) {
      targets_.splice(targets_.begin(), targets_, hit);
    } else {
      targets_.emplace_front(id, db_.frames().at(id).raw, reg);
      if (targets_.size() > capacity) targets_.pop_back();
    }
    const auto& target = targets_.front();
    if (!target.cloud.tree && !target.voxels) continue;

    const auto& frame = db_.frames().at(id);
    const Pose init_kf_body = frame.pose.inverse() * hint_map_body;
    const auto refined = target.voxels
        ? small_gicp::align(*target.voxels, *source, init_kf_body, reg)
        : alignTarget(*target.cloud.points, *source, *target.cloud.tree, init_kf_body, reg);
    if (!refined.converged || !refined.num_inliers || !std::isfinite(refined.error) ||
        !refined.T_target_source.matrix().allFinite()) {
      continue;
    }
    const double error = std::sqrt(std::max(0.0, refined.error) / refined.num_inliers);
    if (error <= max_err && (!best || error < best->rmse)) {
      best = Match{id, frame.pose * refined.T_target_source, error};
    }
  }
  if (best && settings.fine_downsample > 0.0 && settings.fine_downsample < settings.downsample) {
    Pose fine_pose = Pose::Identity();
    double fine_rmse = 0.0;
    if (refineAgainstFineMap(cloud, best->map_body, settings, threads.count, &fine_pose, &fine_rmse) &&
        (fine_pose.translation() - best->map_body.translation()).norm() <= 0.8) {
      best->map_body = fine_pose;
      best->rmse = fine_rmse;
    }
  }
  return best;
}

bool isKeyframe(const Pose& previous, const Pose& current, double elapsed,
                double translation_m, double rotation_deg, double time_s) {
  const auto rotation = previous.linear().transpose() * current.linear();
  const double angle = std::acos(std::clamp((rotation.trace() - 1.0) * 0.5, -1.0, 1.0));
  return (current.translation() - previous.translation()).norm() >= translation_m ||
         angle * 180.0 / std::acos(-1.0) >= rotation_deg || elapsed >= time_s;
}

}  // namespace genz
