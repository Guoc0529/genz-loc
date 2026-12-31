#include "localization.hpp"
#include "query_plane.hpp"
#include "query_threads.hpp"

#include <inlier_core/verify.hpp>

#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace genz;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// A ground plane and irregularly spaced vertical returns at several heights.
Cloud scan() {
  std::mt19937 rng(2026);
  std::uniform_real_distribution<double> xy(-32, 32);
  Cloud points(8000 + 120 * 36, 3);
  int i = 0;
  while (i < 8000) points.row(i++) << xy(rng), xy(rng), -1.5;
  for (int j = 0; j < 120; ++j) {
    const double x = xy(rng), y = xy(rng);
    for (int k = 0; k < 36; ++k) points.row(i++) << x, y, 0.7 + 0.16 * k;
  }
  return points;
}

void checkGroundPlane(Cloud points, inlier::InLiERConfig cfg) {
  // Tilt the scan and perturb the ground so the winning plane is not trivial.
  const auto tilt = Eigen::AngleAxisd(0.23, Eigen::Vector3d::UnitY()).toRotationMatrix();
  points = points * tilt;
  std::mt19937 rng(12);
  std::normal_distribution<double> noise(0, 0.05);
  for (Eigen::Index i = 0; i < points.rows(); ++i) points(i, 2) += noise(rng);
  for (int minimum : {200, static_cast<int>(points.rows()) + 1}) {
    cfg.ransac_min_inliers = minimum;
    const auto expected = inlier::RansacPlane(points, cfg.ransac_iters, cfg.ransac_dist_thresh, minimum);
    const auto actual = queryPlane(points, cfg, 2);
    check(actual && expected.normal.isApprox(actual->normal, 1e-12) &&
          expected.point.isApprox(actual->point, 1e-12), "parallel plane differs from InLiER");
    const inlier::Encoder encoder(cfg);
    const auto reference = encoder.Encode(points, expected);
    const auto parallel = encoder.Encode(points, actual);
    check(reference.second.token_id == parallel.second.token_id &&
          reference.first.p.isApprox(parallel.first.p), "parallel encoding changed descriptors");
  }
}

void checkDenseVerification(const std::filesystem::path& dir, const Cloud& cloud, const Cloud& query) {
  Database writer(dir, true, R"({"point_mode":"all_points","N_s":7})", "map", "odom", "body");
  const inlier::Encoder encoder(writer.config());
  const auto [kp, tokens] = encoder.Encode(cloud);
  check(tokens.token_id.size() > static_cast<size_t>(kp.p.rows()), "expected dense retrieval tokens");
  writer.append(0, Pose::Identity(), cloud, kp, tokens.token_id);
  Database db(dir, false, "", "map", "odom", "body");
  Localizer localizer(db);
  MatchSettings settings;
  settings.use_gicp = false;
  const auto result = localizer.query(query, settings);
  check(result.best && result.best->id == 0, "dense retrieval failed");

  // Compare with the full shape-aware encoding used before the optimization.
  const auto& frame = db.frames().at(0);
  const auto query_kp = encoder.Encode(query).first;
  const auto mode = inlier::TokenizeMode::kKeypoints;
  const auto reference = inlier::Verify(
      encoder.Tokenize(query, query_kp, std::nullopt, mode).token_id, query_kp,
      encoder.Tokenize(frame.raw, frame.keypoints, std::nullopt, mode).token_id, frame.keypoints,
      result.candidates.best_shifts.front(), db.config(), settings.verify);
  check(reference.success && result.best->map_body.matrix().isApprox(reference.T_sensor, 1e-10) &&
        std::abs(result.best->rmse - reference.inlier_rmse) < 1e-10, "dense verification changed");
}

void exercise(const std::filesystem::path& dir) {
  Pose pose = Pose::Identity();
  pose.translate(Eigen::Vector3d(3, -2, 1)).rotate(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()));
  check(isKeyframe(Pose::Identity(), pose, 0, 2, 90, 2), "translation gate");
  check(isKeyframe(Pose::Identity(), pose, 0, 10, 10, 2), "rotation gate");
  check(isKeyframe(pose, pose, 2, 2, 10, 2), "time gate");
  check(!isKeyframe(pose, pose, 1, 2, 10, 2), "stationary pose");

  const auto cloud = scan();
  Database writer(dir, true, R"({"ransac_dist_thresh":0.15})", "map", "odom", "body");
  checkGroundPlane(cloud, writer.config());
  const auto [kp, tokens] = inlier::Encoder(writer.config()).Encode(cloud);
  check(tokens.token_id.size() > 32, "synthetic scene needs more tokens");
  check(writer.append(1.25, pose, cloud, kp, tokens.token_id) == 0, "first id");
  Database reader(dir, false, "", "map", "odom", "body");
  const auto& frame = reader.frames().at(0);
  check(frame.pose.isApprox(pose), "pose round trip");
  check(frame.raw.isApprox(cloud, 1e-6), "raw round trip");
  check(frame.keypoints.p.isApprox(kp.p, 1e-6), "keypoints round trip");
  check(frame.keypoints.T_ground.isApprox(kp.T_ground), "ground round trip");
  check(frame.tokens == tokens.token_id, "token round trip");

  Localizer localizer(reader);
  MatchSettings settings;
  settings.verify.min_correspondences = 32;
  settings.verify.inlier_dist_thresh = 0.25;
  settings.verify.min_ransac_inliers = 16;
  settings.verify.min_keypoint_inliers = 8;
  settings.max_error = 1.0;
  // Shift in the sensor's vertical axis to catch a reversed query transform.
  Cloud query = cloud;
  query.col(2).array() -= 0.5;
  checkDenseVerification(dir / "dense", cloud, query);
  Pose expected = pose;
  expected.translate(Eigen::Vector3d(0, 0, 0.5));
  for (const std::string method : {"none", "ICP", "PLANE_ICP", "GICP", "VGICP"}) {
    settings.gicp_type = method;
    settings.use_gicp = method != "none";
    const auto result = localizer.query(query, settings);
    check(result.best && result.best->id == 0, "missing global match");
    const double error = (result.best->map_body.matrix() - expected.matrix()).norm();
    std::cout << method << ": pose error " << error << std::endl;
    check(error < 0.06, "incorrect query-to-map transform");
    check(result.timing.cache_hits == 0, "reused target with a different registration method");
    const auto repeated = localizer.query(query, settings);
    check(repeated.best && repeated.best->id == result.best->id &&
          repeated.best->map_body.isApprox(result.best->map_body, 1e-3), "cached pose differs");
    check(repeated.timing.cache_hits == (settings.use_gicp ? 1u : 0u), "unexpected cache hits");
  }
  settings.downsample = 0.25;
  check(localizer.query(query, settings).timing.cache_hits == 0, "stale downsampling resolution");
  settings.gicp_cache_size = 0;
  check(localizer.query(query, settings).timing.cache_hits == 0, "cache disable ignored");
  check(localizer.query(query, settings).timing.cache_hits == 0, "disabled cache retained targets");
  settings.gicp_type = "GICP";
  settings.query_threads = 1;
#ifdef _OPENMP
  const auto before = omp_get_max_threads();
#endif
  const auto serial = localizer.query(query, settings);
  check(serial.best && serial.best->map_body.isApprox(expected, 1e-3), "single-thread GICP failed");
  bool invalid = false;
  try {
    auto bad = settings;
    bad.gicp_type = "invalid";
    localizer.query(query, bad);
  } catch (const std::invalid_argument&) {
    invalid = true;
  }
  check(invalid, "accepted invalid registration method");
#ifdef _OPENMP
  check(omp_get_max_threads() == before, "query changed the OpenMP thread limit");
#endif
  settings.query_threads = 2;
  settings.verify.min_correspondences = 1000000;
  check(!localizer.query(query, settings).best, "verification gate ignored");

  Database resume(dir, true, "", "map", "odom", "body");
  check(resume.config().ransac_dist_thresh == 0.15, "lost database configuration");
  check(resume.append(3.5, pose, cloud, kp, tokens.token_id) == 1, "resumed id");
  Database two(dir, false, "", "map", "odom", "body", 2);
  check(two.frames().size() == 2, "lost frames");
  Localizer limited(two);
  settings.verify.min_correspondences = 32;
  settings.gicp_type = "GICP";
  settings.gicp_cache_size = 1;
  check(limited.query(query, settings).timing.refinements == 2, "skipped a candidate");
  check(limited.query(query, settings).timing.cache_hits == 0, "cache capacity ignored");
  // A load error on a worker must reach the caller, not terminate the process.
  std::filesystem::rename(dir / "keyframes/000001.npz", dir / "missing.npz");
  bool failed = false;
  try {
    Database broken(dir, false, "", "map", "odom", "body", 2);
  } catch (const std::runtime_error& e) {
    failed = std::string(e.what()).find("000001.npz") != std::string::npos;
  }
  check(failed, "parallel load lost the missing keyframe error");
}
}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() /
      ("genz_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  if (!std::filesystem::create_directory(dir)) return 1;
  try {
    exercise(dir);
    std::filesystem::remove_all(dir);
  } catch (const std::exception& e) {
    std::cerr << e.what() << " in " << dir << '\n';
    return 1;
  }
}
