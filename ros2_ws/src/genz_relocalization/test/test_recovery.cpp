#include "initial_confirmation.hpp"
#include "localization.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace genz;

void check(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

Cloud makeScene(unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> xy(-30.0, 30.0);
  Cloud pts(2500 + 220 * 30, 3);
  int i = 0;
  while (i < 2500) pts.row(i++) << xy(rng), xy(rng), -1.5;
  for (int j = 0; j < 220; ++j) {
    const double x = xy(rng), y = xy(rng);
    for (int k = 0; k < 30; ++k) pts.row(i++) << x, y, 0.5 + 0.18 * k;
  }
  return pts;
}

Pose makePose(double x, double y, double z, double yaw_deg = 0.0) {
  Pose p = Pose::Identity();
  p.translate(Eigen::Vector3d(x, y, z));
  p.rotate(Eigen::AngleAxisd(yaw_deg * std::acos(-1.0) / 180.0, Eigen::Vector3d::UnitZ()));
  return p;
}

void testConfirmation() {
  ConfirmationConfig cfg;
  cfg.min_votes = 2;
  cfg.max_gap_s = 0.5;
  cfg.trans_tol_m = 0.35;
  cfg.rot_tol_deg = 3.0;
  cfg.rival_ratio = 1.15;
  cfg.rival_dist_m = 1.5;
  cfg.conflict_cooldown_s = 1.0;
  cfg.conflict_jump_m = 3.0;
  InitialConfirmation conf(cfg);

  // 1. Ambiguous rival slightly above max_error (included via keep_verified) must block vote.
  QueryResult ambig;
  ambig.best = Match{10, makePose(10.0, 0.0, 0.0), 1.18};
  ambig.verified = {*ambig.best, Match{40, makePose(40.0, 0.0, 0.0), 1.24}};  // 1.24 / 1.18 = 1.05 <= 1.15
  auto d = conf.observe(1000000000LL, makePose(0.0, 0.0, 0.0), ambig);
  check(!d.accepted && std::string(d.reason) == "ambiguous" && d.rival == 40, "failed to reject close rival");

  // 2. Nearby keyframe from the same place is NOT a rival.
  QueryResult same_place;
  same_place.best = Match{10, makePose(10.0, 0.0, 0.0), 1.10};
  same_place.verified = {*same_place.best, Match{11, makePose(10.3, 0.1, 0.0), 1.12}};
  d = conf.observe(1100000000LL, makePose(1.0, 0.0, 0.0), same_place);
  check(!d.accepted && std::string(d.reason) == "pending" && d.votes == 1, "expected pending vote 1");

  // 3. Motion-consistent second scan confirms.
  QueryResult step2;
  step2.best = Match{10, makePose(10.5, 0.0, 0.0), 1.08};
  step2.verified = {*step2.best};
  d = conf.observe(1200000000LL, makePose(1.5, 0.0, 0.0), step2);
  check(d.accepted && std::string(d.reason) == "confirmed" && d.votes == 2 && d.delta_m < 1e-6,
        "expected confirmed on motion-consistent scan");

  // 4. Large jump conflict triggers cooldown and prevents immediate fluke confirmation.
  conf.reset();
  d = conf.observe(2000000000LL, makePose(0.0, 0.0, 0.0), same_place);
  check(std::string(d.reason) == "pending", "vote 1 before conflict");
  QueryResult jumped;
  jumped.best = Match{40, makePose(40.0, 0.0, 0.0), 1.18};
  jumped.verified = {*jumped.best};
  d = conf.observe(2100000000LL, makePose(0.2, 0.0, 0.0), jumped);
  check(!d.accepted && std::string(d.reason) == "conflict" && d.delta_m > 25.0, "expected large-jump conflict");

  // Next scan 0.1s later (inside 1.0s cooldown) must NOT confirm even if consistent with jumped vote.
  QueryResult jumped2;
  jumped2.best = Match{40, makePose(40.2, 0.0, 0.0), 1.17};
  jumped2.verified = {*jumped2.best};
  d = conf.observe(2200000000LL, makePose(0.4, 0.0, 0.0), jumped2);
  check(!d.accepted && std::string(d.reason) == "cooldown", "cooldown failed to suppress post-conflict confirmation");

  // After cooldown expires (> 3.1s), consistent scans confirm cleanly.
  QueryResult post1, post2;
  post1.best = Match{10, makePose(12.0, 0.0, 0.0), 1.05};
  post1.verified = {*post1.best};
  post2.best = Match{10, makePose(12.3, 0.0, 0.0), 1.04};
  post2.verified = {*post2.best};
  d = conf.observe(3200000000LL, makePose(2.0, 0.0, 0.0), post1);
  check(!d.accepted && std::string(d.reason) == "pending", "post-cooldown vote 1");
  d = conf.observe(3300000000LL, makePose(2.3, 0.0, 0.0), post2);
  check(d.accepted && std::string(d.reason) == "confirmed", "post-cooldown confirm");
}

void testHealthAndAlignAndNms(const std::filesystem::path& dir) {
  const Cloud scene = makeScene(20261229);
  Database writer(dir, true, R"({"ransac_dist_thresh":0.15})", "map", "camera_init", "body");
  const auto [kp, tokens] = inlier::Encoder(writer.config()).Encode(scene);
  // Two keyframes at bay 0 (0.5m apart) and one keyframe at bay +30m (identical structure!).
  const Pose p0 = makePose(0.0, 0.0, 0.0);
  const Pose p1 = makePose(0.5, 0.0, 0.0);
  const Pose p2 = makePose(0.0, 30.0, 0.0);
  writer.append(0.0, p0, scene, kp, tokens.token_id);
  writer.append(1.0, p1, scene, kp, tokens.token_id);
  writer.append(2.0, p2, scene, kp, tokens.token_id);

  Database reader(dir, false, "", "map", "camera_init", "body");
  Localizer loc(reader);

  // 1. Health check: true pose is high overlap; shifted/flipped/off-map poses drop sharply.
  HealthSettings hs;
  hs.inlier_dist_m = 0.5;
  hs.max_keyframe_dist_m = 15.0;
  hs.downsample_m = 0.5;
  hs.query_threads = 2;

  const auto h_good = loc.checkHealth(scene, p0, hs);
  check(h_good.valid && h_good.inlier_ratio > 0.90 && h_good.median_dist_m < 0.25, "true pose should be healthy");

  const auto h_drift = loc.checkHealth(scene, makePose(4.0, 0.0, 0.0), hs);
  check(h_drift.valid && h_drift.inlier_ratio < 0.50, "4m drifted pose should fail health");

  const auto h_flip = loc.checkHealth(scene, makePose(0.0, 0.0, 0.0, 180.0), hs);
  check(h_flip.valid && h_flip.inlier_ratio < 0.50, "180deg flipped pose should fail health");

  const auto h_offmap = loc.checkHealth(scene, makePose(0.0, 100.0, 0.0), hs);
  check(h_offmap.valid && h_offmap.inlier_ratio == 0.0, "off-map pose should return 0 overlap");

  // 2. alignNearPose (/initialpose local GICP snap from 1.2m / 8deg rough hint).
  MatchSettings ms;
  ms.query_threads = 2;
  ms.use_gicp = true;
  ms.gicp_type = "GICP";
  ms.max_corr = 5.0;
  ms.downsample = 0.5;
  ms.max_error = 1.5;
  const Pose rough_hint = makePose(-0.8, -0.6, 0.0, 8.0);
  const auto snapped = loc.alignNearPose(scene, rough_hint, ms, 15.0);
  check(snapped.has_value() && (snapped->id == 0 || snapped->id == 1), "alignNearPose failed to converge from rough hint");
  const double snap_err = (snapped->map_body.translation() - reader.frames().at(snapped->id).pose.translation()).norm();
  check(snap_err < 0.15, "alignNearPose did not snap accurately to true pose");

  // 3. Spatial NMS with top_k=2 must select one from bay 0 (id 0 or 1) AND bay +30m (id 2),
  // rather than wasting both slots on id 0 and id 1!
  ms.top_k = 2;
  ms.candidate_nms_radius_m = 3.0;
  ms.keep_verified = true;
  ms.rival_error_factor = 1.5;
  const auto qres = loc.query(scene, ms);
  check(qres.best.has_value(), "query with NMS failed");
  bool saw_bay0 = false, saw_bay30 = false;
  for (const auto& m : qres.verified) {
    if (m.id == 0 || m.id == 1) saw_bay0 = true;
    if (m.id == 2) saw_bay30 = true;
  }
  check(saw_bay0 && saw_bay30, "spatial NMS failed to pit spatially distinct bays against each other");

  // And InitialConfirmation must detect that bay 0 and bay 30 are ambiguous rivals!
  ConfirmationConfig ccfg;
  ccfg.rival_ratio = 1.15;
  ccfg.rival_dist_m = 1.5;
  InitialConfirmation conf(ccfg);
  const auto dec = conf.observe(1000000000LL, Pose::Identity(), qres);
  check(!dec.accepted && std::string(dec.reason) == "ambiguous",
        "confirmation should reject symmetric 30m bays as ambiguous");
}
}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path() /
      ("genz_recovery_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  if (!std::filesystem::create_directory(dir)) return 1;
  try {
    testConfirmation();
    testHealthAndAlignAndNms(dir);
    std::filesystem::remove_all(dir);
    std::cout << "All recovery, health check, NMS, and /initialpose unit tests passed.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << " in " << dir << '\n';
    return 1;
  }
}
