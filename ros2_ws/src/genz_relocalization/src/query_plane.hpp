#pragma once

#include "database.hpp"

#include <inlier_core/plane.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <vector>

namespace genz {

// The encoder accepts a precomputed ground plane. Preserve the pinned InLiER
// RANSAC sample stream, threshold and first-winner tie break. Only hypothesis
// scoring is parallel. The encoder needs the plane, not the per-point mask.
inline std::optional<inlier::Plane> queryPlane(const Cloud& points, const inlier::InLiERConfig& cfg,
                                               int threads) {
  if (threads <= 1 || points.rows() < 3 || cfg.ransac_iters <= 0) return std::nullopt;
  struct Hypothesis {
    Eigen::Vector3d normal;
    double offset;
    Eigen::Index count = 0;
  };
  std::vector<Hypothesis> planes;
  planes.reserve(cfg.ransac_iters);
  std::mt19937_64 rng(0);
  std::uniform_int_distribution<int64_t> pick(0, points.rows() - 1);
  for (int trial = 0; trial < cfg.ransac_iters; ++trial) {
    const auto a = pick(rng);
    auto b = pick(rng);
    while (b == a) b = pick(rng);
    auto c = pick(rng);
    while (c == a || c == b) c = pick(rng);
    const Eigen::Vector3d first = points.row(a);
    const Eigen::Vector3d u = points.row(b).transpose() - first;
    const Eigen::Vector3d v = points.row(c).transpose() - first;
    Eigen::Vector3d normal = u.cross(v);
    const double norm = normal.norm();
    if (norm < 1e-9) continue;
    normal /= norm;
    planes.push_back({normal, -normal.dot(first)});
  }

#pragma omp parallel for num_threads(threads) schedule(static)
  for (int i = 0; i < static_cast<int>(planes.size()); ++i) {
    auto& plane = planes[i];
    Eigen::Index count = 0;
#pragma omp simd reduction(+ : count)
    for (Eigen::Index j = 0; j < points.rows(); ++j) {
      count += std::abs(points.row(j).dot(plane.normal) + plane.offset) < cfg.ransac_dist_thresh;
    }
    plane.count = count;
  }
  const auto best = std::max_element(planes.begin(), planes.end(),
                                     [](const auto& a, const auto& b) { return a.count < b.count; });
  if (best == planes.end() || best->count < cfg.ransac_min_inliers) {
    // Zero trials runs the original PCA fallback directly.
    return inlier::RansacPlane(points, 0, cfg.ransac_dist_thresh, cfg.ransac_min_inliers);
  }
  inlier::Plane result;
  const double sign = best->normal.z() < 0 ? -1.0 : 1.0;
  result.normal = sign * best->normal;
  result.d = sign * best->offset;
  result.point = -result.d * result.normal;
  return result;
}

}  // namespace genz
