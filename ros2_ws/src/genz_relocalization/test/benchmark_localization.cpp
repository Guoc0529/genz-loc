#include "localization.hpp"
#include "query_threads.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace genz;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Each scene has five nearby map frames and four independent noisy scans.
Cloud scan(int scene, double x, double y, int seed) {
  std::mt19937 rng(1300 + scene);
  std::uniform_real_distribution<double> xy(-40, 40);
  std::normal_distribution<double> noise(0, 0.02);
  Cloud cloud(26000 + 200 * 72, 3);
  int row = 0;
  while (row < 26000) cloud.row(row++) << xy(rng), xy(rng), -1.6 + noise(rng);
  for (int i = 0; i < 200; ++i) {
    const double px = xy(rng), py = xy(rng);
    for (int j = 0; j < 72; ++j) {
      cloud.row(row++) << px + noise(rng), py + noise(rng), 0.6 + j * 0.128 + noise(rng);
    }
  }
  std::mt19937 sensor(480 + seed);
  for (Eigen::Index i = 0; i < cloud.rows(); ++i) {
    cloud(i, 2) += 0.4 * noise(sensor);
    cloud(i, 1) += 0.5 * noise(sensor) - y;
    cloud(i, 0) += 0.5 * noise(sensor) - x;
  }
  return cloud;
}

void report(const char* label, std::vector<double> times) {
  std::sort(times.begin(), times.end());
  const auto quantile = [&](double fraction) {
    const double index = fraction * (times.size() - 1);
    const auto lo = static_cast<size_t>(index);
    return times[lo] + (times[lo + 1] - times[lo]) * (index - lo);
  };
  std::cout << label << " n=" << times.size() << " median_ms=" << quantile(0.5)
            << " p95_ms=" << quantile(0.95) << '\n';
}

void benchmark(const fs::path& dir, const MatchSettings& settings) {
  const QueryThreads threads(settings.query_threads);
  Database writer(dir, true, "", "map", "odom", "body");
  const inlier::Encoder encoder(writer.config());
  for (int id = 0; id < 60; ++id) {
    const int scene = id / 5;
    const double x = (id % 5 - 2) * 0.45;
    const auto cloud = scan(scene, x, 0, id);
    const auto [kp, tokens] = encoder.Encode(cloud);
    auto pose = Pose::Identity();
    pose.translation() << 100 * scene + x, 0, 0;
    writer.append(id, pose, cloud, kp, tokens.token_id);
  }

  std::vector<double> load, all, first, repeat;
  size_t hits = 0, refinements = 0;
  double max_error = 0;
  for (int run = 0; run < 3; ++run) {
    const auto start = Clock::now();
    Database db(dir, false, "", "map", "odom", "body", threads.count);
    Localizer localizer(db);
    load.push_back(elapsed(start));
    for (int i = 0; i < 48; ++i) {
      const int scene = i / 4;
      const double x = 0.12 + (i % 4) * 0.14;
      const auto query = scan(scene, x, -0.15, 120 + i);
      const auto begin = Clock::now();
      const auto result = localizer.query(query, settings);
      all.push_back(elapsed(begin));
      (i % 4 == 0 ? first : repeat).push_back(all.back());
      hits += result.timing.cache_hits;
      refinements += result.timing.refinements;
      if (!result.best || result.best->id / 5 != scene) throw std::runtime_error("incorrect scene");
      const Eigen::Vector3d expected(100 * scene + x, -0.15, 0);
      const double error = (result.best->map_body.translation() - expected).norm();
      if (!std::isfinite(error) || error > 0.05) throw std::runtime_error("incorrect translation");
      max_error = std::max(max_error, error);
    }
  }
  std::cout << std::fixed << std::setprecision(3) << "threads=" << threads.count
            << " cache_size=" << settings.gicp_cache_size << " cache_hits=" << hits << '/'
            << refinements << " max_translation_mm=" << 1000 * max_error << '\n';
  report("load", load);
  report("query", all);
  report("first_in_scene", first);
  report("repeat_in_scene", repeat);
}
}  // namespace

int main(int argc, char** argv) {
  const auto dir = fs::temp_directory_path() /
      ("genz_benchmark_" + std::to_string(Clock::now().time_since_epoch().count()));
  if (!fs::create_directory(dir)) return 1;
  try {
    MatchSettings settings;
    settings.verify.min_correspondences = 32;
    settings.verify.min_ransac_inliers = 16;
    settings.verify.min_keypoint_inliers = 8;
    settings.max_error = 1.0;
    if (argc > 1) settings.query_threads = std::stoi(argv[1]);
    if (argc > 2) settings.gicp_cache_size = std::stoi(argv[2]);
    if (argc > 3 || settings.query_threads < 1 || settings.gicp_cache_size < 0) {
      throw std::invalid_argument("usage: benchmark_localization [threads] [cache_size]");
    }
    benchmark(dir, settings);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    fs::remove_all(dir);
    return 1;
  }
  fs::remove_all(dir);
}
