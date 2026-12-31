#include "database.hpp"
#include "query_threads.hpp"

#include <nlohmann/json.hpp>
#include <npy.hpp>
#include <zip.h>

#include <algorithm>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace inlier {
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(
    InLiERConfig, N_h, z_min, z_max, r_max, N_r, N_a, N_s, cell_size, xy_max, window,
    max_kp_per_slice, max_kp_total, ransac_iters, ransac_dist_thresh, ransac_min_inliers,
    point_mode, shape_radius, shape_min_neighbors)
}  // namespace inlier

namespace genz {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

inlier::InLiERConfig parseConfig(const Json& options) {
  Json defaults = inlier::InLiERConfig{};
  if (!options.is_object()) throw std::invalid_argument("InLiER config must be a JSON object");
  for (auto it = options.begin(); it != options.end(); ++it) {
    if (!defaults.contains(it.key())) {
      throw std::invalid_argument("Unknown InLiER option: " + it.key());
    }
    defaults[it.key()] = it.value();
  }
  const auto c = defaults.get<inlier::InLiERConfig>();
  if (c.N_h < 1 || c.N_h > 64 || c.N_a <= 0 || c.N_r <= 0 || c.N_a > 32768 ||
      c.N_r > 32768 || (c.N_s != 1 && c.N_s != 3 && c.N_s != 5 && c.N_s != 7) ||
      c.cell_size <= 0 || c.xy_max <= 0 || c.r_max <= 0 || c.z_min >= c.z_max ||
      c.window <= 0 || c.max_kp_per_slice <= 0 || c.max_kp_total <= 0) {
    throw std::invalid_argument("Invalid InLiER grid or keypoint parameters");
  }
  return c;
}

std::uint64_t tokenRange(const inlier::InLiERConfig& c) {
  return static_cast<std::uint64_t>(c.N_h) * c.N_r * c.N_s * c.N_a;
}

Json readManifest(const fs::path& root) {
  std::ifstream file(root / "manifest.json");
  if (!file) throw std::runtime_error("Cannot read " + (root / "manifest.json").string());
  auto manifest = Json::parse(file);
  if (manifest.value("format_version", 1) != 1 || !manifest.at("keyframes").is_array()) {
    throw std::runtime_error("Unsupported relocalization manifest");
  }
  return manifest;
}

void writeManifest(const fs::path& root, const Json& data) {
  const auto tmp = root / "manifest.json.tmp";
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(tmp);
  out << std::setw(2) << data << '\n';
  out.close();
  fs::rename(tmp, root / "manifest.json");
}

using Archive = std::unique_ptr<zip_t, decltype(&zip_discard)>;

Archive openArchive(const fs::path& path, int flags) {
  Archive archive(zip_open(path.c_str(), flags, nullptr), zip_discard);
  if (!archive) throw std::runtime_error("Cannot open keyframe: " + path.string());
  return archive;
}

std::istringstream readArray(zip_t* archive, const char* name) {
  zip_stat_t info;
  if (zip_stat(archive, name, 0, &info) < 0 || !(info.valid & ZIP_STAT_SIZE)) {
    throw std::runtime_error(std::string("Missing keyframe field: ") + name);
  }
  std::unique_ptr<zip_file_t, decltype(&zip_fclose)> file(zip_fopen(archive, name, 0), zip_fclose);
  std::string bytes(info.size, '\0');
  if (!file || zip_fread(file.get(), bytes.data(), info.size) != static_cast<zip_int64_t>(info.size)) {
    throw std::runtime_error(std::string("Cannot read keyframe field: ") + name);
  }
  return std::istringstream(bytes);
}

// NumPy preserves Fortran layout for Eigen arrays exported via pybind11.
template <class Scalar>
Eigen::MatrixXd readMatrix(zip_t* archive, const char* name, std::size_t cols, std::size_t rows = 0) {
  auto stream = readArray(archive, name);
  const auto a = npy::read_npy<Scalar>(stream);
  if (a.shape.size() != 2 || a.shape[1] != cols || !a.shape[0] || (rows && a.shape[0] != rows)) {
    throw std::runtime_error(std::string("Invalid keyframe shape: ") + name);
  }
  using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
  Eigen::MatrixXd result;
  if (a.fortran_order) {
    result = Eigen::Map<const Matrix>(a.data.data(), a.shape[0], cols).template cast<double>();
  } else {
    result = Eigen::Map<const Matrix>(a.data.data(), cols, a.shape[0]).transpose().template cast<double>();
  }
  if (!result.allFinite()) throw std::runtime_error(std::string("Non-finite keyframe field: ") + name);
  return result;
}

Keyframe loadFrame(const fs::path& path, const inlier::InLiERConfig& config) {
  auto archive = openArchive(path, ZIP_RDONLY);
  Keyframe frame;
  frame.pose.matrix() = readMatrix<double>(archive.get(), "pose.npy", 4, 4);
  frame.raw = readMatrix<float>(archive.get(), "raw.npy", 3);
  frame.keypoints.p = readMatrix<float>(archive.get(), "keypoints.npy", 3);
  frame.keypoints.T_ground = readMatrix<double>(archive.get(), "T_ground.npy", 4, 4);

  auto stream = readArray(archive.get(), "tokens.npy");
  const auto header = npy::parse_header(npy::read_header(stream));
  if (header.shape.size() != 1 || header.shape[0] == 0 ||
      (config.point_mode == "keypoints" && header.shape[0] != static_cast<size_t>(frame.keypoints.p.rows()))) {
    throw std::runtime_error("Expected one InLiER token per keypoint in " + path.string());
  }
  stream.seekg(0);
  if (header.dtype.itemsize == 4) {
    const auto a = npy::read_npy<std::uint32_t>(stream);
    frame.tokens.assign(a.data.begin(), a.data.end());
  } else {
    frame.tokens = npy::read_npy<std::uint64_t>(stream).data;
  }
  // Matcher::Finalize uses these ids as direct histogram indices.
  if (*std::max_element(frame.tokens.begin(), frame.tokens.end()) >= tokenRange(config)) {
    throw std::runtime_error("InLiER token outside configured grid in " + path.string());
  }
  return frame;
}

class FrameWriter {
 public:
  explicit FrameWriter(const fs::path& path) : archive_(openArchive(path, ZIP_CREATE | ZIP_TRUNCATE)) {}

  template <class T>
  void add(const char* name, const T* data, npy::shape_t shape, bool column_major = false) {
    std::ostringstream stream;
    npy::write_npy(stream, npy::npy_data_ptr<T>{data, std::move(shape), column_major});
    // libzip retains the source buffers until zip_close.
    const auto& bytes = buffers_.emplace_back(stream.str());
    auto* source = zip_source_buffer(archive_.get(), bytes.data(), bytes.size(), 0);
    if (!source || zip_file_add(archive_.get(), name, source, 0) < 0) {
      if (source) zip_source_free(source);
      throw std::runtime_error(zip_strerror(archive_.get()));
    }
  }

  void addCloud(const char* name, const Cloud& cloud) {
    const Eigen::Matrix<float, Eigen::Dynamic, 3, Eigen::RowMajor> points = cloud.cast<float>();
    add(name, points.data(), {static_cast<size_t>(points.rows()), 3});
  }

  void close() {
    if (zip_close(archive_.get()) != 0) throw std::runtime_error(zip_strerror(archive_.get()));
    archive_.release();
  }

 private:
  std::deque<std::string> buffers_;
  Archive archive_;
};
}  // namespace

Database::Database(fs::path root, bool mapping, const std::string& overrides,
                   const std::string& map_frame, const std::string& odom_frame,
                   const std::string& body_frame, int load_threads)
    : root_(std::move(root)) {
  const bool custom = overrides.find_first_not_of(" \n\r\t") != std::string::npos;
  config_ = parseConfig(custom ? Json::parse(overrides) : Json::object());
  if (mapping) {
    fs::create_directories(root_ / "keyframes");
    if (!fs::exists(root_ / "manifest.json")) {
      writeManifest(root_, {{"format_version", 1}, {"mode_created", "slam"},
                            {"map_frame", map_frame}, {"odom_frame", odom_frame},
                            {"body_frame", body_frame}, {"cloud_frame", body_frame},
                            {"inlier_config", config_}, {"keyframes", Json::array()}});
      return;
    }
  }

  const auto manifest = readManifest(root_);
  const auto& entries = manifest.at("keyframes");
  if (!mapping && entries.empty()) throw std::runtime_error("Relocalization database has no keyframes");
  // Never mix descriptors from different grids when resuming a SLAM session.
  if (!entries.empty() && manifest.contains("inlier_config") && !manifest.at("inlier_config").empty()) {
    config_ = parseConfig(manifest.at("inlier_config"));
  }
  struct LoadJob {
    fs::path path;
    Keyframe* frame;
    std::exception_ptr error;
  };
  std::vector<LoadJob> jobs;
  for (const auto& meta : entries) {
    const auto id = meta.at("id").get<Id>();
    if (id < 0 || id == std::numeric_limits<Id>::max()) throw std::runtime_error("Invalid keyframe id");
    next_id_ = std::max(next_id_, id + 1);
    if (mapping) continue;
    auto [it, inserted] = frames_.try_emplace(id);
    if (!inserted) throw std::runtime_error("Duplicate keyframe id " + std::to_string(id));
    jobs.push_back({root_ / meta.at("file").get<std::string>(), &it->second, {}});
  }
  if (jobs.empty()) return;
  // Each worker owns an archive and a distinct, already allocated map entry.
  // Rethrow errors in manifest order outside the OpenMP region.
  const QueryThreads threads(load_threads);
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads.count) if(jobs.size() > 1)
  for (size_t i = 0; i < jobs.size(); ++i) {
    auto& job = jobs[i];
    try {
      *job.frame = loadFrame(job.path, config_);
    } catch (...) {
      job.error = std::current_exception();
    }
  }
  for (const auto& job : jobs) {
    if (job.error) std::rethrow_exception(job.error);
  }
}

Id Database::append(double stamp, const Pose& pose, const Cloud& raw,
                    const inlier::Keypoints& keypoints, const Tokens& tokens) {
  if (tokens.empty() || keypoints.p.rows() == 0 ||
      (config_.point_mode == "keypoints" && tokens.size() != static_cast<size_t>(keypoints.p.rows()))) {
    throw std::invalid_argument("Geometric verification requires one token per keypoint");
  }
  std::ostringstream name;
  name << "keyframes/" << std::setfill('0') << std::setw(6) << next_id_ << ".npz";
  const auto path = root_ / name.str();
  const auto tmp = path.string() + ".tmp";
  FrameWriter writer(tmp);
  writer.add("id.npy", &next_id_, {1});
  writer.add("stamp.npy", &stamp, {1});
  writer.add("pose.npy", pose.data(), {4, 4}, true);
  writer.addCloud("raw.npy", raw);
  writer.addCloud("keypoints.npy", keypoints.p);
  writer.add("T_ground.npy", keypoints.T_ground.data(), {4, 4}, true);
  if (tokenRange(config_) <= std::numeric_limits<std::uint32_t>::max()) {
    const std::vector<std::uint32_t> compact(tokens.begin(), tokens.end());
    writer.add("tokens.npy", compact.data(), {compact.size()});
  } else {
    writer.add("tokens.npy", tokens.data(), {tokens.size()});
  }
  writer.close();
  fs::rename(tmp, path);

  auto manifest = readManifest(root_);
  manifest["inlier_config"] = config_;
  manifest["keyframes"].push_back({{"id", next_id_}, {"stamp", stamp}, {"file", name.str()}});
  writeManifest(root_, manifest);
  return next_id_++;
}

}  // namespace genz
