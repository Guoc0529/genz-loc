#pragma once

#include "database.hpp"

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace genz {
namespace detail {
template <class T>
T readScalar(const uint8_t* data, bool swap) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  if (swap) {
    auto* bytes = reinterpret_cast<unsigned char*>(&value);
    std::reverse(bytes, bytes + sizeof(T));
  }
  return value;
}
}  // namespace detail

// Access fields by offset. Organized clouds can have padding at the end of
// each row, and XYZ need not be adjacent, aligned, or in native byte order.
inline Cloud readCloud(const sensor_msgs::msg::PointCloud2& msg, int64_t limit) {
  using Field = sensor_msgs::msg::PointField;
  if (!msg.width || !msg.height) return {};
  if (size_t(msg.width) * msg.point_step > msg.row_step ||
      size_t(msg.height) * msg.row_step > msg.data.size()) {
    throw std::invalid_argument("Invalid PointCloud2 dimensions");
  }
  std::array<Field, 3> xyz;
  for (int d = 0; d < 3; ++d) {
    const std::string name(1, "xyz"[d]);
    const auto it = std::find_if(msg.fields.begin(), msg.fields.end(),
                                 [&](const auto& f) { return f.name == name; });
    if (it == msg.fields.end() || it->count != 1 ||
        (it->datatype != Field::FLOAT32 && it->datatype != Field::FLOAT64) ||
        size_t(it->offset) + (it->datatype == Field::FLOAT32 ? 4 : 8) > msg.point_step) {
      throw std::invalid_argument("Missing or invalid PointCloud2 field: " + name);
    }
    xyz[d] = *it;
  }
  const uint16_t one = 1;
  const bool swap = msg.is_bigendian != (*reinterpret_cast<const uint8_t*>(&one) == 0);
  Cloud cloud(size_t(msg.height) * msg.width, 3);
  Eigen::Index n = 0;
  for (size_t row = 0; row < msg.height; ++row) {
    const auto* p = msg.data.data() + row * msg.row_step;
    for (size_t col = 0; col < msg.width; ++col, p += msg.point_step) {
      for (int d = 0; d < 3; ++d) {
        const auto* field = p + xyz[d].offset;
        cloud(n, d) = xyz[d].datatype == Field::FLOAT32
            ? detail::readScalar<float>(field, swap) : detail::readScalar<double>(field, swap);
      }
      if (cloud.row(n).allFinite()) ++n;
    }
  }
  if (limit > 0 && n > limit) {
    const auto step = (n + limit - 1) / limit;
    Eigen::Index count = 1;
    for (Eigen::Index i = step; i < n; i += step) cloud.row(count++) = cloud.row(i);
    n = count;
  }
  cloud.conservativeResize(n, Eigen::NoChange);
  return cloud;
}
}  // namespace genz
