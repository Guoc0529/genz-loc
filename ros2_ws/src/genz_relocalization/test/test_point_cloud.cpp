#include "point_cloud.hpp"

#include <limits>

// Two padded rows of XYZ points with a nonstandard field order, mixed
// precision, unaligned offsets and the opposite byte order from this host.
int main() {
  using Field = sensor_msgs::msg::PointField;
  sensor_msgs::msg::PointCloud2 msg;
  msg.width = 3;
  msg.height = 2;
  msg.point_step = 17;
  msg.row_step = msg.width * msg.point_step + 7;
  const uint16_t one = 1;
  msg.is_bigendian = *reinterpret_cast<const uint8_t*>(&one) == 1;
  msg.data.resize(msg.row_step * msg.height);

  auto field = [&](const char* name, uint32_t offset, uint8_t type) {
    auto& f = msg.fields.emplace_back();
    f.name = name;
    f.offset = offset;
    f.datatype = type;
    f.count = 1;
  };
  field("z", 1, Field::FLOAT32);
  field("x", 5, Field::FLOAT64);
  field("y", 13, Field::FLOAT32);
  auto write = [](uint8_t* dest, auto value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    std::reverse_copy(bytes, bytes + sizeof(value), dest);
  };
  for (int i = 0; i < 6; ++i) {
    auto* p = msg.data.data() + (i / 3) * msg.row_step + (i % 3) * msg.point_step;
    write(p + 1, i == 1 ? std::numeric_limits<float>::infinity() : i + 2.0f);
    write(p + 5, i == 4 ? std::numeric_limits<double>::quiet_NaN() : i + 0.125);
    write(p + 13, i + 1.0f);
  }
  const auto cloud = genz::readCloud(msg, 0);
  if (cloud.rows() != 4 || cloud(3, 0) != 5.125 || cloud(3, 1) != 6 || cloud(3, 2) != 7) return 1;
  const auto sampled = genz::readCloud(msg, 2);
  if (sampled.rows() != 2 || sampled(0, 0) != 0.125 || sampled(1, 0) != 3.125) return 2;
  msg.data.pop_back();
  try {
    genz::readCloud(msg, 0);
    return 3;
  } catch (const std::invalid_argument&) {
    return 0;
  }
}
