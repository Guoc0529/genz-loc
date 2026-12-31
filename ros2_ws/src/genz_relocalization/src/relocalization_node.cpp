#include "initial_confirmation.hpp"
#include "localization.hpp"
#include "point_cloud.hpp"
#include "query_plane.hpp"
#include "query_threads.hpp"
#include "visualization.hpp"

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/create_timer.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>

namespace genz {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Odom = nav_msgs::msg::Odometry;
using Path = nav_msgs::msg::Path;
using GlobalPose = geometry_msgs::msg::PoseWithCovarianceStamped;
using Flag = std_msgs::msg::Bool;
using Status = std_msgs::msg::String;
using Trigger = std_srvs::srv::Trigger;

std::string expandHome(std::string path) {
  if (path == "~" || path.rfind("~/", 0) == 0) {
    if (const auto* home = std::getenv("HOME")) path.replace(0, 1, home);
  }
  return path;
}

Eigen::Matrix3d rotation(const geometry_msgs::msg::Quaternion& q) {
  Eigen::Quaterniond quat(q.w, q.x, q.y, q.z);
  if (quat.norm() < 1e-12) return Eigen::Matrix3d::Identity();
  return quat.normalized().toRotationMatrix();
}

geometry_msgs::msg::Pose toMessage(const Pose& pose) {
  geometry_msgs::msg::Pose msg;
  msg.position.x = pose.translation().x();
  msg.position.y = pose.translation().y();
  msg.position.z = pose.translation().z();
  const auto q = Eigen::Quaterniond(pose.linear()).normalized();
  msg.orientation.x = q.x();
  msg.orientation.y = q.y();
  msg.orientation.z = q.z();
  msg.orientation.w = q.w();
  return msg;
}

double rotationAngleDeg(const Pose& a, const Pose& b) {
  const auto rel = a.linear().transpose() * b.linear();
  return Eigen::AngleAxisd(rel).angle() * 180.0 / std::acos(-1.0);
}
}  // namespace

class RelocalizationNode : public rclcpp::Node {
 public:
  RelocalizationNode()
      : Node("genz_relocalization"), buffer_(get_clock()), listener_(buffer_, this, false),
        broadcaster_(this) {
    auto mode = declare_parameter<std::string>("mode", "localization");
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return std::tolower(c); });
    if (mode != "slam" && mode != "localization") {
      throw std::invalid_argument("mode must be 'slam' or 'localization'");
    }
    const auto root = expandHome(declare_parameter<std::string>("database_path", "~/maps/genz_inlier"));
    // Older YAML files supplied a Python checkout here. The C++ core is linked at build time.
    declare_parameter<std::string>("inlier_root", "");
    const auto overrides = declare_parameter<std::string>("inlier_overrides", "");
    const auto cloud_topic = declare_parameter<std::string>("cloud_topic", "/cloud_registered_body");
    const auto odom_topic = declare_parameter<std::string>("odom_topic", "/Odometry");
    const auto initialpose_topic = declare_parameter<std::string>("initialpose_topic", "/initialpose");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "camera_init");
    const auto body_frame = declare_parameter<std::string>("body_frame", "body");
    gravity_frame_ = declare_parameter<std::string>("gravity_frame", "world");
    gravity_enabled_ = declare_parameter("gravity_tf_enable", true);
    declare_parameter("keyframe_translation_m", 2.0);
    declare_parameter("keyframe_rotation_deg", 10.0);
    declare_parameter("keyframe_time_s", 2.0);
    declare_parameter("max_points_per_scan", 120000);
    declare_parameter("odom_max_gap_s", 0.5);
    declare_parameter("retry_until_localized", true);
    declare_parameter("reanchor_enable", false);
    declare_parameter("local_reanchor_enable", false);
    declare_parameter("reanchor_period_s", 5.0);
    declare_parameter("reanchor_max_jump_m", 2.0);
    declare_parameter("reanchor_max_yaw_deg", 15.0);

    // Multi-frame confirmation & ambiguity rejection.
    confirm_initial_ = declare_parameter("confirm_initial_pose", false) && mode == "localization";
    if (confirm_initial_ && !get_parameter("retry_until_localized").as_bool()) {
      throw std::invalid_argument("confirm_initial_pose requires retry_until_localized");
    }
    declare_parameter("confirm_min_votes", 2);
    declare_parameter("confirm_max_gap_s", 0.5);
    declare_parameter("confirm_trans_tol_m", 0.35);
    declare_parameter("confirm_rot_tol_deg", 3.0);
    declare_parameter("confirm_rival_ratio", 1.15);
    declare_parameter("confirm_rival_dist_m", 1.5);
    declare_parameter("confirm_rival_angle_deg", 10.0);
    declare_parameter("confirm_conflict_cooldown_s", 1.0);
    declare_parameter("confirm_conflict_jump_m", 3.0);

    // Lost-localization health monitoring & automatic recovery.
    recovery_enabled_ = declare_parameter("recovery_enable", false) && mode == "localization";
    declare_parameter("health_check_period_s", 1.0);
    declare_parameter("health_inlier_dist_m", 0.5);
    declare_parameter("health_min_inlier_ratio", 0.45);
    declare_parameter("health_max_keyframe_dist_m", 15.0);
    declare_parameter("health_downsample_m", 0.5);
    declare_parameter("health_lost_strikes", 3);
    declare_parameter("clear_pose_on_lost", true);

    // External /initialpose hint handling.
    declare_parameter("initialpose_refine_with_gicp", true);
    declare_parameter("initialpose_max_keyframe_dist_m", 15.0);

    const int threads = declare_parameter("query_threads", 4);
    declare_parameter("gicp_cache_size", 8);
    declare_parameter("log_query_timing", false);
    declare_parameter("mint_top_k", 50);
    declare_parameter("top_k", 5);
    declare_parameter("candidate_nms_radius_m", 0.0);
    declare_parameter("rival_error_factor", 1.5);
    declare_parameter("verify_min_correspondences", 32);
    declare_parameter("verify_min_ransac_inliers", 16);
    declare_parameter("verify_min_keypoint_inliers", 8);
    declare_parameter("verify_inlier_dist_m", 3.0);
    declare_parameter("min_keypoint_inlier_ratio", 0.08);
    declare_parameter("max_verify_rmse_m", 3.0);
    declare_parameter("use_gicp", true);
    declare_parameter<std::string>("gicp_type", "GICP");
    declare_parameter("gicp_max_corr_m", 5.0);
    declare_parameter("gicp_downsample_m", 0.5);
    declare_parameter("gicp_max_error", 4.0);
    declare_parameter("fine_gicp_downsample_m", 0.0);
    declare_parameter("fine_gicp_max_corr_m", 1.0);

    confirmation_.setConfig(confirmationConfig());

    status_ = create_publisher<Status>("/relocalization/status", 10);
    localized_ = create_publisher<Flag>("/relocalization/localized", 10);
    pose_ = create_publisher<GlobalPose>("/relocalization/global_pose", 10);
    path_pub_ = create_publisher<Path>("/relocalization/global_path", 10);
    const auto load_start = Clock::now();
    database_ = std::make_unique<Database>(root, mode == "slam", overrides, map_frame_, odom_frame_,
                                           body_frame, threads);
    viz_ = std::make_unique<Visualization>(*this, *database_, map_frame_, body_frame);
    if (mode == "slam") {
      encoder_ = std::make_unique<inlier::Encoder>(database_->config());
      status("SLAM_READY");
    } else {
      localizer_ = std::make_unique<Localizer>(*database_);
      const double fine_ds = get_parameter("fine_gicp_downsample_m").as_double();
      if (fine_ds > 0.0) {
        const auto fm_start = Clock::now();
        localizer_->prepareFineMap(fine_ds, threads);
        RCLCPP_INFO(get_logger(), "Built unified fine map (res=%.2f m) in %.1f ms", fine_ds,
                    std::chrono::duration<double, std::milli>(Clock::now() - fm_start).count());
      }
      RCLCPP_INFO(get_logger(), "Prepared %zu map keyframes in %.1f ms", database_->frames().size(),
                  std::chrono::duration<double, std::milli>(Clock::now() - load_start).count());
      viz_->publishMap();
      map_timer_ = rclcpp::create_timer(this, get_clock(), 2s, [this] { viz_->publishMap(); });
      status("WAITING_FIRST_SCAN");

      reset_srv_ = create_service<Trigger>(
          "/relocalization/reset",
          [this](const std::shared_ptr<Trigger::Request>, std::shared_ptr<Trigger::Response> res) {
            handleReset(res);
          });
      initialpose_sub_ = create_subscription<GlobalPose>(
          initialpose_topic, 10,
          [this](GlobalPose::ConstSharedPtr msg) { onInitialPose(*msg); });
    }
    odom_sub_ = create_subscription<Odom>(odom_topic, 100, [this](Odom::ConstSharedPtr msg) { onOdom(*msg); });
    cloud_sub_ = create_subscription<CloudMsg>(cloud_topic, 10,
        [this](CloudMsg::ConstSharedPtr msg) { receiveCloud(msg); });
    tf_timer_ = rclcpp::create_timer(this, get_clock(), 50ms, [this] { publishTf(); });
    RCLCPP_INFO(get_logger(),
                "mode=%s, cloud=%s, odom=%s, database=%s, loaded %zu keyframes, confirm=%s, recovery=%s",
                mode.c_str(), cloud_topic.c_str(), odom_topic.c_str(), root.c_str(),
                database_->frames().size(), confirm_initial_ ? "true" : "false",
                recovery_enabled_ ? "true" : "false");
  }

 private:
  ConfirmationConfig confirmationConfig() const {
    ConfirmationConfig cfg;
    cfg.min_votes = get_parameter("confirm_min_votes").as_int();
    cfg.max_gap_s = get_parameter("confirm_max_gap_s").as_double();
    cfg.trans_tol_m = get_parameter("confirm_trans_tol_m").as_double();
    cfg.rot_tol_deg = get_parameter("confirm_rot_tol_deg").as_double();
    cfg.rival_ratio = get_parameter("confirm_rival_ratio").as_double();
    cfg.rival_dist_m = get_parameter("confirm_rival_dist_m").as_double();
    cfg.rival_angle_deg = get_parameter("confirm_rival_angle_deg").as_double();
    cfg.conflict_cooldown_s = get_parameter("confirm_conflict_cooldown_s").as_double();
    cfg.conflict_jump_m = get_parameter("confirm_conflict_jump_m").as_double();
    return cfg;
  }

  MatchSettings matchSettings(bool keep_verified = false) const {
    MatchSettings settings;
    settings.query_threads = get_parameter("query_threads").as_int();
    settings.gicp_cache_size = get_parameter("gicp_cache_size").as_int();
    settings.mint_top_k = get_parameter("mint_top_k").as_int();
    settings.top_k = get_parameter("top_k").as_int();
    settings.verify.min_correspondences = get_parameter("verify_min_correspondences").as_int();
    settings.verify.min_ransac_inliers = get_parameter("verify_min_ransac_inliers").as_int();
    settings.verify.min_keypoint_inliers = get_parameter("verify_min_keypoint_inliers").as_int();
    settings.verify.inlier_dist_thresh = get_parameter("verify_inlier_dist_m").as_double();
    settings.min_ratio = get_parameter("min_keypoint_inlier_ratio").as_double();
    settings.max_rmse = get_parameter("max_verify_rmse_m").as_double();
    settings.use_gicp = get_parameter("use_gicp").as_bool();
    settings.gicp_type = get_parameter("gicp_type").as_string();
    settings.max_corr = get_parameter("gicp_max_corr_m").as_double();
    settings.downsample = get_parameter("gicp_downsample_m").as_double();
    settings.max_error = get_parameter("gicp_max_error").as_double();
    settings.fine_downsample = get_parameter("fine_gicp_downsample_m").as_double();
    settings.fine_max_corr = get_parameter("fine_gicp_max_corr_m").as_double();
    settings.keep_verified = keep_verified;
    settings.rival_error_factor = get_parameter("rival_error_factor").as_double();
    settings.candidate_nms_radius_m = get_parameter("candidate_nms_radius_m").as_double();
    return settings;
  }

  HealthSettings healthSettings() const {
    HealthSettings hs;
    hs.inlier_dist_m = get_parameter("health_inlier_dist_m").as_double();
    hs.max_keyframe_dist_m = get_parameter("health_max_keyframe_dist_m").as_double();
    hs.downsample_m = get_parameter("health_downsample_m").as_double();
    hs.query_threads = get_parameter("query_threads").as_int();
    hs.gicp_cache_size = get_parameter("gicp_cache_size").as_int();
    return hs;
  }

  bool needsExactPairing() const {
    return localizer_ != nullptr;
  }

  void status(const std::string& text) {
    Status msg;
    msg.data = text;
    status_->publish(msg);
  }

  void localized(bool value) {
    Flag msg;
    msg.data = value;
    localized_->publish(msg);
  }

  void handleReset(const std::shared_ptr<Trigger::Response>& res) {
    map_odom_.reset();
    recovering_ = false;
    unhealthy_strikes_ = 0;
    pending_initialpose_refine_ = false;
    pending_initialpose_hint_.reset();
    pending_cloud_.reset();
    confirmation_.reset();
    queries_ = 0;
    localized(false);
    status("RESET_REQUESTED");
    RCLCPP_INFO(get_logger(), "Relocalization state reset via /relocalization/reset; resuming global search");
    res->success = true;
    res->message = "Relocalization reset; awaiting next scan";
  }

  void onInitialPose(const GlobalPose& msg) {
    if (!localizer_) return;
    Pose hint = Pose::Identity();
    hint.linear() = rotation(msg.pose.pose.orientation);
    hint.translation() << msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z;
    if (!hint.matrix().allFinite()) {
      RCLCPP_WARN(get_logger(), "Ignoring /initialpose with non-finite values");
      return;
    }
    // RViz 2D Pose Estimate sends z = 0; snap Z to the nearest map keyframe if available.
    if (std::abs(hint.translation().z()) < 1e-6) {
      double dist_m = 0.0;
      const auto nearest = localizer_->nearestKeyframe(hint.translation(), &dist_m);
      if (nearest && dist_m <= get_parameter("initialpose_max_keyframe_dist_m").as_double()) {
        hint.translation().z() = database_->frames().at(*nearest).pose.translation().z();
      }
    }
    pending_initialpose_hint_ = hint;
    pending_initialpose_refine_ = get_parameter("initialpose_refine_with_gicp").as_bool();
    recovering_ = false;
    unhealthy_strikes_ = 0;
    confirmation_.reset();

    if (odom_body_) {
      map_odom_ = hint * odom_body_->inverse();
      anchor_stamp_ = odom_stamp_;
      last_health_check_ = Clock::now();
      last_anchor_attempt_ = Clock::now();
      pending_initialpose_hint_.reset();
      localized(true);
      status("INITIALPOSE_SET");
      publishPose(odom_stamp_, hint);
      RCLCPP_INFO(get_logger(), "Applied /initialpose hint (%.2f, %.2f, %.2f)%s",
                  hint.translation().x(), hint.translation().y(), hint.translation().z(),
                  pending_initialpose_refine_ ? "; will refine with GICP on next scan" : "");
    } else {
      status("INITIALPOSE_QUEUED");
      RCLCPP_INFO(get_logger(), "Queued /initialpose hint until odometry arrives");
    }
  }

  void onOdom(const Odom& msg) {
    const rclcpp::Time stamp(msg.header.stamp);
    const auto& p = msg.pose.pose;
    Pose pose = Pose::Identity();
    pose.linear() = rotation(p.orientation);
    pose.translation() << p.position.x, p.position.y, p.position.z;
    if (!pose.matrix().allFinite()) return;
    odom_body_ = pose;
    odom_stamp_ = stamp;
    const auto ns = stamp.nanoseconds();
    odom_history_[ns] = pose;
    while (odom_history_.size() > 200) odom_history_.erase(odom_history_.begin());

    if (pending_initialpose_hint_ && !map_odom_ && !recovering_) {
      map_odom_ = *pending_initialpose_hint_ * pose.inverse();
      anchor_stamp_ = stamp;
      last_health_check_ = Clock::now();
      pending_initialpose_hint_.reset();
      localized(true);
      status("INITIALPOSE_SET");
    }

    // Flush a cloud waiting for its exact matching odometry sample.
    if (pending_cloud_) {
      const auto cloud_ns = rclcpp::Time(pending_cloud_->header.stamp).nanoseconds();
      const auto it = odom_history_.find(cloud_ns);
      if (it != odom_history_.end()) {
        auto ready = std::move(pending_cloud_);
        pending_cloud_.reset();
        try {
          onCloud(*ready, it->second);
        } catch (const std::exception& e) {
          RCLCPP_ERROR(get_logger(), "Skipping scan: %s", e.what());
        }
      } else if (ns > cloud_ns) {
        // Odometry moved past cloud_ns without an exact timestamp match (non-synchronized sensors):
        // fall back to nearest odometry sample within odom_max_gap_s when not confirming/recovering.
        auto ready = std::move(pending_cloud_);
        pending_cloud_.reset();
        if (!(confirm_initial_ && !map_odom_) && !recovering_) {
          const double max_gap_ns = get_parameter("odom_max_gap_s").as_double() * 1e9;
          auto ub = odom_history_.lower_bound(cloud_ns);
          auto best_it = odom_history_.end();
          std::int64_t best_dt = std::numeric_limits<std::int64_t>::max();
          if (ub != odom_history_.end()) {
            best_dt = std::abs(ub->first - cloud_ns);
            best_it = ub;
          }
          if (ub != odom_history_.begin()) {
            auto prev = std::prev(ub);
            if (std::abs(prev->first - cloud_ns) < best_dt) {
              best_dt = std::abs(prev->first - cloud_ns);
              best_it = prev;
            }
          }
          if (best_it != odom_history_.end() && static_cast<double>(best_dt) <= max_gap_ns) {
            try {
              onCloud(*ready, best_it->second);
            } catch (const std::exception& e) {
              RCLCPP_ERROR(get_logger(), "Skipping scan: %s", e.what());
            }
          }
        }
      }
    }

    // The matcher may leave older odometry queued in the executor.
    if (map_odom_ && !recovering_ && stamp > anchor_stamp_) {
      publishPose(stamp, *map_odom_ * pose);
    }
  }

  void receiveCloud(const CloudMsg::ConstSharedPtr& msg) {
    if (needsExactPairing()) {
      const auto cloud_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
      const auto it = odom_history_.find(cloud_ns);
      if (it == odom_history_.end()) {
        pending_cloud_ = msg;
        return;
      }
      pending_cloud_.reset();
      try {
        onCloud(*msg, it->second);
      } catch (const std::exception& e) {
        RCLCPP_ERROR(get_logger(), "Skipping scan: %s", e.what());
      }
      return;
    }
    pending_cloud_.reset();
    if (!odom_body_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Waiting for odometry");
      return;
    }
    const rclcpp::Time stamp(msg->header.stamp);
    const double gap = (stamp - odom_stamp_).seconds();
    if (gap < -1.0 || (localizer_ && std::abs(gap) > get_parameter("odom_max_gap_s").as_double())) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Skipping cloud with odometry gap %.3f s", gap);
      return;
    }
    const auto it = odom_history_.find(stamp.nanoseconds());
    const Pose matched_odom = it != odom_history_.end() ? it->second : *odom_body_;
    try {
      onCloud(*msg, matched_odom);
    } catch (const std::exception& e) {
      RCLCPP_ERROR(get_logger(), "Skipping scan: %s", e.what());
    }
  }

  void onCloud(const CloudMsg& msg, const Pose& odom_body) {
    const rclcpp::Time stamp(msg.header.stamp);
    std::optional<Pose> keyframe;
    bool search = false;
    bool do_health = false;
    bool do_initialpose_snap = false;

    if (encoder_) {
      keyframe = keyframePose(stamp, odom_body);
      if (!keyframe) return;
    } else {
      const auto now = Clock::now();
      if (pending_initialpose_refine_ && map_odom_) {
        do_initialpose_snap = true;
      } else if (recovering_ || !map_odom_) {
        search = recovering_ || !queries_ || get_parameter("retry_until_localized").as_bool();
      } else {
        if (recovery_enabled_ &&
            std::chrono::duration<double>(now - last_health_check_).count() >=
                get_parameter("health_check_period_s").as_double()) {
          do_health = true;
        }
        if ((get_parameter("reanchor_enable").as_bool() || get_parameter("local_reanchor_enable").as_bool()) &&
            std::chrono::duration<double>(now - last_anchor_attempt_).count() >=
                get_parameter("reanchor_period_s").as_double()) {
          search = true;
        }
      }
      if (!do_initialpose_snap && !do_health && !search && !viz_->needsScan(map_odom_.has_value())) return;
    }

    const auto cloud = readCloud(msg, get_parameter("max_points_per_scan").as_int());
    if (cloud.rows() < 200) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Skipping sparse cloud (%ld points)", long(cloud.rows()));
      return;
    }
    if (keyframe) {
      saveKeyframe(stamp, cloud, *keyframe);
      return;
    }

    viz_->query(cloud, stamp);

    if (do_initialpose_snap) {
      pending_initialpose_refine_ = false;
      pending_initialpose_hint_.reset();
      const Pose current_hint = *map_odom_ * odom_body;
      const auto refined = localizer_->alignNearPose(
          cloud, current_hint, matchSettings(false),
          get_parameter("initialpose_max_keyframe_dist_m").as_double());
      if (refined) {
        map_odom_ = refined->map_body * odom_body.inverse();
        anchor_stamp_ = stamp;
        unhealthy_strikes_ = 0;
        last_health_check_ = Clock::now();
        status("INITIALPOSE_REFINED_KF_" + std::to_string(refined->id));
        localized(true);
        publishPose(stamp, refined->map_body);
        viz_->matched(refined->id, stamp);
        RCLCPP_INFO(get_logger(), "Refined /initialpose against keyframe %ld, RMSE %.3f m",
                    long(refined->id), refined->rmse);
      } else {
        RCLCPP_WARN(get_logger(), "GICP refinement of /initialpose failed; keeping raw hint");
      }
      if (map_odom_) viz_->aligned(cloud, *map_odom_ * odom_body, stamp);
      return;
    }

    if (do_health && map_odom_ && !recovering_) {
      last_health_check_ = Clock::now();
      runHealthCheck(cloud, *map_odom_ * odom_body);
      if (recovering_) {
        search = true;
      }
    }

    if (search) {
      if (!recovering_ && map_odom_ && get_parameter("local_reanchor_enable").as_bool()) {
        localReanchor(stamp, cloud, odom_body);
      } else {
        relocalize(stamp, cloud, odom_body);
      }
      last_anchor_attempt_ = Clock::now();
    }
    if (map_odom_ && !recovering_) viz_->aligned(cloud, *map_odom_ * odom_body, stamp);
  }

  void runHealthCheck(const Cloud& cloud, const Pose& current_map_body) {
    const auto hr = localizer_->checkHealth(cloud, current_map_body, healthSettings());
    if (!hr.valid) return;
    const double min_ratio = get_parameter("health_min_inlier_ratio").as_double();
    if (hr.inlier_ratio < min_ratio) {
      ++unhealthy_strikes_;
      RCLCPP_WARN(get_logger(),
                  "Health check %d/%d failed: inlier_ratio=%.3f (<%.3f), nearest_kf=%ld (%.2f m), med_dist=%.2f m",
                  unhealthy_strikes_, static_cast<int>(get_parameter("health_lost_strikes").as_int()),
                  hr.inlier_ratio, min_ratio, long(hr.nearest_id), hr.nearest_keyframe_m, hr.median_dist_m);
      if (unhealthy_strikes_ >= get_parameter("health_lost_strikes").as_int()) {
        recovering_ = true;
        confirmation_.reset();
        if (get_parameter("clear_pose_on_lost").as_bool()) {
          map_odom_.reset();
        }
        localized(false);
        status("LOCALIZATION_LOST");
        RCLCPP_ERROR(get_logger(),
                     "Localization lost after %d consecutive unhealthy checks; entering confirmed recovery mode",
                     unhealthy_strikes_);
      }
    } else if (unhealthy_strikes_ > 0) {
      RCLCPP_INFO(get_logger(), "Health recovered: inlier_ratio=%.3f (nearest_kf=%ld, %.2f m)",
                  hr.inlier_ratio, long(hr.nearest_id), hr.nearest_keyframe_m);
      unhealthy_strikes_ = 0;
    }
  }

  std::optional<Pose> keyframePose(const rclcpp::Time& stamp, const Pose& odom_body) {
    Pose pose = odom_body;
    if (gravity_enabled_) {
      try {
        const auto tf = buffer_.lookupTransform(gravity_frame_, odom_frame_, tf2::TimePointZero);
        pose.prerotate(rotation(tf.transform.rotation));
      } catch (const tf2::TransformException&) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Waiting for %s <- %s TF (world_tf_en)",
                             gravity_frame_.c_str(), odom_frame_.c_str());
        return std::nullopt;
      }
    }
    if (last_kf_ && !isKeyframe(*last_kf_, pose, (stamp - last_kf_stamp_).seconds(),
                                get_parameter("keyframe_translation_m").as_double(),
                                get_parameter("keyframe_rotation_deg").as_double(),
                                get_parameter("keyframe_time_s").as_double())) return std::nullopt;
    return pose;
  }

  void saveKeyframe(const rclcpp::Time& stamp, const Cloud& cloud, const Pose& pose) {
    const QueryThreads threads(get_parameter("query_threads").as_int());
    const auto [kp, tokens] = encoder_->Encode(cloud, queryPlane(cloud, database_->config(), threads.count));
    if (tokens.token_id.empty() || !kp.p.rows()) {
      RCLCPP_WARN(get_logger(), "No usable InLiER keypoints, skipping keyframe");
      return;
    }
    const auto id = database_->append(stamp.seconds(), pose, cloud, kp, tokens.token_id);
    last_kf_ = pose;
    last_kf_stamp_ = stamp;
    status("SLAM_KEYFRAME_" + std::to_string(id));
    RCLCPP_INFO(get_logger(), "Saved keyframe %ld (%zu tokens)", long(id), tokens.token_id.size());
  }

  void localReanchor(const rclcpp::Time& stamp, const Cloud& cloud, const Pose& odom_body) {
    if (!map_odom_) return;
    // Do not attempt local tracking refinement if recent health check already failed.
    if (unhealthy_strikes_ > 0) return;
    const Pose current_map_body = *map_odom_ * odom_body;
    const auto refined = localizer_->alignNearPose(
        cloud, current_map_body, matchSettings(false),
        get_parameter("health_max_keyframe_dist_m").as_double());
    if (!refined) return;
    const double jump_m = (refined->map_body.translation() - current_map_body.translation()).norm();
    const double jump_deg = rotationAngleDeg(current_map_body, refined->map_body);
    if (jump_m > get_parameter("reanchor_max_jump_m").as_double() ||
        jump_deg > get_parameter("reanchor_max_yaw_deg").as_double()) {
      RCLCPP_WARN(get_logger(), "Rejected local reanchor jump %.2f m, %.2f deg", jump_m, jump_deg);
      status("REANCHOR_REJECTED");
      return;
    }
    // Verify the refined pose improves or maintains healthy overlap with the map.
    if (recovery_enabled_) {
      const auto hr = localizer_->checkHealth(cloud, refined->map_body, healthSettings());
      if (hr.valid && hr.inlier_ratio < get_parameter("health_min_inlier_ratio").as_double()) return;
    }
    map_odom_ = refined->map_body * odom_body.inverse();
    anchor_stamp_ = stamp;
    status("REANCHOR_KF_" + std::to_string(refined->id));
    publishPose(stamp, refined->map_body);
    viz_->matched(refined->id, stamp);
    RCLCPP_INFO(get_logger(), "Locally reanchored to keyframe %ld (delta=%.3f m, %.2f deg), RMSE %.3f m",
                long(refined->id), jump_m, jump_deg, refined->rmse);
  }

  void relocalize(const rclcpp::Time& stamp, const Cloud& cloud, const Pose& odom_body) {
    const bool is_recovery = recovering_;
    const bool use_confirmation = is_recovery || (confirm_initial_ && !map_odom_);
    const bool is_reanchor = !is_recovery && map_odom_.has_value();

    status((is_recovery ? "RECOVERING_SCAN_" : "RELOCALIZING_SCAN_") + std::to_string(++queries_));
    try {
      const auto result = localizer_->query(cloud, matchSettings(use_confirmation));
      const auto& t = result.timing;
      if (get_parameter("log_query_timing").as_bool()) {
        RCLCPP_INFO(get_logger(),
                    "Query %zu (ms): total=%.1f encode=%.1f MINT=%.2f BEAM=%.2f verify=%.1f "
                    "prepare=%.1f align=%.1f, cache hits=%zu/%zu",
                    queries_, t.total_ms, t.encode_ms, t.mint_ms, t.beam_ms, t.verify_ms,
                    t.prepare_ms, t.align_ms, t.cache_hits, t.refinements);
      }

      if (use_confirmation) {
        confirmation_.setConfig(confirmationConfig());
        const auto decision = confirmation_.observe(stamp.nanoseconds(), odom_body, result);
        RCLCPP_INFO(get_logger(),
                    "Confirmation %zu stamp=%ld kf=%ld score=%.4f rival=%ld rival_score=%.4f "
                    "votes=%d previous=%ld delta_m=%.4f delta_deg=%.3f decision=%s",
                    queries_, long(stamp.nanoseconds()),
                    result.best ? long(result.best->id) : -1L,
                    result.best ? result.best->rmse : -1.0,
                    long(decision.rival), decision.rival_score, decision.votes,
                    long(decision.previous_ns), decision.delta_m, decision.delta_deg, decision.reason);
        if (!decision.accepted) {
          if (!result.best) {
            viz_->candidates(result.candidates);
            throw std::runtime_error("All candidates failed verification or refinement");
          }
          status(std::string(is_recovery ? "RECOVERING_" : "CONFIRMING_") + decision.reason);
          localized(false);
          return;
        }
      }

      if (!result.best) {
        viz_->candidates(result.candidates);
        throw std::runtime_error("All candidates failed verification or refinement");
      }

      const auto& match = *result.best;
      const Pose next = match.map_body * odom_body.inverse();
      if (is_reanchor) {
        // Compare actual body poses in map frame (not origin-frame map_odom_ translation,
        // which amplifies small yaw corrections at large distances from origin).
        const Pose current_map_body = *map_odom_ * odom_body;
        const double jump_m = (match.map_body.translation() - current_map_body.translation()).norm();
        const double jump_deg = rotationAngleDeg(current_map_body, match.map_body);
        if (jump_m > get_parameter("reanchor_max_jump_m").as_double() ||
            jump_deg > get_parameter("reanchor_max_yaw_deg").as_double()) {
          RCLCPP_WARN(get_logger(), "Rejected reanchor body jump %.2f m, %.2f deg", jump_m, jump_deg);
          status("REANCHOR_REJECTED");
          return;
        }
      }

      map_odom_ = next;
      anchor_stamp_ = stamp;
      recovering_ = false;
      unhealthy_strikes_ = 0;
      last_health_check_ = Clock::now();
      confirmation_.reset();

      const std::string prefix = is_recovery ? "RECOVERED_KF_" : (is_reanchor ? "REANCHOR_KF_" : "LOCALIZED_KF_");
      status(prefix + std::to_string(match.id));
      localized(true);
      publishPose(stamp, match.map_body);
      viz_->candidates(result.candidates, match.id);
      viz_->matched(match.id, stamp);
      RCLCPP_INFO(get_logger(), "%s keyframe %ld in %.1f ms, RMSE %.3f m",
                  is_recovery ? "Recovered at" : (is_reanchor ? "Reanchored to" : "Localized at"),
                  long(match.id), t.total_ms, match.rmse);
    } catch (const std::exception& e) {
      RCLCPP_WARN(get_logger(), "Query %zu failed: %s", queries_, e.what());
      if (is_recovery) {
        localized(false);
        status("RECOVERING_RETRY");
      } else if (!map_odom_) {
        localized(false);
        if (!get_parameter("retry_until_localized").as_bool()) status("RELOCALIZATION_FAILED");
      } else {
        status("REANCHOR_FAILED");
      }
    }
  }

  void publishPose(const rclcpp::Time& stamp, const Pose& pose) {
    GlobalPose msg;
    msg.header.frame_id = map_frame_;
    msg.header.stamp = stamp;
    msg.pose.pose = toMessage(pose);
    pose_->publish(msg);
    if (!path_.poses.empty()) {
      const auto& last = path_.poses.back();
      const auto& p = last.pose.position;
      if (stamp <= rclcpp::Time(last.header.stamp) ||
          (pose.translation() - Eigen::Vector3d(p.x, p.y, p.z)).norm() < 0.5) return;
    }
    path_.header = msg.header;
    auto& sample = path_.poses.emplace_back();
    sample.header = msg.header;
    sample.pose = msg.pose.pose;
    if (path_.poses.size() > 5000) path_.poses.erase(path_.poses.begin());
    path_pub_->publish(path_);
  }

  void publishTf() {
    if (!map_odom_ || recovering_) return;
    geometry_msgs::msg::TransformStamped tf;
    tf.header.frame_id = map_frame_;
    tf.header.stamp = now();
    tf.child_frame_id = odom_frame_;
    const auto pose = toMessage(*map_odom_);
    tf.transform.translation.x = pose.position.x;
    tf.transform.translation.y = pose.position.y;
    tf.transform.translation.z = pose.position.z;
    tf.transform.rotation = pose.orientation;
    broadcaster_.sendTransform(tf);
  }

  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
  tf2_ros::TransformBroadcaster broadcaster_;
  std::string map_frame_, odom_frame_, gravity_frame_;
  bool gravity_enabled_ = true;
  bool confirm_initial_ = false;
  bool recovery_enabled_ = false;
  bool recovering_ = false;
  int unhealthy_strikes_ = 0;
  bool pending_initialpose_refine_ = false;
  std::optional<Pose> pending_initialpose_hint_;
  InitialConfirmation confirmation_;
  std::unique_ptr<Database> database_;
  std::unique_ptr<inlier::Encoder> encoder_;
  std::unique_ptr<Localizer> localizer_;
  std::unique_ptr<Visualization> viz_;
  rclcpp::Subscription<Odom>::SharedPtr odom_sub_;
  rclcpp::Subscription<CloudMsg>::SharedPtr cloud_sub_;
  rclcpp::Subscription<GlobalPose>::SharedPtr initialpose_sub_;
  rclcpp::Service<Trigger>::SharedPtr reset_srv_;
  rclcpp::Publisher<Status>::SharedPtr status_;
  rclcpp::Publisher<Flag>::SharedPtr localized_;
  rclcpp::Publisher<GlobalPose>::SharedPtr pose_;
  rclcpp::Publisher<Path>::SharedPtr path_pub_;
  rclcpp::TimerBase::SharedPtr tf_timer_, map_timer_;
  Path path_;
  std::optional<Pose> odom_body_, map_odom_, last_kf_;
  std::map<std::int64_t, Pose> odom_history_;
  CloudMsg::ConstSharedPtr pending_cloud_;
  rclcpp::Time odom_stamp_, anchor_stamp_, last_kf_stamp_;
  Clock::time_point last_anchor_attempt_{};
  Clock::time_point last_health_check_{};
  size_t queries_ = 0;
};
}  // namespace genz

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<genz::RelocalizationNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("genz_relocalization"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
