#pragma once

#include "localization.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace genz {

struct ConfirmationConfig {
  int min_votes = 2;
  double max_gap_s = 0.5;
  double trans_tol_m = 0.35;
  double rot_tol_deg = 3.0;
  double rival_ratio = 1.15;
  double rival_dist_m = 1.5;
  double rival_angle_deg = 10.0;
  double conflict_cooldown_s = 1.0;
  double conflict_jump_m = 3.0;
};

// Motion-compensated multi-frame confirmation with rival ambiguity rejection
// and large-jump conflict cooldown for safe cold-start and lost recovery.
class InitialConfirmation {
 public:
  struct Decision {
    const char* reason = "empty";
    bool accepted = false;
    int votes = 0;
    Id rival = -1;
    double rival_score = -1.0;
    double delta_m = -1.0;
    double delta_deg = -1.0;
    std::int64_t previous_ns = -1;
  };

  explicit InitialConfirmation(ConfirmationConfig config = {}) : config_(config) {}

  void setConfig(const ConfirmationConfig& config) { config_ = config; }
  const ConfirmationConfig& config() const { return config_; }

  void reset() {
    vote_.reset();
    latest_.reset();
    cooldown_until_ns_.reset();
  }

  Decision observe(std::int64_t stamp_ns, const Pose& odom_body, const QueryResult& query) {
    if (latest_ && stamp_ns <= *latest_) return {"stale"};
    latest_ = stamp_ns;

    const auto max_gap_ns = static_cast<std::int64_t>(std::llround(std::max(0.0, config_.max_gap_s) * 1e9));
    if (vote_ && stamp_ns - vote_->stamp_ns > max_gap_ns) vote_.reset();
    if (!query.best) return {"empty"};

    const auto& best = *query.best;
    Decision result;
    result.reason = "pending";

    // Check all converged candidates (including rivals slightly above max_error)
    // for spatially distinct places with competitive scores.
    for (const auto& other : query.verified) {
      if (other.id == best.id) continue;
      if (distance(other.map_body, best.map_body) <= config_.rival_dist_m &&
          angle(other.map_body, best.map_body) <= config_.rival_angle_deg) {
        continue;
      }
      if (result.rival < 0 || other.rmse < result.rival_score) {
        result.rival = other.id;
        result.rival_score = other.rmse;
      }
    }
    if (result.rival >= 0 && result.rival_score <= config_.rival_ratio * best.rmse) {
      result.reason = "ambiguous";
      return result;
    }

    const int required_votes = std::max(1, config_.min_votes);
    const Pose current_map_odom = best.map_body * odom_body.inverse();

    if (cooldown_until_ns_ && stamp_ns < *cooldown_until_ns_) {
      // During post-conflict cooldown, still track consistency so votes can
      // accumulate once the vehicle moves cleanly past the conflicting region,
      // but never commit early inside the cooldown window.
      if (vote_) {
        const Pose predicted = vote_->map_odom * odom_body;
        result.previous_ns = vote_->stamp_ns;
        result.delta_m = distance(predicted, best.map_body);
        result.delta_deg = angle(predicted, best.map_body);
        if (result.delta_m <= config_.trans_tol_m && result.delta_deg <= config_.rot_tol_deg) {
          vote_->stamp_ns = stamp_ns;
          vote_->map_odom = current_map_odom;
          vote_->count += 1;
          result.votes = vote_->count;
          result.reason = "cooldown";
          return result;
        }
        if (result.delta_m >= config_.conflict_jump_m && config_.conflict_cooldown_s > 0.0) {
          cooldown_until_ns_ = stamp_ns + static_cast<std::int64_t>(std::llround(config_.conflict_cooldown_s * 1e9));
        }
        vote_ = Vote{stamp_ns, current_map_odom, 1};
        result.votes = 1;
        result.reason = "conflict";
        return result;
      }
      vote_ = Vote{stamp_ns, current_map_odom, 1};
      result.votes = 1;
      result.reason = "cooldown";
      return result;
    }
    cooldown_until_ns_.reset();

    if (required_votes == 1) {
      vote_ = Vote{stamp_ns, current_map_odom, 1};
      result.votes = 1;
      result.accepted = true;
      result.reason = "confirmed";
      return result;
    }

    if (vote_) {
      const Pose predicted = vote_->map_odom * odom_body;
      result.previous_ns = vote_->stamp_ns;
      result.delta_m = distance(predicted, best.map_body);
      result.delta_deg = angle(predicted, best.map_body);
      if (result.delta_m <= config_.trans_tol_m && result.delta_deg <= config_.rot_tol_deg) {
        const int next_count = vote_->count + 1;
        vote_ = Vote{stamp_ns, current_map_odom, next_count};
        result.votes = next_count;
        result.accepted = next_count >= required_votes;
        result.reason = result.accepted ? "confirmed" : "pending";
        return result;
      }
      if (result.delta_m >= config_.conflict_jump_m && config_.conflict_cooldown_s > 0.0) {
        cooldown_until_ns_ = stamp_ns + static_cast<std::int64_t>(std::llround(config_.conflict_cooldown_s * 1e9));
      }
      vote_ = Vote{stamp_ns, current_map_odom, 1};
      result.votes = 1;
      result.reason = "conflict";
      return result;
    }

    vote_ = Vote{stamp_ns, current_map_odom, 1};
    result.votes = 1;
    return result;
  }

 private:
  static double distance(const Pose& a, const Pose& b) {
    return (a.translation() - b.translation()).norm();
  }
  static double angle(const Pose& a, const Pose& b) {
    return Eigen::AngleAxisd(a.linear().transpose() * b.linear()).angle() * 180.0 / std::acos(-1.0);
  }

  struct Vote {
    std::int64_t stamp_ns = 0;
    Pose map_odom = Pose::Identity();
    int count = 0;
  };

  ConfirmationConfig config_;
  std::optional<Vote> vote_;
  std::optional<std::int64_t> latest_;
  std::optional<std::int64_t> cooldown_until_ns_;
};

}  // namespace genz
