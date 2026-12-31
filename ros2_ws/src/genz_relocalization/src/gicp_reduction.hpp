#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/registration/registration_helper.hpp>

namespace genz {

// small_gicp 1.0.1 updates adjacent thread counters for every correspondence.
// Keep each normal equation private until the end of the parallel loop.
// Factor evaluation, error evaluation and the LM optimizer stay in small_gicp.
struct GicpReduction : small_gicp::ParallelReductionOMP {
  using Matrix = Eigen::Matrix<double, 6, 6>;
  using Vector = Eigen::Matrix<double, 6, 1>;

  template <class Target, class Source, class Tree, class Rejector, class Factor>
  auto linearize(const Target& target, const Source& source, const Tree& tree, const Rejector& reject,
                 const Eigen::Isometry3d& pose, std::vector<Factor>& factors) const {
    Matrix sum_H = Matrix::Zero();
    Vector sum_b = Vector::Zero();
    double sum_e = 0;
#pragma omp declare reduction(add : Matrix : omp_out += omp_in) initializer(omp_priv = Matrix::Zero())
#pragma omp declare reduction(add : Vector : omp_out += omp_in) initializer(omp_priv = Vector::Zero())
#pragma omp parallel for num_threads(num_threads) schedule(guided, 8) reduction(add : sum_H, sum_b) reduction(+ : sum_e)
    for (size_t i = 0; i < factors.size(); ++i) {
      Matrix H;
      Vector b;
      double e;
      if (factors[i].linearize(target, source, tree, pose, i, reject, &H, &b, &e)) {
        sum_H += H;
        sum_b += b;
        sum_e += e;
      }
    }
    return std::make_tuple(sum_H, sum_b, sum_e);
  }
};

inline auto alignTarget(const small_gicp::PointCloud& target, const small_gicp::PointCloud& source,
                        const small_gicp::KdTree<small_gicp::PointCloud>& tree,
                        const Eigen::Isometry3d& initial, const small_gicp::RegistrationSetting& settings) {
  if (settings.type != small_gicp::RegistrationSetting::GICP) {
    return small_gicp::align(target, source, tree, initial, settings);
  }
  small_gicp::Registration<small_gicp::GICPFactor, GicpReduction> reg;
  reg.reduction.num_threads = settings.num_threads;
  reg.rejector.max_dist_sq = settings.max_correspondence_distance * settings.max_correspondence_distance;
  reg.criteria.rotation_eps = settings.rotation_eps;
  reg.criteria.translation_eps = settings.translation_eps;
  reg.optimizer.max_iterations = settings.max_iterations;
  reg.optimizer.verbose = settings.verbose;
  return reg.align(target, source, tree, initial);
}

}  // namespace genz
