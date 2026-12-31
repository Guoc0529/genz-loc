#pragma once

#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace genz {

// InLiER uses the calling task's OpenMP default even for tiny candidate
// lists. Limit it locally, respecting the process's CPU and thread limits.
class QueryThreads {
#ifdef _OPENMP
  const int previous_ = omp_get_max_threads();
#endif

 public:
#ifdef _OPENMP
  explicit QueryThreads(int requested)
      : count(std::clamp(requested, 1, std::min(previous_, omp_get_num_procs()))) {
    omp_set_num_threads(count);
  }
  ~QueryThreads() { omp_set_num_threads(previous_); }
  const int count;
#else
  explicit QueryThreads(int) {}
  const int count = 1;
#endif
};

}  // namespace genz
