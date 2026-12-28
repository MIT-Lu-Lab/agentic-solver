/*
Copyright 2026 Haihao Lu, Zedong Peng, Jinwen Yang

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Small dense double-precision helpers used in the offline phase (row major storage).
#pragma once
#include <cmath>
#include <stdexcept>
#include <vector>

namespace ampc::la {

struct Mat {
  int r = 0, c = 0;
  std::vector<double> a;
  Mat() = default;
  Mat(int r_, int c_) : r(r_), c(c_), a(size_t(r_) * c_, 0.0) {}
  template <class It>
  Mat(int r_, int c_, It src) : r(r_), c(c_), a(src, src + size_t(r_) * c_) {}
  double& operator()(int i, int j) { return a[size_t(i) * c + j]; }
  double operator()(int i, int j) const { return a[size_t(i) * c + j]; }
};

inline Mat transpose(const Mat& A) {
  Mat T(A.c, A.r);
  for (int i = 0; i < A.r; i++)
    for (int j = 0; j < A.c; j++) T(j, i) = A(i, j);
  return T;
}
inline Mat operator*(const Mat& A, const Mat& B) {
  Mat C(A.r, B.c);
  for (int i = 0; i < A.r; i++)
    for (int k = 0; k < A.c; k++) {
      const double s = A(i, k);
      if (s != 0)
        for (int j = 0; j < B.c; j++) C(i, j) += s * B(k, j);
    }
  return C;
}
inline Mat operator+(Mat A, const Mat& B) {
  for (size_t i = 0; i < A.a.size(); i++) A.a[i] += B.a[i];
  return A;
}
inline Mat operator-(Mat A, const Mat& B) {
  for (size_t i = 0; i < A.a.size(); i++) A.a[i] -= B.a[i];
  return A;
}
inline Mat operator*(double s, Mat A) {
  for (double& v : A.a) v *= s;
  return A;
}
inline Mat diag(const double* d, int n) {
  Mat D(n, n);
  for (int i = 0; i < n; i++) D(i, i) = d[i];
  return D;
}
inline void symmetrize(Mat& A) {
  for (int i = 0; i < A.r; i++)
    for (int j = 0; j < i; j++) A(i, j) = A(j, i) = 0.5 * (A(i, j) + A(j, i));
}
// Inverse of a symmetric positive definite matrix via Cholesky.
inline Mat spd_inverse(const Mat& A) {
  const int n = A.r;
  Mat L(n, n), X(n, n);
  for (int j = 0; j < n; j++) {
    double d = A(j, j);
    for (int k = 0; k < j; k++) d -= L(j, k) * L(j, k);
    if (!(d > 0)) throw std::runtime_error("ampc: input Hessian is not positive definite");
    L(j, j) = std::sqrt(d);
    for (int i = j + 1; i < n; i++) {
      double s = A(i, j);
      for (int k = 0; k < j; k++) s -= L(i, k) * L(j, k);
      L(i, j) = s / L(j, j);
    }
  }
  for (int c = 0; c < n; c++) {
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; i++) {
      double s = i == c ? 1.0 : 0.0;
      for (int k = 0; k < i; k++) s -= L(i, k) * y[k];
      y[i] = s / L(i, i);
    }
    for (int i = n - 1; i >= 0; i--) {
      double s = y[i];
      for (int k = i + 1; k < n; k++) s -= L(k, i) * X(k, c);
      X(i, c) = s / L(i, i);
    }
  }
  symmetrize(X);
  return X;
}

}  // namespace ampc::la
