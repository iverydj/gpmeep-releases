#ifndef MEEP_CUDA_DETAIL_POLARIZATION_HPP
#define MEEP_CUDA_DETAIL_POLARIZATION_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define MEEP_CUDA_POLARIZATION_HOST_DEVICE __host__ __device__
#else
#define MEEP_CUDA_POLARIZATION_HOST_DEVICE
#endif

namespace meep_cuda {
namespace detail {

struct lorentzian_operands_fp32 {
  const float *w1;
  const float *w2;
  const float *sigma1;
  const float *sigma2;
  std::ptrdiff_t stride1;
  std::ptrdiff_t stride2;
};

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline lorentzian_operands_fp32
normalize_lorentzian_operands(const float *w1, const float *w2,
                              const float *sigma1, const float *sigma2,
                              std::ptrdiff_t stride1,
                              std::ptrdiff_t stride2) {
  if (sigma2 && !sigma1)
    return {w2, w1, sigma2, sigma1, stride2, stride1};
  return {w1, w2, sigma1, sigma2, stride1, stride2};
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline float
lorentzian_offdiagonal_average_fp32(const float *coefficient,
                                    const float *field,
                                    std::ptrdiff_t index,
                                    std::ptrdiff_t field_stride,
                                    std::ptrdiff_t neighbor_stride) {
  return 0.25f *
         ((field[index] + field[index - neighbor_stride]) *
              coefficient[index] +
          (field[index + field_stride] +
           field[index + field_stride - neighbor_stride]) *
              coefficient[index + field_stride]);
}

struct lorentzian_coefficients_fp32 {
  float gamma_inverse;
  float gamma_previous;
  float omega_dt_squared;
  float omega_dt_squared_denominator;
  // Increment-state coefficients; previous-P updates use the four fields above.
  float kappa = 0;
  float cp = 0;
  float ce = 0;
};

template <typename T> struct lorentzian_increment_coefficients {
  T kappa, cp, ce;
};

template <typename T>
inline lorentzian_increment_coefficients<T>
make_lorentzian_increment_coefficients(double omega_0, double gamma,
                                       double dt, bool drude) {
  // Form the small damping decrement in double, without subtracting from one.
  // Round each complete coefficient once; separately rounded inverse/previous
  // factors otherwise give damping an absolute FP32 error that grows as 1/dt.
  const double pi = 3.141592653589793238462643383279502884;
  const double g = pi * gamma * dt;
  const double omega_dt = 2 * pi * omega_0 * dt;
  const double ce = omega_dt * omega_dt / (1 + g);
  return {T(2 * g / (1 + g)), T(drude ? 0 : ce), T(ce)};
}

template <typename T>
MEEP_CUDA_POLARIZATION_HOST_DEVICE inline T
lorentzian_increment(T p, T d, T drive, T kappa, T cp, T ce) {
  // Round products before sums, matching the CPU/CUDA DFT convention.
  // Do not form the rounded multiplier 1-kappa.
#if defined(__CUDA_ARCH__)
  const T damped = __fsub_rn(d, __fmul_rn(kappa, d));
  const T restored = __fsub_rn(damped, __fmul_rn(cp, p));
  return __fadd_rn(restored, __fmul_rn(ce, drive));
#else
  // Baseline x86-64 has no FMA to contract into.  Otherwise use the existing
  // volatile-product barrier, including for -march=native with FMA support.
#if defined(__x86_64__) && !defined(__FMA__) && !defined(__FMA4__)
  using rounded_product = T;
#else
  using rounded_product = volatile T;
#endif
  rounded_product damping = kappa * d;
  const T damped = d - damping;
  rounded_product restoring = cp * p;
  const T restored = damped - restoring;
  rounded_product driving = ce * drive;
  return restored + driving;
#endif
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline bool
lorentzian_positive_zero_fp32(float value) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(value) == 0U;
#else
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits == 0U;
#endif
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline bool
lorentzian_sparse_point_active_fp32(float polarization, float auxiliary,
                                    float sigma) {
  return !lorentzian_positive_zero_fp32(polarization) ||
         !lorentzian_positive_zero_fp32(auxiliary) ||
         !lorentzian_positive_zero_fp32(sigma);
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline bool
lorentzian_finite_fp32(float value) {
#if defined(__CUDA_ARCH__)
  return isfinite(value);
#else
  return std::isfinite(value);
#endif
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline bool
lorentzian_coefficients_finite_fp32(
    const lorentzian_coefficients_fp32 &coefficients,
    bool increment_state = false) {
  if (increment_state)
    return lorentzian_finite_fp32(coefficients.kappa) &&
           lorentzian_finite_fp32(coefficients.cp) &&
           lorentzian_finite_fp32(coefficients.ce);
  return lorentzian_finite_fp32(coefficients.gamma_inverse) &&
         lorentzian_finite_fp32(coefficients.gamma_previous) &&
         lorentzian_finite_fp32(coefficients.omega_dt_squared) &&
         lorentzian_finite_fp32(
             coefficients.omega_dt_squared_denominator);
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline void
apply_lorentzian_update_fp32(
    float &polarization, float &previous_polarization, float field,
    float sigma, float offdiagonal1, float offdiagonal2,
    bool anisotropic,
    const lorentzian_coefficients_fp32 &coefficients,
    bool elide_bit_identical_positive_zero = false) {
  // Match Meep's boundary-stability guard for anisotropic sigma exactly.
  if (anisotropic && sigma == 0.0f) return;

  const float current = polarization;
  const float next_polarization =
      coefficients.gamma_inverse *
      (current *
           (2.0f - coefficients.omega_dt_squared_denominator) -
       coefficients.gamma_previous * previous_polarization +
       coefficients.omega_dt_squared *
           (sigma * field + offdiagonal1 + offdiagonal2));
  if (elide_bit_identical_positive_zero && !anisotropic &&
      lorentzian_positive_zero_fp32(current) &&
      lorentzian_positive_zero_fp32(previous_polarization) &&
      lorentzian_positive_zero_fp32(sigma) &&
      lorentzian_finite_fp32(field) &&
      lorentzian_coefficients_finite_fp32(coefficients) &&
      lorentzian_positive_zero_fp32(next_polarization))
    return;
  polarization = next_polarization;
  previous_polarization = current;
}

// Algebraically equivalent Lorentzian/Drude recurrence using the current
// polarization and its most recent increment as state.  Keeping the
// increment explicitly avoids recovering it by subtracting two nearly equal
// FP32 polarization values on every timestep.
MEEP_CUDA_POLARIZATION_HOST_DEVICE inline void
apply_lorentzian_increment_update_fp32(
    float &polarization, float &polarization_increment, float field,
    float sigma, float offdiagonal1, float offdiagonal2,
    bool anisotropic,
    const lorentzian_coefficients_fp32 &coefficients,
    bool elide_bit_identical_positive_zero = false) {
  // Match Meep's boundary-stability guard for anisotropic sigma exactly.
  if (anisotropic && sigma == 0.0f) return;

  const float next_increment =
      lorentzian_increment(polarization, polarization_increment,
                           sigma * field + offdiagonal1 + offdiagonal2,
                           coefficients.kappa, coefficients.cp, coefficients.ce);
  if (elide_bit_identical_positive_zero && !anisotropic &&
      lorentzian_positive_zero_fp32(polarization) &&
      lorentzian_positive_zero_fp32(polarization_increment) &&
      lorentzian_positive_zero_fp32(sigma) &&
      lorentzian_finite_fp32(field) &&
      lorentzian_coefficients_finite_fp32(coefficients, true) &&
      lorentzian_positive_zero_fp32(next_increment) &&
      lorentzian_positive_zero_fp32(polarization + next_increment))
    return;
  polarization += next_increment;
  polarization_increment = next_increment;
}

// A sparse plan may omit a positive-zero state only when the exact recurrence
// preserves positive zero for every finite field sign class.  This predicate
// deliberately executes the same recurrence helpers as the update kernels;
// it is compiled for both host and device so validation can require agreement.
MEEP_CUDA_POLARIZATION_HOST_DEVICE inline bool
lorentzian_sparse_coefficients_safe_fp32(
    const lorentzian_coefficients_fp32 &coefficients,
    bool increment_state) {
  if (!lorentzian_coefficients_finite_fp32(coefficients, increment_state)) return false;
  const float field_sign_classes[4] = {0.0f, -0.0f, 1.0f, -1.0f};
  for (int field_class = 0; field_class < 4; ++field_class) {
    float polarization = 0.0f;
    float auxiliary = 0.0f;
    if (increment_state)
      apply_lorentzian_increment_update_fp32(
          polarization, auxiliary, field_sign_classes[field_class], 0.0f,
          0.0f, 0.0f, false, coefficients, false);
    else
      apply_lorentzian_update_fp32(
          polarization, auxiliary, field_sign_classes[field_class], 0.0f,
          0.0f, 0.0f, false, coefficients, false);
    if (!lorentzian_positive_zero_fp32(polarization) ||
        !lorentzian_positive_zero_fp32(auxiliary))
      return false;
  }
  return true;
}

enum gyrotropic_model_fp32 {
  gyrotropic_lorentzian_fp32 = 0,
  gyrotropic_drude_fp32 = 1,
  gyrotropic_saturated_fp32 = 2
};

// Form the inverse from already rounded FP32 coefficients, rounding each
// entry only once. Intermediate FP32 products can erase weak damping.
inline void gyrotropic_inverse_fp32(float inverse[9], double gd,
                                    double gx, double gy, double gz) {
  const double invdet = 1.0 / gd / (gd * gd + gx * gx + gy * gy + gz * gz);
  inverse[0] = invdet * (gd * gd + gx * gx);
  inverse[1] = invdet * (gx * gy + gd * gz);
  inverse[2] = invdet * (gx * gz - gd * gy);
  inverse[3] = invdet * (gy * gx - gd * gz);
  inverse[4] = invdet * (gd * gd + gy * gy);
  inverse[5] = invdet * (gy * gz + gd * gx);
  inverse[6] = invdet * (gz * gx + gd * gy);
  inverse[7] = invdet * (gz * gy - gd * gx);
  inverse[8] = invdet * (gd * gd + gz * gz);
}

template <typename T> struct gyrotropic_increment_coefficients {
  T kappa[9], cp[9], ce[9];
};

template <typename T>
inline gyrotropic_increment_coefficients<T>
make_gyrotropic_increment_coefficients(double omega_0, double gamma,
                                      double dt, double bx, double by,
                                      double bz, bool drude) {
  // Form A^-1 and all complete coefficients in double, then round once.
  const double pi = 3.141592653589793238462643383279502884;
  const double g = pi * gamma * dt, gd = 1 + g;
  const double gx = pi * dt * bx, gy = pi * dt * by, gz = pi * dt * bz;
  const double omega_dt = 2 * pi * omega_0 * dt;
  const double w = omega_dt * omega_dt;
  const double invdet = 1.0 / gd / (gd * gd + gx * gx + gy * gy + gz * gz);
  const double inv[9] = {
      invdet * (gd * gd + gx * gx), invdet * (gx * gy + gd * gz),
      invdet * (gx * gz - gd * gy), invdet * (gy * gx - gd * gz),
      invdet * (gd * gd + gy * gy), invdet * (gy * gz + gd * gx),
      invdet * (gz * gx + gd * gy), invdet * (gz * gy - gd * gx),
      invdet * (gd * gd + gz * gz)};
  const double decrement[9] = {2 * g, -2 * gz, 2 * gy, 2 * gz, 2 * g, -2 * gx,
                               -2 * gy, 2 * gx, 2 * g};
  gyrotropic_increment_coefficients<T> result;
  for (int row = 0; row < 3; ++row)
    for (int column = 0; column < 3; ++column) {
      const int entry = 3 * row + column;
      // K = A^-1 (A-B), never I minus a rounded near-identity matrix.
      result.kappa[entry] = T(inv[3 * row] * decrement[column] +
                              inv[3 * row + 1] * decrement[3 + column] +
                              inv[3 * row + 2] * decrement[6 + column]);
      result.cp[entry] = T(drude ? 0 : inv[entry] * w);
      result.ce[entry] = T(inv[entry] * w);
    }
  return result;
}

template <typename T>
MEEP_CUDA_POLARIZATION_HOST_DEVICE inline T
gyrotropic_dot(T a0, T a1, T a2, T x0, T x1, T x2) {
  // Match lorentzian_increment: round each product before the ordered sums.
#if defined(__CUDA_ARCH__)
  return __fadd_rn(__fadd_rn(__fmul_rn(a0, x0), __fmul_rn(a1, x1)),
                   __fmul_rn(a2, x2));
#else
#if defined(__x86_64__) && !defined(__FMA__) && !defined(__FMA4__)
  using rounded_product = T;
#else
  using rounded_product = volatile T;
#endif
  rounded_product p0 = a0 * x0, p1 = a1 * x1, p2 = a2 * x2;
  return (p0 + p1) + p2;
#endif
}

template <typename T>
MEEP_CUDA_POLARIZATION_HOST_DEVICE inline T
gyrotropic_increment(T d, T damping, T restoring, T driving) {
#if defined(__CUDA_ARCH__)
  return __fadd_rn(__fsub_rn(__fsub_rn(d, damping), restoring), driving);
#else
  return ((d - damping) - restoring) + driving;
#endif
}

struct gyrotropic_coefficients_fp32 {
  int model;
  float inverse[9];
  float gyro[9];
  float diagonal;
  float gamma_previous;
  float omega_dt_squared;
  float precession_half_dt;
  float omega_dt;
  float gamma_dt;
  float alpha_half;
  float drive_dt;
  bool increment_state;
  gyrotropic_increment_coefficients<float> increment;
};

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline float
gyrotropic_offdiagonal_average_fp32(
    const float *field, std::ptrdiff_t index,
    std::ptrdiff_t field_stride, std::ptrdiff_t neighbor_stride) {
  return field
             ? 0.25f *
                   (field[index] + field[index - neighbor_stride] +
                    field[index + field_stride] +
                    field[index + field_stride - neighbor_stride])
             : 0.0f;
}

MEEP_CUDA_POLARIZATION_HOST_DEVICE inline void
apply_gyrotropic_update_fp32(
    float &polarization0, float &polarization1, float &polarization2,
    float &previous0, float &previous1, float &previous2,
    float field0, float field1, float field2, float sigma,
    const gyrotropic_coefficients_fp32 &coefficients) {
  const float p0 = polarization0;
  const float p1 = polarization1;
  const float p2 = polarization2;
  float r0;
  float r1;
  float r2;

  if (coefficients.increment_state &&
      coefficients.model != gyrotropic_saturated_fp32) {
    const auto &c = coefficients.increment;
    const float drive0 = sigma * field0, drive1 = sigma * field1, drive2 = sigma * field2;
    const float d0 = previous0, d1 = previous1, d2 = previous2;
    r0 = gyrotropic_increment(d0,
        gyrotropic_dot(c.kappa[0], c.kappa[1], c.kappa[2], d0, d1, d2),
        gyrotropic_dot(c.cp[0], c.cp[1], c.cp[2], p0, p1, p2),
        gyrotropic_dot(c.ce[0], c.ce[1], c.ce[2], drive0, drive1, drive2));
    r1 = gyrotropic_increment(d1,
        gyrotropic_dot(c.kappa[3], c.kappa[4], c.kappa[5], d0, d1, d2),
        gyrotropic_dot(c.cp[3], c.cp[4], c.cp[5], p0, p1, p2),
        gyrotropic_dot(c.ce[3], c.ce[4], c.ce[5], drive0, drive1, drive2));
    r2 = gyrotropic_increment(d2,
        gyrotropic_dot(c.kappa[6], c.kappa[7], c.kappa[8], d0, d1, d2),
        gyrotropic_dot(c.cp[6], c.cp[7], c.cp[8], p0, p1, p2),
        gyrotropic_dot(c.ce[6], c.ce[7], c.ce[8], drive0, drive1, drive2));
    previous0 = r0;
    previous1 = r1;
    previous2 = r2;
    polarization0 += previous0;
    polarization1 += previous1;
    polarization2 += previous2;
    return;
  }
  if (coefficients.model != gyrotropic_saturated_fp32) {
    r0 = coefficients.diagonal * p0 -
         coefficients.gamma_previous * previous0 +
         coefficients.omega_dt_squared * sigma * field0 -
         coefficients.precession_half_dt * coefficients.gyro[1] *
             previous1 -
         coefficients.precession_half_dt * coefficients.gyro[2] *
             previous2;
    r1 = coefficients.diagonal * p1 -
         coefficients.gamma_previous * previous1 +
         coefficients.omega_dt_squared * sigma * field1 -
         coefficients.precession_half_dt * coefficients.gyro[3] *
             previous0 -
         coefficients.precession_half_dt * coefficients.gyro[5] *
             previous2;
    r2 = coefficients.diagonal * p2 -
         coefficients.gamma_previous * previous2 +
         coefficients.omega_dt_squared * sigma * field2 -
         coefficients.precession_half_dt * coefficients.gyro[7] *
             previous1 -
         coefficients.precession_half_dt * coefficients.gyro[6] *
             previous0;
  }
  else {
    const float q0 =
        -coefficients.omega_dt * p0 +
        coefficients.alpha_half * previous0 +
        coefficients.drive_dt * sigma * field0;
    const float q1 =
        -coefficients.omega_dt * p1 +
        coefficients.alpha_half * previous1 +
        coefficients.drive_dt * sigma * field1;
    const float q2 =
        -coefficients.omega_dt * p2 +
        coefficients.alpha_half * previous2 +
        coefficients.drive_dt * sigma * field2;
    r0 = 0.5f * previous0 - coefficients.gamma_dt * p0 +
         coefficients.gyro[1] * q1 + coefficients.gyro[2] * q2;
    r1 = 0.5f * previous1 - coefficients.gamma_dt * p1 +
         coefficients.gyro[5] * q2 + coefficients.gyro[3] * q0;
    r2 = 0.5f * previous2 - coefficients.gamma_dt * p2 +
         coefficients.gyro[6] * q0 + coefficients.gyro[7] * q1;
  }

  previous0 = p0;
  previous1 = p1;
  previous2 = p2;
  polarization0 = coefficients.inverse[0] * r0 +
                  coefficients.inverse[1] * r1 +
                  coefficients.inverse[2] * r2;
  polarization1 = coefficients.inverse[3] * r0 +
                  coefficients.inverse[4] * r1 +
                  coefficients.inverse[5] * r2;
  polarization2 = coefficients.inverse[6] * r0 +
                  coefficients.inverse[7] * r1 +
                  coefficients.inverse[8] * r2;
}

} // namespace detail
} // namespace meep_cuda

#undef MEEP_CUDA_POLARIZATION_HOST_DEVICE

#endif
