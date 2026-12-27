#include "meep_cuda/detail/bfast.hpp"
#include "meep_cuda/detail/cylindrical.hpp"
#include "meep_cuda/detail/curl.hpp"
#include "meep_cuda/detail/index_space.hpp"
#include "meep_cuda/detail/launch.hpp"
#include "meep_cuda/detail/polarization.hpp"
#include "meep_cuda/detail/update_eh.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void require_close(float actual, float expected, const char *message) {
  const float tolerance =
      2.0e-6f * std::max(1.0f, std::max(std::abs(actual), std::abs(expected)));
  if (std::abs(actual - expected) > tolerance) {
    std::cerr << "FAIL: " << message << " actual=" << actual
              << " expected=" << expected << " tolerance=" << tolerance << '\n';
    std::exit(1);
  }
}

void check_material_specialization(bool pml_f, bool pml_u, bool conductivity) {
  constexpr float initial_field = 0.73f;
  constexpr float initial_field_u = -0.41f;
  constexpr float initial_field_conductivity = 0.29f;
  constexpr float curl = -0.37f;
  constexpr float dtdx = 0.21f;

  const meep_cuda::detail::curl_coefficients_fp32 coefficients = {
      pml_f, pml_u, conductivity,
      0.07f, 1.13f, 0.83f,
      0.05f, 1.09f, 0.87f,
      0.19f, 0.91f, 0.04f};

  float field = initial_field;
  float field_u = initial_field_u;
  float field_conductivity = initial_field_conductivity;
  meep_cuda::detail::apply_curl_update_fp32(
      field, pml_u ? &field_u : nullptr,
      pml_f && conductivity ? &field_conductivity : nullptr, curl, dtdx,
      coefficients);

  float expected_field = initial_field;
  float expected_field_u = initial_field_u;
  float expected_field_conductivity = initial_field_conductivity;
  const float dt2 = 0.5f * coefficients.dt;
  if (!pml_f && !pml_u) {
    expected_field =
        conductivity
            ? ((1.0f - dt2 * coefficients.conductivity_value) * expected_field -
               dtdx * curl) *
                  coefficients.conductivity_inverse
            : expected_field - dtdx * curl;
  }
  else if (!pml_f) {
    const float previous = expected_field_u;
    expected_field_u =
        conductivity
            ? ((1.0f - dt2 * coefficients.conductivity_value) * previous -
               dtdx * curl) *
                  coefficients.conductivity_inverse
            : previous - dtdx * curl;
    expected_field =
        coefficients.sigma_u_inverse *
        ((coefficients.kappa_u - coefficients.sigma_u) * expected_field +
         expected_field_u - previous);
  }
  else if (!pml_u) {
    if (conductivity) {
      const float previous = expected_field_conductivity;
      expected_field_conductivity =
          ((1.0f - dt2 * coefficients.conductivity_value) * previous -
           dtdx * curl) *
          coefficients.conductivity_inverse;
      expected_field =
          ((coefficients.kappa - coefficients.sigma) * expected_field +
           expected_field_conductivity - previous) *
          coefficients.sigma_inverse;
    }
    else {
      expected_field =
          ((coefficients.kappa - coefficients.sigma) * expected_field -
           dtdx * curl) *
          coefficients.sigma_inverse;
    }
  }
  else {
    const float previous_u = expected_field_u;
    if (conductivity) {
      const float previous_conductivity = expected_field_conductivity;
      expected_field_conductivity =
          ((1.0f - dt2 * coefficients.conductivity_value) *
               previous_conductivity -
           dtdx * curl) *
          coefficients.conductivity_inverse;
      expected_field_u =
          ((coefficients.kappa - coefficients.sigma) * previous_u +
           expected_field_conductivity - previous_conductivity) *
          coefficients.sigma_inverse;
    }
    else {
      expected_field_u =
          ((coefficients.kappa - coefficients.sigma) * previous_u -
           dtdx * curl) *
          coefficients.sigma_inverse;
    }
    expected_field =
        coefficients.sigma_u_inverse *
        ((coefficients.kappa_u - coefficients.sigma_u) * expected_field +
         expected_field_u - previous_u);
  }

  require_close(field, expected_field, "material curl field specialization");
  require_close(field_u, expected_field_u, "material curl PML-u specialization");
  require_close(field_conductivity, expected_field_conductivity,
                "material curl conductivity specialization");
}

void check_additive_specialization(bool pml_f, bool pml_u,
                                   bool conductivity) {
  constexpr float initial_field = 0.47f;
  constexpr float initial_field_u = -0.18f;
  constexpr float initial_field_conductivity = 0.23f;
  constexpr float raw_correction = -0.31f;
  constexpr float conductivity_inverse = 0.91f;
  constexpr float sigma_inverse = 0.83f;
  constexpr float sigma_u_inverse = 0.87f;
  float field = initial_field;
  float field_u = initial_field_u;
  float field_conductivity = initial_field_conductivity;
  meep_cuda::detail::apply_additive_correction_fp32(
      field, pml_u ? &field_u : nullptr,
      pml_f && conductivity ? &field_conductivity : nullptr,
      raw_correction, pml_f, pml_u, conductivity,
      conductivity_inverse, sigma_inverse, sigma_u_inverse);

  float expected_correction =
      raw_correction * (conductivity ? conductivity_inverse : 1.0f);
  const float expected_field_conductivity =
      initial_field_conductivity +
      (pml_f && conductivity ? expected_correction : 0.0f);
  if (pml_f) expected_correction *= sigma_inverse;
  const float expected_field_u =
      initial_field_u + (pml_u ? expected_correction : 0.0f);
  const float expected_field =
      initial_field +
      (pml_u ? sigma_u_inverse * expected_correction
             : expected_correction);
  require_close(field, expected_field, "additive correction field");
  require_close(field_u, expected_field_u, "additive correction PML-u");
  require_close(
      field_conductivity, expected_field_conductivity,
      "additive correction conductivity auxiliary");
}

void check_bfast_specialization(bool pml_f, bool pml_u,
                                bool conductivity,
                                bool has_second_operand) {
  constexpr float initial_field = 0.39f;
  constexpr float initial_field_u = -0.17f;
  constexpr float initial_field_conductivity = 0.21f;
  constexpr float initial_bfast_field = 0.14f;
  const float drives[] = {-0.31f, 0.27f};
  const meep_cuda::detail::bfast_coefficients_fp32 coefficients = {
      pml_f, pml_u, conductivity, 0.83f, 0.89f, 0.91f};

  float field = initial_field;
  float field_u = initial_field_u;
  float field_conductivity = initial_field_conductivity;
  float bfast_field = initial_bfast_field;
  float expected_field = initial_field;
  float expected_field_u = initial_field_u;
  float expected_field_conductivity = initial_field_conductivity;
  float expected_bfast_field = initial_bfast_field;

  for (const float drive : drives) {
    const float previous = expected_bfast_field;
    const bool alternating =
        has_second_operand || pml_f || pml_u || conductivity;
    expected_bfast_field = drive - (alternating ? previous : 0.0f);
    float delta = expected_bfast_field - previous;
    if (conductivity) delta *= coefficients.conductivity_inverse;
    if (conductivity && pml_f)
      expected_field_conductivity += delta;
    if (pml_f) delta *= coefficients.sigma_inverse;
    if (pml_u) {
      expected_field_u += delta;
      expected_field += coefficients.sigma_u_inverse * delta;
    }
    else
      expected_field += delta;

    meep_cuda::detail::apply_bfast_update_fp32(
        field, pml_u ? &field_u : nullptr,
        conductivity && pml_f ? &field_conductivity : nullptr,
        bfast_field, drive, coefficients, has_second_operand);
  }

  require_close(field, expected_field, "BFAST field recurrence");
  require_close(field_u, expected_field_u, "BFAST PML-u recurrence");
  require_close(
      field_conductivity, expected_field_conductivity,
      "BFAST conductivity recurrence");
  require_close(
      bfast_field, expected_bfast_field, "BFAST auxiliary recurrence");

  if (!pml_f && !pml_u && !conductivity && !has_second_operand)
    require_close(
        bfast_field, drives[1],
        "bare single-operand BFAST compatibility recurrence");
}

void check_cylindrical_formulas(float radial_origin_offset) {
  constexpr std::ptrdiff_t radial_stride = 1;
  const float radial_operand[] = {0.21f, -0.33f, 0.57f, 0.18f, -0.44f};
  float prefix[5] = {};
  for (int radial_index = 1; radial_index < 5; ++radial_index) {
    const float coordinate = radial_index + radial_origin_offset;
    prefix[radial_index] =
        prefix[radial_index - 1] +
        (radial_operand[radial_index] * coordinate -
         radial_operand[radial_index - 1] * (coordinate - 1.0f)) /
            (coordinate - 0.5f);
  }
  for (int radial_index = 0; radial_index < 4; ++radial_index) {
    const float actual =
        meep_cuda::detail::cylindrical_radial_divergence_fp32(
            radial_operand, radial_index, radial_stride,
            radial_index + radial_origin_offset, +1);
    require_close(
        actual, prefix[radial_index + 1] - prefix[radial_index],
        "positive cylindrical radial divergence");
  }
  for (int radial_index = 1; radial_index < 5; ++radial_index) {
    const float actual =
        meep_cuda::detail::cylindrical_radial_divergence_fp32(
            radial_operand, radial_index, radial_stride,
            radial_index + radial_origin_offset, -1);
    require_close(
        actual, prefix[radial_index - 1] - prefix[radial_index],
        "negative cylindrical radial divergence");
  }

  require_close(
      meep_cuda::detail::cylindrical_imr_drive_fp32(
          radial_operand, 2, 7, -1.4f),
      -1.4f * radial_operand[2] / 7.0f,
      "cylindrical i*m/r drive");
  require_close(
      meep_cuda::detail::cylindrical_axis_drive_fp32(
          radial_operand, radial_operand, 2, -1, 1, 0.6f, -0.4f),
      -0.4f *
          (radial_operand[2] - radial_operand[1] -
           0.6f * radial_operand[3]),
      "cylindrical multi-operand axis drive");
  require_close(
      meep_cuda::detail::cylindrical_axis_drive_fp32(
          radial_operand, nullptr, 2, 0, 0, 0.0f, 1.7f),
      1.7f * radial_operand[2],
      "cylindrical single-operand axis drive");
}

void check_update_eh_specialization(bool pml, int offdiagonal_count,
                                    bool nonlinear,
                                    bool inverse_present) {
  constexpr float initial_field = 0.61f;
  constexpr float initial_field_w = -0.27f;
  constexpr float g = 0.43f;
  constexpr float offdiagonal1 = -0.08f;
  constexpr float offdiagonal2 = 0.05f;
  constexpr float field_norm_squared = 0.71f;

  const meep_cuda::detail::update_eh_coefficients_fp32 coefficients = {
      pml, nonlinear, inverse_present ? 0.82f : 1.0f,
      nonlinear ? 0.04f : 0.0f, nonlinear ? 0.03f : 0.0f, 0.07f,
      1.11f};
  float field = initial_field;
  float field_w = initial_field_w;
  meep_cuda::detail::apply_update_eh_fp32(
      field, pml ? &field_w : nullptr, g,
      offdiagonal_count >= 1 ? offdiagonal1 : 0.0f,
      offdiagonal_count >= 2 ? offdiagonal2 : 0.0f,
      field_norm_squared, coefficients);

  float expected =
      g * coefficients.inverse_susceptibility +
      (offdiagonal_count >= 1 ? offdiagonal1 : 0.0f) +
      (offdiagonal_count >= 2 ? offdiagonal2 : 0.0f);
  if (nonlinear) {
    const float inverse_squared =
        coefficients.inverse_susceptibility *
        coefficients.inverse_susceptibility;
    const float c2 =
        g * coefficients.chi2 * inverse_squared;
    const float c3 =
        field_norm_squared * coefficients.chi3 * inverse_squared *
        coefficients.inverse_susceptibility;
    expected *=
        (1.0f + c2 + 2.0f * c3) / (1.0f + 2.0f * c2 + 3.0f * c3);
  }

  if (pml) {
    const float expected_w = expected;
    expected = initial_field +
               (coefficients.kappa + coefficients.sigma) * expected_w -
               (coefficients.kappa - coefficients.sigma) * initial_field_w;
    require_close(field_w, expected_w, "E/H PML auxiliary specialization");
  }
  require_close(field, expected, "E/H material specialization");
}

void check_lorentzian_specialization(int offdiagonal_count, bool drude,
                                     bool zero_diagonal) {
  constexpr float initial_p = 0.37f;
  constexpr float initial_previous = -0.16f;
  constexpr float field = 0.42f;
  constexpr float offdiagonal1 = 0.07f;
  constexpr float offdiagonal2 = -0.03f;
  const float sigma = zero_diagonal ? 0.0f : 0.61f;
  const meep_cuda::detail::lorentzian_coefficients_fp32 coefficients = {
      0.91f, 0.87f, 0.12f, drude ? 0.0f : 0.12f};

  float polarization = initial_p;
  float previous = initial_previous;
  meep_cuda::detail::apply_lorentzian_update_fp32(
      polarization, previous, field, sigma,
      offdiagonal_count >= 1 ? offdiagonal1 : 0.0f,
      offdiagonal_count >= 2 ? offdiagonal2 : 0.0f,
      offdiagonal_count > 0, coefficients);

  if (zero_diagonal && offdiagonal_count > 0) {
    require_close(polarization, initial_p,
                  "anisotropic zero-sigma polarization guard");
    require_close(previous, initial_previous,
                  "anisotropic zero-sigma previous guard");
    return;
  }

  const float expected =
      coefficients.gamma_inverse *
      (initial_p *
           (2.0f - coefficients.omega_dt_squared_denominator) -
       coefficients.gamma_previous * initial_previous +
       coefficients.omega_dt_squared *
           (sigma * field +
            (offdiagonal_count >= 1 ? offdiagonal1 : 0.0f) +
            (offdiagonal_count >= 2 ? offdiagonal2 : 0.0f)));
  require_close(polarization, expected, "Lorentzian polarization update");
  require_close(previous, initial_p, "Lorentzian previous polarization");
}

void check_lorentzian_increment_specialization(int offdiagonal_count,
                                                bool drude,
                                                bool zero_diagonal) {
  constexpr float initial_p = 0.37f;
  constexpr float initial_increment = -0.16f;
  constexpr float field = 0.42f;
  constexpr float offdiagonal1 = 0.07f;
  constexpr float offdiagonal2 = -0.03f;
  const float sigma = zero_diagonal ? 0.0f : 0.61f;
  const meep_cuda::detail::lorentzian_coefficients_fp32 coefficients = {
      0.91f, 0.87f, 0.12f, drude ? 0.0f : 0.12f,
      0.2083f, drude ? 0.0f : 0.1092f, 0.1092f};

  float polarization = initial_p;
  float increment = initial_increment;
  meep_cuda::detail::apply_lorentzian_increment_update_fp32(
      polarization, increment, field, sigma,
      offdiagonal_count >= 1 ? offdiagonal1 : 0.0f,
      offdiagonal_count >= 2 ? offdiagonal2 : 0.0f,
      offdiagonal_count > 0, coefficients);

  if (zero_diagonal && offdiagonal_count > 0) {
    require_close(polarization, initial_p,
                  "anisotropic zero-sigma increment-state polarization guard");
    require_close(increment, initial_increment,
                  "anisotropic zero-sigma increment guard");
    return;
  }

  const float expected_increment =
      (1.0 - double(coefficients.kappa)) * initial_increment -
      double(coefficients.cp) * initial_p + double(coefficients.ce) *
          (sigma * field +
           (offdiagonal_count >= 1 ? offdiagonal1 : 0.0f) +
           (offdiagonal_count >= 2 ? offdiagonal2 : 0.0f));
  require_close(increment, expected_increment,
                "Lorentzian increment-state increment update");
  require_close(polarization, initial_p + expected_increment,
                "Lorentzian increment-state polarization update");
}

void check_lorentzian_increment_coefficients() {
  const long double pi = 3.141592653589793238462643383279502884L;
  for (int resolution : {500, 1500, 3000, 6000}) {
    const double dt = 0.5 / resolution, gamma = 0.053 / 1.23984193;
    for (bool drude : {false, true}) {
      const double omega = drude ? 1e-10 : 0.415 / 1.23984193;
      const auto c =
          meep_cuda::detail::make_lorentzian_increment_coefficients<float>(
              omega, gamma, dt, drude);
      const long double g = pi * gamma * dt;
      const long double w = 2 * pi * omega * dt;
      const long double kappa = 2 * g / (1 + g), ce = w * w / (1 + g);
      const long double tolerance = std::numeric_limits<float>::epsilon() / 2;
      require(std::abs(c.kappa / kappa - 1) <= tolerance &&
                  std::abs(c.ce / ce - 1) <= tolerance &&
                  c.cp == (drude ? 0.0f : c.ce),
              "increment coefficients retain relative FP32 precision");
      // A multiplier rounded near one loses this damping.  Scaling by a power
      // of two makes the decrement exact before the separately rounded subtract.
      const float d = 0.125f;
      const float expected = float((1.0L - c.kappa) * d);
      const float actual = meep_cuda::detail::lorentzian_increment(
          0.0f, d, 0.0f, c.kappa, c.cp, c.ce);
      require(std::memcmp(&actual, &expected, sizeof(float)) == 0,
              "increment damping preserves the small decrement");
    }
  }
  // These inputs distinguish separate rounding from contraction at each stage.
  volatile float offset = std::ldexp(1.0f, -23);
  const float x = 1.0f + offset;
  const float y = 1.0f - offset;
  require(meep_cuda::detail::lorentzian_increment(
              0.0f, x, 0.0f, y, 0.0f, 0.0f) == std::ldexp(1.0f, -23),
          "increment damping product rounds before subtraction");
  require(meep_cuda::detail::lorentzian_increment(
              x, 1.0f, 0.0f, 0.0f, y, 0.0f) == 0.0f,
          "increment restoring product rounds before subtraction");
  require(meep_cuda::detail::lorentzian_increment(
              0.0f, -1.0f, x, 0.0f, 0.0f, y) == 0.0f,
          "increment driving product rounds before addition");
}

void check_lorentzian_increment_long_horizon() {
  // A zero-drive Drude pole with zero increment must preserve its neutral
  // mode bit-for-bit, including the sign bit of the increment.
  const meep_cuda::detail::lorentzian_coefficients_fp32 drude = {
      0.97f, 0.93f, 0.0f, 0.0f, 0.0979f, 0.0f, 0.0f};
  float polarization = 0.75f;
  float increment = 0.0f;
  const float initial_polarization = polarization;
  const float initial_increment = increment;
  for (int step = 0; step < 1000000; ++step)
    meep_cuda::detail::apply_lorentzian_increment_update_fp32(
        polarization, increment, 0.0f, 1.0f, 0.0f, 0.0f, false,
        drude);
  require(std::memcmp(&polarization, &initial_polarization, sizeof(float)) ==
              0,
          "Drude neutral polarization is bitwise invariant");
  require(std::memcmp(&increment, &initial_increment, sizeof(float)) == 0,
          "Drude zero increment is bitwise invariant");

  // With damping and no drive, a nonzero Drude increment must decay.
  const meep_cuda::detail::lorentzian_coefficients_fp32 damped_drude = {
      1.0f / 1.04f, 0.96f, 0.0f, 0.0f, float(0.08 / 1.04), 0.0f, 0.0f};
  polarization = -0.25f;
  increment = 0.125f;
  for (int step = 0; step < 512; ++step)
    meep_cuda::detail::apply_lorentzian_increment_update_fp32(
        polarization, increment, 0.0f, 1.0f, 0.0f, 0.0f, false,
        damped_drude);
  require(std::isfinite(polarization) && std::isfinite(increment),
          "damped Drude increment remains finite");
  require(std::abs(increment) < 1.0e-12f,
          "damped Drude increment decays");

  // Compare a long driven Lorentz recurrence against a long-double oracle.
  const meep_cuda::detail::lorentzian_coefficients_fp32 lorentz = {
      1.0f / 1.02f, 0.98f, 0.015625f, 0.015625f,
      float(0.04 / 1.02), float(0.015625 / 1.02), float(0.015625 / 1.02)};
  constexpr float sigma = 0.71f;
  polarization = 0.13f;
  increment = -0.021f;
  long double reference_polarization = polarization;
  long double reference_increment = increment;
  for (int step = 0; step < 200000; ++step) {
    const float field =
        static_cast<float>(0.23L * std::sin(0.011L * step));
    meep_cuda::detail::apply_lorentzian_increment_update_fp32(
        polarization, increment, field, sigma, 0.0f, 0.0f, false,
        lorentz);
    const long double next_increment =
        (1.0L - static_cast<long double>(lorentz.kappa)) * reference_increment -
        static_cast<long double>(lorentz.cp) * reference_polarization +
        static_cast<long double>(lorentz.ce) *
            static_cast<long double>(sigma) * static_cast<long double>(field);
    reference_polarization += next_increment;
    reference_increment = next_increment;
  }
  require(std::isfinite(polarization) && std::isfinite(increment),
          "long Lorentz increment recurrence remains finite");
  const long double scale =
      std::max(1.0L, std::abs(reference_polarization));
  require(std::abs(static_cast<long double>(polarization) -
                   reference_polarization) <=
              5.0e-4L * scale,
          "long Lorentz increment recurrence agrees with long-double oracle");
}

void check_lorentzian_zero_state_elision_safety() {
  using meep_cuda::detail::apply_lorentzian_increment_update_fp32;
  using meep_cuda::detail::apply_lorentzian_update_fp32;
  using meep_cuda::detail::lorentzian_coefficients_fp32;

  const auto require_same_bits = [](float actual, float expected,
                                    const char *message) {
    require(std::memcmp(&actual, &expected, sizeof(float)) == 0, message);
  };
  const auto compare_previous_state = [&](float initial_p, float initial_aux,
                                          float field, float sigma,
                                          bool anisotropic,
                                          const lorentzian_coefficients_fp32 &c,
                                          const char *message) {
    float legacy_p = initial_p;
    float legacy_aux = initial_aux;
    float elided_p = initial_p;
    float elided_aux = initial_aux;
    apply_lorentzian_update_fp32(
        legacy_p, legacy_aux, field, sigma, 0.0f, 0.0f, anisotropic, c,
        false);
    apply_lorentzian_update_fp32(
        elided_p, elided_aux, field, sigma, 0.0f, 0.0f, anisotropic, c,
        true);
    require_same_bits(elided_p, legacy_p, message);
    require_same_bits(elided_aux, legacy_aux, message);
  };
  const auto compare_increment_state = [&](float initial_p,
                                           float initial_increment,
                                           float field, float sigma,
                                           bool anisotropic,
                                           const lorentzian_coefficients_fp32 &c,
                                           const char *message) {
    float legacy_p = initial_p;
    float legacy_increment = initial_increment;
    float elided_p = initial_p;
    float elided_increment = initial_increment;
    apply_lorentzian_increment_update_fp32(
        legacy_p, legacy_increment, field, sigma, 0.0f, 0.0f,
        anisotropic, c, false);
    apply_lorentzian_increment_update_fp32(
        elided_p, elided_increment, field, sigma, 0.0f, 0.0f,
        anisotropic, c, true);
    require_same_bits(elided_p, legacy_p, message);
    require_same_bits(elided_increment, legacy_increment, message);
  };

  const lorentzian_coefficients_fp32 regular = {0.91f, 0.87f, 0.12f,
                                                 0.12f, 0.2083f, 0.1092f, 0.1092f};
  require(meep_cuda::detail::lorentzian_sparse_coefficients_safe_fp32(
              regular, false),
          "previous-state sparse coefficient predicate accepts regular tuple");
  require(meep_cuda::detail::lorentzian_sparse_coefficients_safe_fp32(
              regular, true),
          "increment-state sparse coefficient predicate accepts regular tuple");
  require(!meep_cuda::detail::lorentzian_sparse_point_active_fp32(
              0.0f, 0.0f, 0.0f),
          "positive-zero sparse state is inactive");
  compare_previous_state(0.0f, 0.0f, 0.42f, 0.0f, false, regular,
                         "previous-state positive-zero elision is bitwise");
  compare_increment_state(0.0f, 0.0f, 0.42f, 0.0f, false, regular,
                          "increment-state positive-zero elision is bitwise");

  compare_previous_state(0.25f, 0.0f, 0.42f, 0.0f, false, regular,
                         "nonzero previous-state polarization uses legacy path");
  compare_increment_state(0.0f, 0.125f, 0.42f, 0.0f, false, regular,
                          "nonzero increment state uses legacy path");

  const float negative_zero = -0.0f;
  compare_previous_state(negative_zero, 0.0f, 0.42f, 0.0f, false, regular,
                         "negative-zero polarization uses legacy path");
  compare_previous_state(0.0f, negative_zero, 0.42f, 0.0f, false, regular,
                         "negative-zero previous state uses legacy path");
  compare_increment_state(0.0f, negative_zero, 0.42f, 0.0f, false, regular,
                          "negative-zero increment uses legacy path");
  compare_previous_state(0.0f, 0.0f, 0.42f, negative_zero, false, regular,
                         "negative-zero sigma uses legacy path");

  const lorentzian_coefficients_fp32 negative_output = {-1.0f, 1.0f, 0.0f,
                                                         0.0f};
  require(!meep_cuda::detail::lorentzian_sparse_coefficients_safe_fp32(
              negative_output, false),
          "negative-zero-producing previous tuple is sparse-unsafe");
  float signed_p = 0.0f;
  float signed_aux = 0.0f;
  apply_lorentzian_update_fp32(signed_p, signed_aux, 0.0f, 0.0f, 0.0f,
                               0.0f, false, negative_output, true);
  require(signed_p == 0.0f && std::signbit(signed_p),
          "finite negative coefficient preserves legacy negative zero");

  const float infinity = std::numeric_limits<float>::infinity();
  const float quiet_nan = std::numeric_limits<float>::quiet_NaN();
  compare_previous_state(0.0f, 0.0f, infinity, 0.0f, false, regular,
                         "infinite field uses legacy path");
  compare_increment_state(0.0f, 0.0f, quiet_nan, 0.0f, false, regular,
                          "NaN field uses legacy path");
  lorentzian_coefficients_fp32 nonfinite = regular;
  nonfinite.gamma_inverse = infinity;
  require(!meep_cuda::detail::lorentzian_sparse_coefficients_safe_fp32(
              nonfinite, false),
          "non-finite previous tuple is sparse-unsafe");
  compare_previous_state(0.0f, 0.0f, 0.42f, 0.0f, false, nonfinite,
                         "infinite coefficient uses legacy path");
  nonfinite = regular;
  nonfinite.ce = quiet_nan;
  require(!meep_cuda::detail::lorentzian_sparse_coefficients_safe_fp32(
              nonfinite, true),
          "non-finite increment tuple is sparse-unsafe");
  compare_increment_state(0.0f, 0.0f, 0.42f, 0.0f, false, nonfinite,
                          "NaN coefficient uses legacy path");

  compare_previous_state(0.0f, 0.0f, 0.42f, 0.0f, true, regular,
                         "anisotropic previous state keeps boundary guard");
  compare_increment_state(0.0f, 0.0f, 0.42f, 0.0f, true, regular,
                          "anisotropic increment state keeps boundary guard");
  require(meep_cuda::detail::lorentzian_sparse_point_active_fp32(
              negative_zero, 0.0f, 0.0f) &&
              meep_cuda::detail::lorentzian_sparse_point_active_fp32(
                  0.0f, negative_zero, 0.0f) &&
              meep_cuda::detail::lorentzian_sparse_point_active_fp32(
                  0.0f, 0.0f, negative_zero) &&
              meep_cuda::detail::lorentzian_sparse_point_active_fp32(
                  quiet_nan, 0.0f, 0.0f) &&
              meep_cuda::detail::lorentzian_sparse_point_active_fp32(
                  0.0f, infinity, 0.0f),
          "negative-zero and non-finite sparse states are active");
}

void check_gyrotropic_specialization(int model, bool increment_state) {
  const float initial_p[3] = {0.31f, -0.27f, 0.19f};
  const float initial_previous[3] = {-0.11f, 0.23f, -0.17f};
  const float field[3] = {0.43f, -0.29f, 0.37f};
  constexpr float sigma = 0.61f;
  meep_cuda::detail::gyrotropic_coefficients_fp32 coefficients = {
      model,
      {0.91f, 0.02f, -0.03f,
       -0.01f, 0.88f, 0.04f,
       0.05f, -0.02f, 0.93f},
      {0.0f, 0.12f, -0.07f,
       -0.12f, 0.0f, 0.09f,
       0.07f, -0.09f, 0.0f},
      1.83f,
      0.94f,
      0.17f,
      0.026f,
      0.14f,
      0.031f,
      0.008f,
      0.052f,
      increment_state};

  coefficients.increment = meep_cuda::detail::make_gyrotropic_increment_coefficients<float>(
      1.0, 0.0427474, 0.0005, 0.09, 0.07, 0.12,
      model == meep_cuda::detail::gyrotropic_drude_fp32);

  float r[3];
  const bool increment = increment_state &&
      model != meep_cuda::detail::gyrotropic_saturated_fp32;
  if (increment) {
    // Independent oracle: explicitly round every product and sum in the
    // matrix-vector products, then the three increment stages.
    const auto &c = coefficients.increment;
    for (int row = 0; row < 3; ++row) {
      float terms[3];
      const float *matrices[] = {c.kappa, c.cp, c.ce};
      for (int term = 0; term < 3; ++term) {
        float product[3];
        for (int column = 0; column < 3; ++column) {
          const float value = term == 0 ? initial_previous[column] :
                              term == 1 ? initial_p[column] : sigma * field[column];
          volatile float rounded = matrices[term][3 * row + column] * value;
          product[column] = rounded;
        }
        terms[term] = (product[0] + product[1]) + product[2];
      }
      r[row] = ((initial_previous[row] - terms[0]) - terms[1]) + terms[2];
    }
  }
  else if (model != meep_cuda::detail::gyrotropic_saturated_fp32) {
    r[0] = coefficients.diagonal * initial_p[0] -
           coefficients.gamma_previous * initial_previous[0] +
           coefficients.omega_dt_squared * sigma * field[0] -
           coefficients.precession_half_dt * coefficients.gyro[1] *
               initial_previous[1] -
           coefficients.precession_half_dt * coefficients.gyro[2] *
               initial_previous[2];
    r[1] = coefficients.diagonal * initial_p[1] -
           coefficients.gamma_previous * initial_previous[1] +
           coefficients.omega_dt_squared * sigma * field[1] -
           coefficients.precession_half_dt * coefficients.gyro[3] *
               initial_previous[0] -
           coefficients.precession_half_dt * coefficients.gyro[5] *
               initial_previous[2];
    r[2] = coefficients.diagonal * initial_p[2] -
           coefficients.gamma_previous * initial_previous[2] +
           coefficients.omega_dt_squared * sigma * field[2] -
           coefficients.precession_half_dt * coefficients.gyro[7] *
               initial_previous[1] -
           coefficients.precession_half_dt * coefficients.gyro[6] *
               initial_previous[0];
  }
  else {
    float q[3];
    for (int direction = 0; direction < 3; ++direction)
      q[direction] =
          -coefficients.omega_dt * initial_p[direction] +
          coefficients.alpha_half * initial_previous[direction] +
          coefficients.drive_dt * sigma * field[direction];
    r[0] = 0.5f * initial_previous[0] -
           coefficients.gamma_dt * initial_p[0] +
           coefficients.gyro[1] * q[1] + coefficients.gyro[2] * q[2];
    r[1] = 0.5f * initial_previous[1] -
           coefficients.gamma_dt * initial_p[1] +
           coefficients.gyro[5] * q[2] + coefficients.gyro[3] * q[0];
    r[2] = 0.5f * initial_previous[2] -
           coefficients.gamma_dt * initial_p[2] +
           coefficients.gyro[6] * q[0] + coefficients.gyro[7] * q[1];
  }

  float expected[3];
  for (int row = 0; row < 3; ++row)
    expected[row] = increment ? r[row] :
        coefficients.inverse[3 * row] * r[0] +
        coefficients.inverse[3 * row + 1] * r[1] +
        coefficients.inverse[3 * row + 2] * r[2];

  float polarization[3] = {
      initial_p[0], initial_p[1], initial_p[2]};
  float previous[3] = {
      initial_previous[0], initial_previous[1], initial_previous[2]};
  meep_cuda::detail::apply_gyrotropic_update_fp32(
      polarization[0], polarization[1], polarization[2], previous[0],
      previous[1], previous[2], field[0], field[1], field[2], sigma,
      coefficients);
  for (int direction = 0; direction < 3; ++direction) {
    if (increment)
      require(previous[direction] == expected[direction],
              "gyrotropic increment operation sequence changed");
    require_close(
        polarization[direction],
        expected[direction] + (increment ? initial_p[direction] : 0),
        "gyrotropic polarization update");
    require_close(
        previous[direction], increment ? expected[direction] : initial_p[direction],
        "gyrotropic auxiliary-state update");
  }
}

void check_gyrotropic_drude_long_time() {
  using namespace meep_cuda::detail;
  const double pi = std::acos(-1.0);
  const float dt = 0.0005f, gamma = 0.0427474f, bias = 0.05f;
  const float g = 2 * pi * gamma * dt;
  const float gd = 1 + g / 2, pt = pi * dt, gz = pt * bias;
  gyrotropic_coefficients_fp32 c = {};
  c.model = gyrotropic_drude_fp32;
  c.diagonal = 2;
  c.gamma_previous = 1 - g / 2;
  const float omega_dt = 2 * pi * dt;
  c.omega_dt_squared = omega_dt * omega_dt;
  c.precession_half_dt = pt;
  c.gyro[1] = bias;
  c.gyro[3] = -bias;
  gyrotropic_inverse_fp32(c.inverse, gd, 0, 0, gz);

  c.increment = make_gyrotropic_increment_coefficients<float>(1, gamma, dt, 0, 0, bias, true);
  // The stored-coefficient increment multiplier is I-K.
  const double a = 1 - double(c.increment.kappa[0]);
  const double b = -double(c.increment.kappa[1]);
  const double denominator = (1-a)*(1-a) + b*b;
  const double initial_d = 1e-3f;
  const double limit_x = 1 + ((1-a)*a - b*b) * initial_d / denominator;
  const double limit_y = -b * initial_d / denominator;
  float p[3] = {1, 0, 0}, d[3] = {1e-3f, 0, 0};
  float legacy[3] = {1, 0, 0}, previous[3] = {1-1e-3f, 0, 0};
  for (int step = 0; step < 200000; ++step) {
    c.increment_state = true;
    apply_gyrotropic_update_fp32(p[0], p[1], p[2], d[0], d[1], d[2],
                                0, 0, 0, 40.3f, c);
    c.increment_state = false;
    apply_gyrotropic_update_fp32(legacy[0], legacy[1], legacy[2],
                                previous[0], previous[1], previous[2],
                                0, 0, 0, 40.3f, c);
  }
  require(std::hypot(d[0], d[1]) < 1e-12,
          "gyrotropic Drude increment did not decay");
  require(std::hypot(p[0]-limit_x, p[1]-limit_y) <
              1e-2 * std::hypot(limit_x, limit_y),
          "gyrotropic Drude polarization missed its exact limit");
  require(std::hypot(legacy[0], legacy[1]) > 1e3,
          "gyrotropic previous-P control did not reproduce unstable root");
  std::cout << "gyrotropic Drude 200000 steps: |d|=" << std::hypot(d[0], d[1])
            << " P=(" << p[0] << "," << p[1] << ") exact=("
            << limit_x << "," << limit_y << ") previous |P|="
            << std::hypot(legacy[0], legacy[1]) << '\n';
}

void check_gyrotropic_increment_coefficients() {
  using namespace meep_cuda::detail;
  volatile float offset = std::ldexp(1.0f, -23);
  const float x = 1 + offset, y = 1 - offset;
  require(gyrotropic_dot(y, -1.0f, 0.0f, x, 1.0f, 0.0f) == 0,
          "gyrotropic dot products must round before addition");
  require(gyrotropic_dot(-1.0f, 0.0f, y, 1.0f, 0.0f, x) == 0,
          "gyrotropic final product must round before addition");
  for (double dt : {0.0005, 0.5 / 6000, 1e-10}) {
    const auto zero = make_gyrotropic_increment_coefficients<float>(1, .0427474, dt, 0, 0, 0, true);
    const double g = std::acos(-1.0) * .0427474 * dt;
    require(std::abs(zero.kappa[0] / (2 * g / (1 + g)) - 1) < 6e-8,
            "gyrotropic small damping decrement lost relative accuracy");
    for (bool drude : {false, true}) {
      const auto c = make_gyrotropic_increment_coefficients<float>(1, .0427474, dt, .09, -.07, .12, drude);
      const long double pt = std::acos(-1.0L) * dt;
      const long double gd = 1 + pt * .0427474L;
      const long double G[9] = {0, .12L, .07L, -.12L, 0, .09L, -.07L, -.09L, 0};
      const long double w = 4 * pt * pt;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          long double ak = 0, ae = 0, ap = 0;
          for (int k = 0; k < 3; ++k) {
            const long double a = (i == k ? gd : 0) - pt * G[3 * i + k];
            ak += a * c.kappa[3 * k + j];
            ae += a * c.ce[3 * k + j];
            ap += a * c.cp[3 * k + j];
          }
          const long double target = (i == j ? 2 * pt * .0427474L : 0) - 2 * pt * G[3 * i + j];
          require(std::abs(ak - target) < 1e-7L * std::abs(target), "A K != A-B");
          require(std::abs(ae - (i == j ? w : 0)) < 1e-7L * w, "A Ce != w I");
          require(std::abs(ap - (i == j && !drude ? w : 0)) < 1e-7L * w, "A Cp != wd I");
        }
    }
  }
}

} // namespace

int main() {
  check_gyrotropic_increment_coefficients();
  check_gyrotropic_drude_long_time();
  const std::size_t size_max = std::numeric_limits<std::size_t>::max();
  require(
      meep_cuda::detail::warp_aligned_point_count(31u) == 32u,
      "warp alignment below one warp");
  require(
      meep_cuda::detail::warp_aligned_point_count(32u) == 32u,
      "warp alignment at one warp");
  require(
      meep_cuda::detail::warp_aligned_point_count(33u) == 64u,
      "warp alignment above one warp");
  require(
      meep_cuda::detail::warp_aligned_point_count(size_max) == size_max,
      "warp alignment SIZE_MAX saturation");
  require(
      meep_cuda::detail::warp_aligned_point_count(size_max - 15u) ==
          size_max,
      "warp alignment SIZE_MAX-15 saturation");
  require(
      meep_cuda::detail::warp_aligned_point_count(size_max - 31u) ==
          size_max - 31u,
      "warp alignment SIZE_MAX-31 exact boundary");

  const meep_cuda::index_space_fp32 index_space = {
      7, 2, 3, 4, 100, 10, 1, 5, 0, 2, 0, 9, 2, 0, 0};
  const meep_cuda::detail::decoded_index_fp32 decoded =
      meep_cuda::detail::decode_index_space_fp32(index_space, 18);
  require(decoded.field == 7 + 100 + 10 + 2,
          "structured field index decoding");
  require(decoded.coefficient == 5 + 2,
          "structured first coefficient decoding");
  require(decoded.coefficient2 == 9 + 2,
          "structured second coefficient decoding");

  const float g1[] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
  const float g2[] = {3.0f, 5.0f, 9.0f, 17.0f, 33.0f};

  const float two_operand = meep_cuda::detail::curl_term_fp32(g1, g2, 1, 2, 1);
  require(two_operand == (8.0f - 2.0f + 5.0f - 9.0f), "two-operand curl formula");

  const float negative_stride = meep_cuda::detail::curl_term_fp32(g1, nullptr, 3, -2, 0);
  require(negative_stride == 2.0f - 8.0f, "negative-stride curl formula");

  const auto plus_only =
      meep_cuda::detail::normalize_curl_operands(g1, nullptr, 2, 0, 0.5f);
  require(plus_only.g1 == g1 && plus_only.g2 == nullptr && plus_only.stride1 == 2 &&
              plus_only.dtdx == 0.5f,
          "plus-only normalization");

  const auto minus_only =
      meep_cuda::detail::normalize_curl_operands(nullptr, g2, 0, -1, 0.25f);
  require(minus_only.g1 == g2 && minus_only.g2 == nullptr && minus_only.stride1 == -1 &&
              minus_only.dtdx == -0.25f,
          "minus-only normalization");

  const auto bfast_plus_only =
      meep_cuda::detail::normalize_bfast_operands(
          g1, nullptr, -1, 0, 0.3f, -0.4f);
  require(
      bfast_plus_only.g1 == g1 && bfast_plus_only.g2 == nullptr &&
          bfast_plus_only.stride1 == -1 &&
          bfast_plus_only.k1 == 0.3f,
      "BFAST plus-only negative-stride normalization");
  const auto bfast_minus_only =
      meep_cuda::detail::normalize_bfast_operands(
          nullptr, g2, 0, 2, 0.3f, -0.4f);
  require(
      bfast_minus_only.g1 == g2 && bfast_minus_only.g2 == nullptr &&
          bfast_minus_only.stride1 == 2 &&
          bfast_minus_only.k1 == -0.4f &&
          bfast_minus_only.k2 == 0.3f,
      "BFAST minus-only coefficient normalization");
  require_close(
      meep_cuda::detail::bfast_drive_fp32(
          bfast_plus_only, 3),
      0.3f * (g1[2] + g1[3]),
      "BFAST negative-stride drive");
  const auto bfast_two =
      meep_cuda::detail::normalize_bfast_operands(
          g1, g2, 2, -1, 0.3f, -0.4f);
  require_close(
      meep_cuda::detail::bfast_drive_fp32(bfast_two, 2),
      0.3f * (g1[4] + g1[2]) -
          (-0.4f) * (g2[1] + g2[2]),
      "BFAST two-operand mixed-stride drive");

  for (int pml_f = 0; pml_f < 2; ++pml_f)
    for (int pml_u = 0; pml_u < 2; ++pml_u)
      for (int conductivity = 0; conductivity < 2; ++conductivity)
        check_material_specialization(pml_f != 0, pml_u != 0,
                                      conductivity != 0);
  for (int pml_f = 0; pml_f < 2; ++pml_f)
    for (int pml_u = 0; pml_u < 2; ++pml_u)
      for (int conductivity = 0; conductivity < 2; ++conductivity)
        check_additive_specialization(
            pml_f != 0, pml_u != 0, conductivity != 0);
  for (int pml_f = 0; pml_f < 2; ++pml_f)
    for (int pml_u = 0; pml_u < 2; ++pml_u)
      for (int conductivity = 0; conductivity < 2; ++conductivity)
        for (int second_operand = 0; second_operand < 2;
             ++second_operand)
          check_bfast_specialization(
              pml_f != 0, pml_u != 0, conductivity != 0,
              second_operand != 0);
  check_cylindrical_formulas(0.0f);
  check_cylindrical_formulas(1.35f);

  const float offdiagonal_coefficient[] = {0.2f, 0.3f, 0.5f, 0.7f};
  const float offdiagonal_field[] = {1.0f, 2.0f, 4.0f, 8.0f};
  require_close(meep_cuda::detail::offdiagonal_average_fp32(
                    offdiagonal_coefficient, offdiagonal_field, 1, 1, 1),
                0.25f * ((2.0f + 1.0f) * 0.3f +
                         (4.0f + 2.0f) * 0.5f),
                "off-diagonal stable average");
  const auto swapped_update =
      meep_cuda::detail::normalize_update_eh_operands(
          nullptr, g2, nullptr, offdiagonal_coefficient, 0, -1);
  require(swapped_update.g1 == g2 && swapped_update.g2 == nullptr &&
              swapped_update.u1 == offdiagonal_coefficient &&
              swapped_update.u2 == nullptr &&
              swapped_update.stride1 == -1,
          "E/H off-diagonal normalization");

  const auto swapped_lorentzian =
      meep_cuda::detail::normalize_lorentzian_operands(
          nullptr, g2, nullptr, offdiagonal_coefficient, 0, -1);
  require(swapped_lorentzian.w1 == g2 &&
              swapped_lorentzian.w2 == nullptr &&
              swapped_lorentzian.sigma1 == offdiagonal_coefficient &&
              swapped_lorentzian.sigma2 == nullptr &&
              swapped_lorentzian.stride1 == -1,
          "Lorentzian off-diagonal normalization");

  for (int pml = 0; pml < 2; ++pml)
    for (int offdiagonal_count = 0; offdiagonal_count < 3;
         ++offdiagonal_count)
      for (int nonlinear = 0; nonlinear < 2; ++nonlinear)
        for (int inverse_present = 0; inverse_present < 2;
             ++inverse_present)
          check_update_eh_specialization(
              pml != 0, offdiagonal_count, nonlinear != 0,
              inverse_present != 0);

  for (int offdiagonal_count = 0; offdiagonal_count < 3;
       ++offdiagonal_count)
    for (int drude = 0; drude < 2; ++drude)
      for (int zero_diagonal = 0; zero_diagonal < 2; ++zero_diagonal)
        check_lorentzian_specialization(
            offdiagonal_count, drude != 0, zero_diagonal != 0);
  for (int offdiagonal_count = 0; offdiagonal_count < 3;
       ++offdiagonal_count)
    for (int drude = 0; drude < 2; ++drude)
      for (int zero_diagonal = 0; zero_diagonal < 2; ++zero_diagonal)
        check_lorentzian_increment_specialization(
            offdiagonal_count, drude != 0, zero_diagonal != 0);
  check_lorentzian_increment_coefficients();
  check_lorentzian_increment_long_horizon();
  check_lorentzian_zero_state_elision_safety();
  for (int model = meep_cuda::detail::gyrotropic_lorentzian_fp32;
       model <= meep_cuda::detail::gyrotropic_saturated_fp32; ++model)
    for (bool increment_state : {false, true})
      check_gyrotropic_specialization(model, increment_state);

  std::cout << "PASS: host structured indexing, Cartesian/cylindrical curl, "
               "additive/BFAST correction, E/H, Lorentzian, conditioned "
               "Lorentzian, and gyrotropic "
               "formulas, normalization, and material specializations\n";
  return 0;
}
