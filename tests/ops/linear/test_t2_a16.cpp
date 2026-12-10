// Modified 2026-12-10 by GYyxjsj (https://github.com/GYyxjsj) for the
// Ternary Bonsai 2 9B port. See contrib/bonsai2-9b/README.md.
// Upstream: iamwavecut/ninfer-all @ b38f001. Apache-2.0; see LICENSE.
#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

constexpr Invocation convenience(std::int32_t t) { return {t, CallForm::A16Convenience}; }

// The ternary profile's problems across the decode, small-T and
// prefill widths.
int t2_a16_conformance() {
    int failures = 0;

    constexpr std::array kDecode{convenience(1), a16(1),   a16(2),   a16(3),   a16(4),
                                 a16(5),         a16(8),   a16(9),   a16(12),  a16(16),
                                 a16(17),        a16(18),  a16(32),  a16(33),  a16(64),
                                 a16(65),        a16(128), a16(129), a16(1024)};

    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {1024, 5120, 201U, Comparison::Full, true, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {7168, 5120, 203U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {34816, 5120, 205U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {5120, 6144, 207U, Comparison::Full, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {5120, 17408, 209U, Comparison::Full, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {131072, 5120, 211U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {248320, 5120, 213U, Comparison::SampledRows, false, kDecode});

    // Ternary-Bonsai-2-9B (Qwen3.5-9B): hidden 4096. Every one of its matrices takes the
    // runtime-shape route (k % 512, n % 32) because K is not one of the registered 27B widths.
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {4096, 4096, 401U, Comparison::Full, true, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {1024, 4096, 403U, Comparison::Full, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {2048, 4096, 405U, Comparison::Full, true, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {8192, 4096, 407U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {24576, 4096, 409U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {4096, 12288, 411U, Comparison::SampledRows, false, kDecode});
    failures += run_shape("T2_A16", ActivationCompute::A16, make_t2_g128_fp16_weight,
                          {248320, 4096, 413U, Comparison::SampledRows, false, kDecode});

    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = t2_a16_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " T2_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "T2_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
