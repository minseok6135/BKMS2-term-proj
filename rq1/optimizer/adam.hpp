// Dense Adam for row embeddings. Between uses, zero gradients still move a row.
// Sum these movements on demand, and flush every row before evaluation.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace adam {
constexpr double beta1 = 0.9, beta2 = 0.999;
constexpr float epsilon = 1e-8f, lr = 0.01f;
// After 256 zero gradients the remaining first moment is <2e-12 of its
// original value. Decay both moments across the full gap, including this tail.
// beta2^24000 < 4e-11, so later bias corrections share one polynomial table.
constexpr int horizon = 256, steady = 24000, degree = 12;
using Coeff = std::array<float, degree + 1>;

struct Clock {
    std::vector<float> power1, power2, lr_corrected, sqrt_correction;
    std::vector<float> center;
    std::vector<Coeff> sum;
    std::array<std::array<std::array<float, 2>, horizon + 1>, 256> early{};
    explicit Clock(int steps)
        : power1(steps + 1), power2(steps + 1), lr_corrected(steps + 1), sqrt_correction(steps + 1),
          center(std::min(steps, steady) + 1), sum(center.size() * (horizon + 1)) {
        for (int t = 0; t <= steps; ++t) {
            const double b1 = std::pow(beta1, t), b2 = std::pow(beta2, t);
            power1[t] = b1;
            power2[t] = b2;
            if (t) {
                lr_corrected[t] = lr / (1 - b1);
                sqrt_correction[t] = std::sqrt(1 - b2);
            }
        }
        // For the first 255 batches the direct formula handles rapid bias correction.
        for (int l = 1; l < 256; ++l) {
            for (int j = 1; j <= horizon; ++j) {
                double at = std::sqrt(std::pow(beta2, -j) - std::pow(beta2, l));
                early[l][j] = {float(lr * std::pow(beta1, j) * at / (1 - std::pow(beta1, l + j))),
                               float(epsilon * at)};
            }
        }
        for (int l = 256; l < int(center.size()); ++l) {
            double b2l = std::pow(beta2, l);
            auto a = [b2l](int j) { return std::sqrt(std::pow(beta2, -j) - b2l); };
            double mid = (a(1) + a(horizon)) / 2;
            center[l] = mid;
            std::array<double, degree + 1> prefix{};
            for (int j = 1; j <= horizon; ++j) {
                double at = a(j), ratio = 1 - at / mid;
                double term = std::pow(beta1, j) * at / (1 - std::pow(beta1, l + j));
                auto &c = sum[l * (horizon + 1) + j];
                for (int k = 0; k <= degree; ++k) {
                    prefix[k] += term;
                    c[k] = prefix[k];
                    term *= ratio;
                }
            }
        }
    }
};

template <int D> struct Row {
    std::array<float, D> x{}, m{}, v{};
    int last = 0;
};

template <int D> void advance(Row<D> &r, int t, const Clock &clock) {
    const int l = r.last, gap = t - l;
    if (gap <= 0)
        return;
    if (l) {
        const int n = std::min(gap, horizon);
        if (l < 256) {
            // Evaluate the sum from the last nonzero update without repeated float drift.
            std::array<float, D> root;
            for (int k = 0; k < D; ++k)
                root[k] = std::sqrt(r.v[k]);
            for (int j = 1; j <= n; ++j) {
                auto [scale, eps_a] = clock.early[l][j];
                for (int k = 0; k < D; ++k)
                    r.x[k] -= scale * r.m[k] / (root[k] + eps_a);
            }
        } else {
            // a_j = sqrt(beta2^(-j) - beta2^l). The zero-step contribution is
            // lr*m*sum_j beta1^j*a_j / ((1-beta1^(l+j))*(sqrt(v)+eps*a_j)).
            // Expand the final reciprocal about mid=(min(a)+max(a))/2. With
            // |1-a_j/mid|<0.21, degree 12 bounds relative truncation below 2e-9.
            int key = std::min(l, steady);
            float eps_mid = epsilon * clock.center[key];
            const auto &c = clock.sum[key * (horizon + 1) + n];
            for (int k = 0; k < D; ++k) {
                float inv = 1.f / (std::sqrt(r.v[k]) + eps_mid);
                float z = eps_mid * inv;
                float coeff = c[degree];
                for (int p = degree - 1; p >= 0; --p)
                    coeff = coeff * z + c[p];
                r.x[k] -= lr * r.m[k] * inv * coeff;
            }
        }
        for (int k = 0; k < D; ++k) {
            r.m[k] *= clock.power1[gap];
            r.v[k] *= clock.power2[gap];
        }
    }
    r.last = t;
}

template <int D>
void update(Row<D> &r, const std::array<float, D> &grad, float scale, int step, const Clock &clock) {
    for (int k = 0; k < D; ++k) {
        float g = grad[k] * scale;
        r.m[k] = 0.9f * r.m[k] + 0.1f * g;
        r.v[k] = 0.999f * r.v[k] + 0.001f * g * g;
        r.x[k] -= clock.lr_corrected[step] * r.m[k] * clock.sqrt_correction[step] /
                  (std::sqrt(r.v[k]) + epsilon * clock.sqrt_correction[step]);
    }
    r.last = step;
}
} // namespace adam
