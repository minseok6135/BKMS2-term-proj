// Exercise the production lazy Adam update with sparse gradients and long gaps.
#include "adam.hpp"
#include <cstdint>
#include <cstdio>
int main() {
    constexpr int D = 8, steps = 28000;
    adam::Clock clock(steps);
    adam::Row<D> row;
    for (int k = 0; k < D; ++k)
        row.x[k] = .01f * (k + 1);
    const int events[] = {1, 4, 55, 254, 256, 257, 350, 500, 510, 800, 1249, 5200, 24200, 24601, 27877};
    for (int step : events) {
        std::array<float, D> gradient;
        for (int k = 0; k < D; ++k)
            gradient[k] = ((step % 7) - 3.5f) * (k % 2 ? 1.f : -1.f) * std::pow(10.f, -k * 2);
        adam::advance(row, step - 1, clock);
        adam::update<D>(row, gradient, 1, step, clock);
        std::fwrite(row.x.data(), sizeof(float), D, stdout);
    }
    adam::advance(row, steps, clock);
    std::fwrite(row.x.data(), sizeof(float), D, stdout);
}
