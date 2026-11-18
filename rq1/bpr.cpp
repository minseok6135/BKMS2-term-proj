// Deterministic CPU BPR-MF, one uniform unseen negative per positive per epoch.
// The item bias is learned with the factors, then appended for inner-product retrieval.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
constexpr int dim = 64;
constexpr int epochs = 50;
constexpr float lr = 0.05f;
constexpr float reg = 0.05f; // multiplier on the squared L2 norm (gradient 2*reg*x)
using Vector = std::array<float, dim>;

template <class T> std::vector<T> load(const fs::path &path) {
    const auto bytes = fs::file_size(path);
    if (bytes % sizeof(T))
        throw std::runtime_error("Invalid file size: " + path.string());
    std::vector<T> data(bytes / sizeof(T));
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error("Read failed: " + path.string());
    return data;
}

template <class T> void write(std::ofstream &out, const T *ptr, size_t n) {
    out.write(reinterpret_cast<const char *>(ptr), n * sizeof(T));
}

int main(int argc, char **argv) try {
    if (argc != 4)
        throw std::runtime_error("Usage: bpr split_dir output_dir seed");
    fs::path split(argv[1]), output(argv[2]);
    fs::create_directories(output);
    auto user_ids = load<int32_t>(split / "users.i32");
    auto item_ids = load<int32_t>(split / "items.i32");
    auto offsets = load<int32_t>(split / "offsets.i32");
    if (item_ids.empty() || user_ids.size() != item_ids.size() ||
        offsets.back() != int(item_ids.size()))
        throw std::runtime_error("Unexpected split dimensions");
    const int n_items = 1 + *std::max_element(item_ids.begin(), item_ids.end());
    std::vector<Vector> users(offsets.size() - 1), items(n_items);
    std::vector<float> biases(n_items, 0);
    std::mt19937 rng(std::stoul(argv[3]));
    std::normal_distribution<float> init(0, 0.1f);
    for (auto *table : {&users, &items})
        for (auto &row : *table)
            for (auto &x : row)
                x = init(rng);
    std::uniform_int_distribution<int> sample(0, n_items - 1);
    std::vector<int32_t> order(item_ids.size());
    std::iota(order.begin(), order.end(), 0);
    std::ofstream log(output / "training.csv.tmp");
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log << "epoch,mean_pairwise_log_loss\n";
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double pairwise_loss = 0;
        for (auto index : order) {
            const auto u = user_ids[index], i = item_ids[index];
            const auto begin = item_ids.begin() + offsets[u], end = item_ids.begin() + offsets[u + 1];
            int j;
            do {
                j = sample(rng);
            } while (std::binary_search(begin, end, j));
            auto &p = users[u];
            auto &pos = items[i];
            auto &neg = items[j];
            float margin = biases[i] - biases[j];
            for (int k = 0; k < dim; ++k)
                margin += p[k] * (pos[k] - neg[k]);
            const float g = 1.f / (1.f + std::exp(margin));
            pairwise_loss += std::log1p(std::exp(-margin));
            for (int k = 0; k < dim; ++k) {
                const float x = p[k], y = pos[k], z = neg[k];
                p[k] += lr * (g * (y - z) - 2 * reg * x);
                pos[k] += lr * (g * x - 2 * reg * y);
                neg[k] += lr * (-g * x - 2 * reg * z);
            }
            biases[i] += lr * (g - 2 * reg * biases[i]);
            biases[j] += lr * (-g - 2 * reg * biases[j]);
        }
        if (!std::isfinite(pairwise_loss))
            throw std::runtime_error("Non-finite training loss");
        log << epoch << ',' << pairwise_loss / order.size() << std::endl;
    }
    static_assert(sizeof(Vector) == sizeof(float) * dim);
    std::ofstream user_out(output / "users.f32.tmp", std::ios::binary);
    std::ofstream item_out(output / "items.f32.tmp", std::ios::binary);
    for (auto *stream : {&user_out, &item_out})
        stream->exceptions(std::ios::badbit | std::ios::failbit);
    write(user_out, users.data(), users.size());
    for (int i = 0; i < n_items; ++i) {
        write(item_out, items[i].data(), dim);
        write(item_out, &biases[i], 1);
    }
    user_out.close();
    item_out.close();
    log.close();
    for (const auto name : {"users.f32", "items.f32", "training.csv"})
        fs::rename(output / (std::string(name) + ".tmp"), output / name);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
