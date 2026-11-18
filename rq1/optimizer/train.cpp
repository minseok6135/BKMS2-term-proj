// Batch the same shuffled BPR triples used by rq1/bpr.cpp. Gradients from all
// occurrences of a repeated user or item are accumulated before each update.
#include "adam.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
constexpr int dim = 64, batch = 1024;
constexpr float penalty_gradient = 0.1f;
using Id = int32_t;

template <class T> std::vector<T> load(const fs::path &p) {
    if (fs::file_size(p) % sizeof(T))
        throw std::runtime_error("Invalid input size");
    std::vector<T> v(fs::file_size(p) / sizeof(T));
    std::ifstream f(p, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(T)))
        throw std::runtime_error("Failed to read " + p.string());
    return v;
}
template <class T> void write(std::ostream &f, const T *ptr, size_t n) {
    f.write(reinterpret_cast<const char *>(ptr), sizeof(T) * n);
}

template <int D> struct BatchTable {
    using Vector = std::array<float, D>;
    std::vector<adam::Row<D>> rows;
    std::vector<int> slot, ids;
    std::vector<Vector> values, grads;
    explicit BatchTable(int n) : rows(n), slot(n, -1) {
        ids.reserve(2 * batch);
        values.reserve(2 * batch);
        grads.reserve(2 * batch);
    }
    int touch(int id, int step, const adam::Clock *clock) {
        if (slot[id] >= 0)
            return slot[id];
        int k = ids.size();
        slot[id] = k;
        ids.push_back(id);
        if (clock)
            adam::advance(rows[id], step - 1, *clock);
        values.push_back(rows[id].x);
        grads.emplace_back();
        return k;
    }
    void update(int step, float scale, const adam::Clock *clock) {
        for (size_t k = 0; k < ids.size(); ++k) {
            auto &r = rows[ids[k]];
            if (clock)
                adam::update<D>(r, grads[k], scale, step, *clock);
            else
                for (int j = 0; j < D; ++j)
                    r.x[j] -= adam::lr * (grads[k][j] * scale);
            slot[ids[k]] = -1;
        }
        ids.clear();
        values.clear();
        grads.clear();
    }
    void save(const fs::path &path, int step, const adam::Clock *clock) {
        std::ofstream f(path, std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        for (auto &r : rows) {
            if (clock)
                adam::advance(r, step, *clock);
            write(f, r.x.data(), D);
        }
        f.close();
    }
};

int main(int argc, char **argv) try {
    if (argc != 6 && argc != 7)
        throw std::runtime_error("train split_dir output_dir seed adam|batch_sgd epochs [trace]");
    fs::path split = argv[1], out = argv[2];
    const int epochs = std::stoi(argv[5]);
    std::string mode = argv[4];
    if ((mode != "adam" && mode != "batch_sgd") || epochs < 1)
        throw std::runtime_error("Invalid training settings");
    const bool trace = argc == 7 && std::string(argv[6]) == "trace";
    auto users = load<Id>(split / "users.i32"), items = load<Id>(split / "items.i32"),
         offset = load<Id>(split / "offsets.i32");
    if (items.empty() || items.size() != users.size() || offset.size() < 2 ||
        offset.back() != int(items.size()))
        throw std::runtime_error("Inconsistent input dimensions");
    fs::create_directories(out);
    const int n_items = 1 + *std::max_element(items.begin(), items.end());
    BatchTable<dim> U(offset.size() - 1);
    BatchTable<dim + 1> V(n_items);
    std::mt19937 rng(std::stoul(argv[3]));
    std::normal_distribution<float> init(0, 0.1f);
    for (auto &r : U.rows)
        for (float &x : r.x)
            x = init(rng);
    for (auto &r : V.rows)
        for (int k = 0; k < dim; ++k)
            r.x[k] = init(rng);
    std::vector<Id> order(items.size());
    std::iota(order.begin(), order.end(), 0);
    std::uniform_int_distribution<int> sample(0, n_items - 1);
    const int total_steps = epochs * ((order.size() + batch - 1) / batch);
    std::optional<adam::Clock> clock_storage;
    if (mode == "adam")
        clock_storage.emplace(total_steps);
    const adam::Clock *clock = clock_storage ? &*clock_storage : nullptr;
    std::ofstream triples;
    if (trace) {
        U.save(out / "init_users.f32", 0, nullptr);
        V.save(out / "init_items.f32", 0, nullptr);
        triples.open(out / "triples.i32", std::ios::binary);
        triples.exceptions(std::ios::badbit | std::ios::failbit);
    }
    std::ofstream log(out / "training.running.csv");
    log.exceptions(std::ios::badbit | std::ios::failbit);
    log << "epoch,mean_pairwise_log_loss\n";
    std::array<std::array<Id, 3>, batch> indices;
    int step = 0;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double loss = 0;
        for (size_t start = 0; start < order.size(); start += batch) {
            ++step;
            int count = std::min<size_t>(batch, order.size() - start);
            for (int n = 0; n < count; ++n) {
                int ix = order[start + n], u = users[ix], i = items[ix], j;
                do {
                    j = sample(rng);
                } while (
                    std::binary_search(items.begin() + offset[u], items.begin() + offset[u + 1], j));
                if (trace) {
                    Id ids[3] = {u, i, j};
                    write(triples, ids, 3);
                }
                indices[n] = {U.touch(u, step, clock), V.touch(i, step, clock),
                              V.touch(j, step, clock)};
            }
            for (int n = 0; n < count; ++n) {
                auto [u, i, j] = indices[n];
                auto &p = U.values[u];
                auto &pos = V.values[i];
                auto &neg = V.values[j];
                float margin = pos[dim] - neg[dim];
                for (int k = 0; k < dim; ++k)
                    margin += p[k] * (pos[k] - neg[k]);
                const float g = 1.f / (1.f + std::exp(margin));
                loss += std::log1p(std::exp(-margin));
                for (int k = 0; k < dim; ++k) {
                    U.grads[u][k] += penalty_gradient * p[k] - g * (pos[k] - neg[k]);
                    V.grads[i][k] += penalty_gradient * pos[k] - g * p[k];
                    V.grads[j][k] += penalty_gradient * neg[k] + g * p[k];
                }
                V.grads[i][dim] += penalty_gradient * pos[dim] - g;
                V.grads[j][dim] += penalty_gradient * neg[dim] + g;
            }
            U.update(step, 1.f / count, clock);
            V.update(step, 1.f / count, clock);
        }
        if (!std::isfinite(loss))
            throw std::runtime_error("Non-finite loss");
        log << epoch << ',' << loss / order.size() << std::endl;
    }
    U.save(out / "users.f32.tmp", step, clock);
    V.save(out / "items.f32.tmp", step, clock);
    log.close();
    fs::rename(out / "users.f32.tmp", out / "users.f32");
    fs::rename(out / "items.f32.tmp", out / "items.f32");
    fs::rename(out / "training.running.csv", out / "training.csv");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
