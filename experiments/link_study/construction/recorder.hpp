// Level-zero directed edges. One Faiss build, serial, in each worker process.
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace study {
constexpr int horizon = 50000;
struct Product {
    int born = 0, forward = 0, reverse = 0, adopted_f = 0, adopted_r = 0;
    int eligible = 0, lost_by_horizon = 0, evicted = 0, score_pairs = 0;
    double lost_score = 0, retained_score = 0;
};
struct Recorder {
    int tick = 0;
    std::vector<Product> products;
    std::ofstream lost;
    Recorder(int n, const char* path) : products(n), lost(path, std::ios::binary) {
        lost.exceptions(std::ios::failbit | std::ios::badbit);
    }
    void adopted(int dst, bool forward) {
        Product& p = products[dst];
        (forward ? p.adopted_f : p.adopted_r)++;
        if (tick + horizon <= static_cast<int>(products.size())) p.eligible++;
    }
    void eviction(int src, int dst, float score, int kept, double kept_sum) {
        const std::array<int, 2> pair{src, dst};
        lost.write(reinterpret_cast<const char*>(pair.data()), sizeof(pair));
        auto& p = products[dst];
        p.evicted++;
        int born = std::max(products[src].born, p.born);
        if (born + horizon <= static_cast<int>(products.size()) && tick <= born + horizon)
            p.lost_by_horizon++;
        if (kept > 0) {
            p.score_pairs++;
            p.lost_score += score;
            p.retained_score += kept_sum / kept;
        }
    }
};
static Recorder* rec = nullptr;
static std::vector<int>* expanded = nullptr;
}
