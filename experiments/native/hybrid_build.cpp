// Faiss 1.15.1. Use item-to-item signals during insertion and reciprocal pruning.
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

namespace {
struct Features {
    const int *review_ptr, *reviewer, *text_ptr, *term;
    const float *weight, *inv_norm;
    const uint64_t* review_mask;
    int vocabulary;
    float text_scale;

    bool rare(int i) const { return review_ptr[i + 1] - review_ptr[i] <= 5; }

    float reviewer_cosine(int i, int j) const {
        if (!(review_mask[i] & review_mask[j])) return 0;
        auto a = reviewer + review_ptr[i], end_a = reviewer + review_ptr[i + 1];
        auto b = reviewer + review_ptr[j], end_b = reviewer + review_ptr[j + 1];
        if (end_a - a > end_b - b) {
            std::swap(a, b);
            std::swap(end_a, end_b);
        }
        int matches = 0;
        if (end_b - b > 8 * (end_a - a)) {
            for (; a != end_a && b != end_b; ++a) {
                b = std::lower_bound(b, end_b, *a);
                if (b != end_b && *b == *a) {
                    ++matches;
                    ++b;
                }
            }
        } else {
            while (a != end_a && b != end_b) {
                if (*a < *b)
                    ++a;
                else if (*b < *a)
                    ++b;
                else {
                    ++matches;
                    ++a;
                    ++b;
                }
            }
        }
        return matches * (inv_norm[i] * inv_norm[j]);
    }

    float text_cosine(int i, int j) const {
        int a = text_ptr[i], b = text_ptr[j];
        const int end_a = text_ptr[i + 1], end_b = text_ptr[j + 1];
        float dot = 0;
        while (a < end_a && b < end_b) {
            if (term[a] < term[b])
                ++a;
            else if (term[b] < term[a])
                ++b;
            else {
                dot += weight[a] * weight[b];
                ++a;
                ++b;
            }
        }
        return dot;
    }
};

struct ItemScore : faiss::DistanceComputer {
    const Features& f;
    std::unique_ptr<faiss::DistanceComputer> base;
    std::vector<float> text;
    const float* vectors;
    int dim, current = -1;

    ItemScore(const Features& f, const faiss::Index& storage, const float* vectors)
        : f(f), base(storage.get_distance_computer()), vectors(vectors), dim(storage.d) {}

    void set_query(const float* q) override {
        base->set_query(q);
        if (text.empty()) text.resize(f.vocabulary);
        if (current >= 0)
            for (int k = f.text_ptr[current]; k < f.text_ptr[current + 1]; ++k) text[f.term[k]] = 0;
        current = int((q - vectors) / dim);
        for (int k = f.text_ptr[current]; k < f.text_ptr[current + 1]; ++k)
            text[f.term[k]] = f.weight[k];
    }
    float operator()(faiss::idx_t j) override {
        float dot = 0;
        if (f.rare(current) || f.rare(j))
            for (int k = f.text_ptr[j]; k < f.text_ptr[j + 1]; ++k)
                dot += text[f.term[k]] * f.weight[k];
        return ((*base)(j) + 32.f * f.reviewer_cosine(current, j)) + f.text_scale * dot;
    }
    float symmetric_dis(faiss::idx_t a, faiss::idx_t b) override {
        float dot = (f.rare(a) || f.rare(b)) ? f.text_cosine(a, b) : 0;
        return (base->symmetric_dis(a, b) + 32.f * f.reviewer_cosine(a, b)) + f.text_scale * dot;
    }
};
}  // namespace

extern "C" int hybrid_build(faiss::IndexHNSWFlat* index, int n, const float* vectors,
                            const int* review_ptr, const int* reviewers, const float* inv_norm,
                            const uint64_t* mask, const int* text_ptr, const int* terms,
                            const float* weights, int vocab, float scale) {
    try {
        if (index->ntotal || !index->hnsw.is_similarity || n <= 0 || vocab <= 0) return -1;
        Features features{review_ptr, reviewers, text_ptr, terms, weights,
                          inv_norm,   mask,      vocab,    scale};
        index->storage->add(n, vectors);
        index->ntotal = index->storage->ntotal;
        faiss::hnsw_add_vertices_deterministic(
            index->hnsw, 0, n, index->d, index->init_level0, index->keep_max_size_level0, false,
            index->verbose,
            [&]() -> faiss::DistanceComputer* {
                return new ItemScore(features, *index->storage, vectors);
            },
            [&](faiss::DistanceComputer& dc, int item) {
                dc.set_query(vectors + size_t(item) * index->d);
            });
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hybrid_build: %s\n", e.what());
        return -1;
    }
}
