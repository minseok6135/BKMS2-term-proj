// Keep the original Faiss graph and substitute a user-specific search score.
#include <faiss/IndexHNSW.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/VisitedTable.h>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
struct Signals {
    const int* offsets;
    const int* terms;
    const float* values;
    const float* profile;
    const unsigned char* rare;
    const float* peer;
    float text_weight;

    float text(int id) const {
        float cosine = 0;
        if (rare[id]) {
            for (int j = offsets[id]; j < offsets[id+1]; ++j)
                cosine += values[j] * profile[terms[j]];
        }
        return cosine;
    }

    float combined(int id, float base) const {
        return (base + 32.0f * peer[id]) + text_weight * text(id);
    }
};

struct RoutingScore : faiss::DistanceComputer {
    faiss::DistanceComputer& base;
    const Signals& signals;
    RoutingScore(faiss::DistanceComputer& base, const Signals& signals)
        : base(base), signals(signals) {}
    void set_query(const float* q) override { base.set_query(q); }
    float operator()(faiss::idx_t id) override {
        return signals.combined(id,base(id));
    }
    void distances_batch_4(faiss::idx_t a, faiss::idx_t b, faiss::idx_t c, faiss::idx_t d,
                           float& sa, float& sb, float& sc, float& sd) override {
        base.distances_batch_4(a,b,c,d,sa,sb,sc,sd);
        sa=signals.combined(a,sa); sb=signals.combined(b,sb);
        sc=signals.combined(c,sc); sd=signals.combined(d,sd);
    }
    float symmetric_dis(faiss::idx_t a, faiss::idx_t b) override { return base.symmetric_dis(a,b); }
};

struct Unseen : faiss::IDSelector {
    const unsigned char* seen;
    explicit Unseen(const unsigned char* seen) : seen(seen) {}
    bool is_member(faiss::idx_t id) const override { return !seen[id]; }
};

// In bounded HNSW, result admission is independent of the exploration queue.
// Keep every distinct level-zero candidate for identical group-quota selection.
struct Candidates : faiss::ResultHandler {
    const Signals& signal;
    bool routing;
    int* ids;
    float* score;
    float* cosine;
    int n=0;
    const int capacity;
    Candidates(const Signals& signal, bool routing, int* ids, float* score, float* cosine, int capacity)
        : signal(signal), routing(routing), ids(ids), score(score), cosine(cosine), capacity(capacity) {
        threshold=-std::numeric_limits<float>::infinity();
    }
    bool add_result(float s, faiss::idx_t id) override {
        if (n>=capacity) throw std::runtime_error("Candidate buffer overflow");
        ids[n]=id;
        score[n]=s;
        if (!routing) cosine[n]=signal.text(id);
        ++n;
        return false;
    }
};
}

extern "C" int hybrid_search(faiss::IndexHNSW* index, const float* query,
        int routing, const int* ptr, const int* terms, const float* values,
        const float* user_profile, const unsigned char* rare, const float* peer,
        float text_weight, int* ids, float* score, float* cosine, int capacity) {
    try {
        if (!index->hnsw.is_similarity || !index->hnsw.search_bounded_queue ||
            index->hnsw.search_method != faiss::HNSW::SM_DEFAULT || capacity<index->ntotal)
            throw std::runtime_error("Expected a bounded inner-product HNSW index");
        std::unique_ptr<faiss::DistanceComputer> base(index->storage->get_distance_computer());
        Signals signals{ptr,terms,values,user_profile,rare,peer,text_weight};
        RoutingScore hybrid(*base,signals);
        faiss::DistanceComputer& dc = routing ? static_cast<faiss::DistanceComputer&>(hybrid) : *base;
        dc.set_query(query);
        Candidates result(signals,routing,ids,score,cosine,capacity);
        auto& vt=faiss::VisitedTable::get_reusable(index->ntotal,index->hnsw.use_visited_hashset);
        index->hnsw.search(dc,index,result,vt);
        vt.advance();
        return result.n;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"hybrid_search: %s\n",error.what());
        return -1;
    }
}

// Use the same top-k heap as IndexHNSW::search. Only the query-to-item
// scoring rule changes. The selector excludes previously reviewed items.
extern "C" int direct_hnsw_topk(faiss::IndexHNSW* index, const float* query,
        int hybrid, const int* ptr, const int* terms, const float* values,
        const float* profile, const unsigned char* rare, const float* peer,
        float text_weight, const unsigned char* seen, int k,
        faiss::idx_t* ids, float* scores) {
    try {
        if (k <= 0 || k > index->ntotal || !index->hnsw.is_similarity)
            throw std::runtime_error("Expected a valid inner-product top-k search");
        Unseen eligible(seen);
        faiss::SearchParametersHNSW params;
        params.efSearch = index->hnsw.efSearch;
        params.sel = &eligible;
        if (!hybrid) {
            index->search(1, query, k, scores, ids, &params);
            return k;
        }
        Signals signals{ptr, terms, values, profile, rare, peer, text_weight};
        std::unique_ptr<faiss::DistanceComputer> base(index->storage->get_distance_computer());
        RoutingScore score(*base, signals);
        score.set_query(query);
        using Heap = faiss::HeapBlockResultHandler<faiss::HNSW::C_similarity>;
        Heap block(1, scores, ids, k);
        Heap::SingleResultHandler results(block);
        auto& visits = faiss::VisitedTable::get_reusable(index->ntotal, index->hnsw.use_visited_hashset);
        results.begin(0);
        index->hnsw.search(score, index, results, visits, &params);
        results.end();
        visits.advance();
        return k;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "direct_hnsw_topk: %s\n", error.what());
        return -1;
    }
}
