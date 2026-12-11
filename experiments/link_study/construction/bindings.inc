extern "C" int study_build(faiss::IndexHNSWFlat* index, int n, float* vectors,
                           const char* dropped, const char* stats) {
    try {
        study::Recorder recorder(n, dropped);
        study::rec = &recorder;
        index->storage->add(n, vectors);
        index->ntotal = n;
        faiss::study_add(index->hnsw, 0, n, index->d, true, false, false, false,
            [&] { return index->storage->get_distance_computer(); },
            [&](faiss::DistanceComputer& dc, int id) { dc.set_query(vectors + size_t(id)*index->d); });
        std::ofstream out(stats, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        for (const auto& p : recorder.products) {
            const int counts[] = {p.born, p.forward, p.reverse, p.adopted_f, p.adopted_r,
                                  p.eligible, p.lost_by_horizon, p.evicted, p.score_pairs};
            out.write(reinterpret_cast<const char*>(counts), sizeof(counts));
            out.write(reinterpret_cast<const char*>(&p.lost_score), sizeof(double));
            out.write(reinterpret_cast<const char*>(&p.retained_score), sizeof(double));
        }
        out.close();
        recorder.lost.close();
        if (recorder.tick != n) throw std::runtime_error("incomplete build timeline");
        study::rec = nullptr;
        return 0;
    } catch (const std::exception& e) {
        study::rec = nullptr;
        fprintf(stderr, "study_build: %s\n", e.what());
        return -1;
    }
}

extern "C" int study_path(faiss::IndexHNSWFlat* index, const float* q, int k,
                          float* scores, int64_t* labels, int* expansions, int capacity) {
    try {
        std::vector<int> path;
        study::expanded = &path;
        using Handler = faiss::HeapBlockResultHandler<faiss::HNSW::C_similarity>;
        Handler block(1, scores, labels, k);
        Handler::SingleResultHandler one(block);
        auto& vt = faiss::VisitedTable::get_reusable(index->ntotal, index->hnsw.use_visited_hashset);
        std::unique_ptr<faiss::DistanceComputer> dc(index->storage->get_distance_computer());
        dc->set_query(q);
        one.begin(0);
        auto measured = index->hnsw.search(*dc, index, one, vt, nullptr);
        one.end();
        vt.advance();
        study::expanded = nullptr;
        if (path.size() > measured.nhops || path.empty() || path.size() > size_t(capacity))
            throw std::runtime_error("invalid expansion count");
        std::copy(path.begin(), path.end(), expansions);
        return int(path.size());
    } catch (const std::exception& e) {
        study::expanded = nullptr;
        fprintf(stderr, "study_path: %s\n", e.what());
        return -1;
    }
}
