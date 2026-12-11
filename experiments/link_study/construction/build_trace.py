"""Compile read-only hooks in the Faiss v1.15.1 builder and default base search."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss

HERE = Path(__file__).resolve().parent


def source(root, name, checksum):
    raw = (root / "faiss" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Expected stock Faiss v1.15.1 source: {name}")
    return raw.decode()


def after(code, anchor, addition):
    if code.count(anchor) != 1:
        raise ValueError(f"Ambiguous instrumentation point: {anchor}")
    return code.replace(anchor, anchor + addition)


def compile_trace(root, output):
    if faiss.__version__ != "1.15.1":
        raise ValueError("Use the faiss-cpu 1.15.1 Python environment")
    index = source(root, "IndexHNSW.cpp", "130785cee802fc9e952587923e521a20d9cc668402c8e9f5214fb2aec18e678f")
    graph = source(root, "impl/HNSW.cpp", "80384738c1d5f25a3073fe13019816ed5eb5382d771071876b3d017438a61a69")
    builder = index[index.index("void hnsw_add_vertices_deterministic("):index.index("/*****", index.index("void hnsw_add_vertices_deterministic("))]
    builder = builder.replace("void hnsw_add_vertices_deterministic(", "void study_add(")
    builder = after(builder, "size_t e = std::min(i1, s + grow);", """
            study::rec->tick += int(e - s);
            for (size_t j = s; j < e; ++j) study::rec->products[order[j]].born = study::rec->tick;
""")
    anchor = "        int M = hnsw.nb_neighbors(level);\n        shrink_neighbor_list_inner"
    graph = graph.replace(anchor, """
        if (level == 0) {
            auto offered = link_targets;
            while (!offered.empty()) {
                int dst = offered.top().id;
                offered.pop();
                if (dst != pt_id) study::rec->products[dst].forward++;
            }
        }
""" + anchor)
    graph = after(graph, "pt_reverse_edges.emplace_back(other_id, level);",
                  "\n            if (level == 0) study::rec->adopted(other_id, true);")
    graph = after(graph, "size_t n_existing = cands.size();", "\n    auto& trace = *study::rec;")
    graph = after(graph, "cands.push_back(v);\n        }\n    }\n\n    if (cands.size() <= max_size) {", """
        if (level == 0) for (size_t j=n_existing; j<cands.size(); j++) {
            trace.products[cands[j]].reverse++;
            trace.adopted(cands[j], false);
        }
""")
    anchor = "    size_t i = begin;\n    for (const auto& k : kept) {"
    graph = graph.replace(anchor, """
    if (level == 0) {
        std::vector<int> keep_ids;
        for (const auto& k : kept) keep_ids.push_back(k.second);
        std::sort(keep_ids.begin(), keep_ids.end());
        int kept_old = 0;
        double score_sum = 0;
        for (size_t j = 0; j < n_existing; j++) {
            if (std::binary_search(keep_ids.begin(), keep_ids.end(), cands[j])) {
                kept_old++;
                score_sum += dis.symmetric_dis(node, cands[j]);
            }
        }
        for (size_t j = 0; j < cands.size(); j++) {
            int dst = cands[j];
            bool chosen = std::binary_search(keep_ids.begin(), keep_ids.end(), dst);
            if (j >= n_existing) {
                trace.products[dst].reverse++;
                if (chosen) trace.adopted(dst, false);
            } else if (!chosen) {
                trace.eviction(node, dst, dis.symmetric_dis(node, dst), kept_old, score_sum);
            }
        }
    }
""" + anchor)
    graph = graph.replace("hnsw.neighbor_range(v0, level, &begin, &end);\n\n        // a faster version",
                          "hnsw.neighbor_range(v0, level, &begin, &end);\n"
                          "        if (study::expanded && level == 0) study::expanded->push_back(v0);\n\n        // a faster version")
    includes = index[:index.index("namespace faiss {")]
    unit = ('#include "recorder.hpp"\n' + includes + graph + "\nnamespace faiss {\n" + builder + "\n}\n"
            + (HERE / "bindings.inc").read_text())
    lib = Path(faiss.__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "instrumented.cpp"
        cpp.write_text(unit)
        # The build's outer loops run serially, as in the submitted experiment.
        subprocess.run(["g++", "-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-Wl,-Bsymbolic-functions",
                        "-I", str(HERE), "-I", str(root), str(cpp), "-L", str(lib), "-lfaiss",
                        f"-Wl,-rpath,{lib}", "-o", str(output)], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("faiss_source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    compile_trace(args.faiss_source, args.output)
