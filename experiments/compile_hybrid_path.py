"""Add two read-only hooks to the production hybrid search with Faiss 1.15.1."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
from link_study.construction.build_trace import source, after

def compile_path(headers, output):
    graph = source(headers, "impl/HNSW.cpp", "80384738c1d5f25a3073fe13019816ed5eb5382d771071876b3d017438a61a69")
    anchor = "hnsw.neighbor_range(v0, level, &begin, &end);\n\n        // a faster version"
    graph = after(graph, anchor, "")  # Require exactly one matching base-search loop.
    graph = graph.replace(anchor, "hnsw.neighbor_range(v0, level, &begin, &end);\n"
                                  "        if (level == 0) opened.push_back(v0);\n\n        // a faster version")
    route = (Path(__file__).parent/"native/hybrid_route.cpp").read_text()
    route = after(route, "bool is_member(faiss::idx_t id) const override {", " scored.push_back(id);")
    unit = ("#include <vector>\nstatic thread_local std::vector<int> opened, scored;\n"
            + graph + "\n" + route + """
extern "C" void path_reset() { opened.clear(); scored.clear(); }
extern "C" int path_read(int which, int* out, int cap) {
    auto& v = which ? opened : scored;
    if (v.size() > static_cast<size_t>(cap)) return -1;
    std::copy(v.begin(), v.end(), out);
    return static_cast<int>(v.size());
}
""")
    lib = Path(faiss.__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        cpp = Path(tmp)/"path.cpp"
        cpp.write_text(unit)
        subprocess.run(["g++","-std=c++20","-O3","-DNDEBUG","-ffp-contract=off","-fPIC","-shared",
                        "-Wl,-Bsymbolic-functions","-I",str(headers),str(cpp),"-L",str(lib),"-lfaiss",
                        f"-Wl,-rpath,{lib}","-o",str(output)], check=True)

if __name__ == "__main__":
    compile_path(Path(sys.argv[1]),Path(sys.argv[2]))
