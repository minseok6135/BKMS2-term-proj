"""Build the Faiss extensions used to score HNSW queries and item-to-item links."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss

HERE = Path(__file__).resolve().parent
EXTENSIONS = {
    "hybrid_route.cpp": "hnsw_hybrid_search/route.so",
    "hybrid_build.cpp": "hnsw_hybrid_build/build.so",
}


def compile_extensions(headers, output_root):
    if faiss.__version__ != "1.15.1":
        raise ValueError("Use the faiss-cpu 1.15.1 Python environment")
    lib = Path(faiss.__file__).resolve().parent
    for source, destination in EXTENSIONS.items():
        path = output_root / destination
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            binary = Path(tmp) / path.name
            subprocess.run(
                [
                    "g++", "-std=c++20", "-O3", "-march=native", "-ffp-contract=off",
                    "-fPIC", "-shared", "-I", str(headers), str(HERE / source),
                    "-L", str(lib), "-lfaiss", f"-Wl,-rpath,{lib}", "-o", str(binary),
                ],
                check=True,
            )
            binary.replace(path)
        print(path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("faiss_source", type=Path, help="Faiss v1.15.1 source directory")
    cli.add_argument("--output-root", type=Path, default=HERE.parents[1] / "runs")
    args = cli.parse_args()
    compile_extensions(args.faiss_source, args.output_root)
