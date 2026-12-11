# Archived path and latency runs

The JSON files in this directory are English renderings of the run records. Numeric measurements, Slurm job IDs, and recorded hashes are preserved. For byte-for-byte verification of the original source archive, run specifications, and metric JSONs, use the [archived ledger at commit `1d86e81`](https://github.com/minseok6135/BKMS2-term-proj/tree/1d86e811993c2e70e898a82ce0c9add9db8fc43d/runs/hybrid-path-latency/ledger). Historical `code_revision` fields refer to the archive as it was stored in that commit.

The [original source archive](https://github.com/minseok6135/BKMS2-term-proj/blob/1d86e811993c2e70e898a82ce0c9add9db8fc43d/runs/hybrid-path-latency/ledger/source.tar.gz) has SHA-256 `b89dc197b91e1e767913e7de39bc4dcee3e6d45c0e8adee9d392d7439241bd82`. From a checkout with this commit available, retrieve and verify it with:

```sh
git show 1d86e811993c2e70e898a82ce0c9add9db8fc43d:runs/hybrid-path-latency/ledger/source.tar.gz > original-source.tar.gz
sha256sum original-source.tar.gz
```
